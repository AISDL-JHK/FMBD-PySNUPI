"""Conservative interactions shared by assembly MC and ordinary FMBD.

Energy uses pN nm, positions nm, rotations radians, forces pN and node
moments pN nm. Unlike ``InteractionResult.energy`` (an optional diagnostic),
``PotentialInteraction.energy`` is an explicit MC-energy contract. Callbacks
must be pure at a fixed context and describe the same conservative law.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping

import torch

from FMBD.core.forces import GeneralizedForce, NodalWrench
from FMBD.interaction.base import InteractionResult
from FMBD.math.so3 import exp_so3_batch


@dataclass(frozen=True)
class PotentialGeometry:
    """Reconstructed global node positions and orientation matrices.

    ``displacement(a, i, b, j)`` points from node ``i`` on ``a`` to node ``j``
    on ``b``. A scalar or three positive box lengths enables minimum-image
    periodic distances. Triclinic boxes are not supported. Callbacks must not
    mutate tensors. Node moments are about each node, not about the body origin.
    """

    positions: Mapping[str, torch.Tensor]
    orientations: Mapping[str, torch.Tensor]
    box_nm: torch.Tensor | float | None = None

    def minimum_image(self, displacement: torch.Tensor) -> torch.Tensor:
        if self.box_nm is None:
            return displacement
        box = torch.as_tensor(self.box_nm, device=displacement.device, dtype=displacement.dtype)
        if box.shape not in (torch.Size([]), torch.Size([3])):
            raise ValueError("box_nm must be a scalar or three orthorhombic lengths")
        if not bool(torch.isfinite(box).all()) or not bool((box > 0).all()):
            raise ValueError("box_nm lengths must be finite and positive")
        return displacement - box * torch.round(displacement / box)

    def displacement(self, body_a: str, node_a: Any, body_b: str, node_b: Any) -> torch.Tensor:
        return self.minimum_image(self.positions[body_b][node_b] - self.positions[body_a][node_a])


def _geometry(system: Any, context: Any, body_ids: tuple[str, ...] | None) -> PotentialGeometry:
    names = tuple(system.bodies) if body_ids is None else body_ids
    positions, orientations = {}, {}
    reference = None
    for name in names:
        if name not in system.bodies:
            raise KeyError(f"potential body {name!r} is absent from the system")
        rec = system.bodies[name].reconstruction
        if rec is None:
            raise RuntimeError("potential bodies must be reconstructed before evaluation")
        x, Q = rec.x, rec.Qglobal
        if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim != 2 or x.shape[1] != 3:
            raise ValueError("potential positions must be floating tensors shaped (N, 3)")
        if not isinstance(Q, torch.Tensor) or Q.shape != (x.shape[0], 3, 3):
            raise ValueError("potential orientations must be tensors shaped (N, 3, 3)")
        if Q.device != x.device or Q.dtype != x.dtype:
            raise ValueError("positions and orientations must share device and dtype")
        if reference is not None and (reference.device != x.device or reference.dtype != x.dtype):
            raise ValueError("bodies in one potential must share device and dtype")
        reference = x
        positions[name], orientations[name] = x, Q
    if not positions:
        raise ValueError("a potential requires at least one body")
    environment = getattr(context, "environment", {}) if context is not None else {}
    box_nm = environment.get("box_nm") if environment is not None else None
    return PotentialGeometry(MappingProxyType(positions), MappingProxyType(orientations), box_nm)


def _scalar_energy(value: Any, reference: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim != 0:
        raise TypeError("energy_fn must return a scalar torch.Tensor in pN nm")
    if value.device != reference.device or value.dtype != reference.dtype:
        raise ValueError("potential energy must share geometry device and dtype")
    if not bool(torch.isfinite(value)):
        raise ValueError("potential energy must be finite")
    return value


class PotentialInteraction:
    """Adapt one conservative potential to both FMBD forces and MC energy.

    ``energy_fn(geometry, context)`` returns a scalar Tensor in pN nm. With
    no ``force_fn``, forces and direct node moments are differentiated from
    that scalar. Node orientation variations are *spatial* rotations,
    ``Q -> Exp(dtheta) @ Q``; moments are therefore in global coordinates.
    ``force_fn`` may instead return a body-to-NodalWrench mapping or an
    InteractionResult. Its force law must match ``energy_fn``; the adapter
    cannot prove this for arbitrary callbacks. Do not double count node
    wrenches and their projected generalized forces.

    ``config_key`` must change whenever physics, callback parameters or
    conventions change. It identifies externally supplied callback code in
    checkpoints; Python functions are not serialized. Stateful callback
    objects must provide ``state_dict`` and ``load_state_dict``. Energy and
    force evaluations must not themselves advance persistent state.

    ``affected_body_ids=None`` declares a global interaction. A finite
    ``interaction_range_nm`` is an explicit locality promise, not an
    automatic cutoff: the supplied energy must be constant and forces zero
    outside that range. Missing locality metadata requires a conservative
    full-system FMBD fallback in hybrid scheduling.
    """

    conservative = True

    def __init__(
        self,
        energy_fn: Callable[[PotentialGeometry, Any], torch.Tensor],
        *,
        force_fn: Callable[[PotentialGeometry, Any], Any] | None = None,
        name: str = "potential",
        config_key: str,
        affected_body_ids: tuple[str, ...] | None = None,
        interaction_range_nm: float | None = None,
    ) -> None:
        if not callable(energy_fn) or (force_fn is not None and not callable(force_fn)):
            raise TypeError("energy_fn and optional force_fn must be callable")
        if not isinstance(name, str) or not name or not isinstance(config_key, str) or not config_key:
            raise ValueError("name and config_key must be nonempty strings")
        if affected_body_ids is not None:
            if isinstance(affected_body_ids, str):
                raise TypeError("affected_body_ids must be a sequence of body names")
            affected_body_ids = tuple(affected_body_ids)
            if not affected_body_ids or any(not isinstance(v, str) or not v for v in affected_body_ids):
                raise ValueError("affected_body_ids must contain nonempty body names")
            if len(set(affected_body_ids)) != len(affected_body_ids):
                raise ValueError("affected_body_ids must not contain duplicate names")
        if interaction_range_nm is not None:
            interaction_range_nm = float(interaction_range_nm)
            if not math.isfinite(interaction_range_nm) or interaction_range_nm <= 0:
                raise ValueError("interaction_range_nm must be finite and positive")
        self.energy_fn = energy_fn
        self.force_fn = force_fn
        self.name = name
        self.config_key = config_key
        self.affected_body_ids = affected_body_ids
        self.interaction_range_nm = interaction_range_nm

    def initialize(self, system: Any, context: Any) -> None:
        _geometry(system, context, self.affected_body_ids)

    def energy(self, system: Any, context: Any) -> torch.Tensor:
        """Return MC energy independently of diagnostics, without retaining a graph."""
        with torch.no_grad():
            geometry = _geometry(system, context, self.affected_body_ids)
            reference = next(iter(geometry.positions.values()))
            return _scalar_energy(self.energy_fn(geometry, context), reference).detach()

    def compute(self, system: Any, context: Any, diagnostics: bool = False) -> InteractionResult:
        geometry = _geometry(system, context, self.affected_body_ids)
        if self.force_fn is not None:
            with torch.no_grad():
                raw = self.force_fn(geometry, context)
                if isinstance(raw, InteractionResult):
                    result = InteractionResult(dict(raw.nodal_wrenches), dict(raw.generalized_forces),
                                               diagnostics=dict(raw.diagnostics) if diagnostics else {})
                elif isinstance(raw, Mapping):
                    result = InteractionResult(nodal_wrenches=dict(raw))
                else:
                    raise TypeError("force_fn must return a NodalWrench mapping or InteractionResult")
                self._validate_forces(result, system, geometry)
                if diagnostics:
                    reference = next(iter(geometry.positions.values()))
                    result.energy = _scalar_energy(self.energy_fn(geometry, context), reference).detach()
                return result
        # This must work inside an outer no_grad/inference block without changing
        # or attaching a graph to the simulation's reconstructed state.
        with torch.inference_mode(False), torch.enable_grad():
            positions = {name: x.detach().clone().requires_grad_(True) for name, x in geometry.positions.items()}
            rotations = {name: x.new_zeros(x.shape).requires_grad_(True) for name, x in positions.items()}
            orientations = {
                name: torch.bmm(exp_so3_batch(rotations[name]), geometry.orientations[name].detach().clone())
                for name in positions
            }
            differentiable = PotentialGeometry(MappingProxyType(positions), MappingProxyType(orientations), geometry.box_nm)
            reference = next(iter(positions.values()))
            value = _scalar_energy(self.energy_fn(differentiable, context), reference)
            inputs = tuple(positions.values()) + tuple(rotations.values())
            gradients = (torch.autograd.grad(value, inputs, allow_unused=True)
                         if value.requires_grad else (None,) * len(inputs))
            n = len(positions)
            nodal = {}
            for i, (name, x) in enumerate(positions.items()):
                force, moment = gradients[i], gradients[i + n]
                nodal[name] = NodalWrench(
                    torch.zeros_like(x) if force is None else -force.detach(),
                    torch.zeros_like(x) if moment is None else -moment.detach(),
                )
            result = InteractionResult(nodal_wrenches=nodal, energy=value.detach() if diagnostics else None)
        self._validate_forces(result, system, geometry)
        return result

    @staticmethod
    def _validate_forces(result: InteractionResult, system: Any, geometry: PotentialGeometry) -> None:
        for name, wrench in result.nodal_wrenches.items():
            if name not in geometry.positions:
                raise KeyError(f"force body {name!r} is outside affected_body_ids")
            if not isinstance(wrench, NodalWrench):
                raise TypeError("nodal force entries must be NodalWrench objects")
            reference = geometry.positions[name]
            for tensor in (wrench.force, wrench.moment):
                PotentialInteraction._validate_tensor(tensor, reference, reference.shape)
        for name, force in result.generalized_forces.items():
            if name not in geometry.positions:
                raise KeyError(f"force body {name!r} is outside affected_body_ids")
            if not isinstance(force, GeneralizedForce):
                raise TypeError("generalized force entries must be GeneralizedForce objects")
            reference = geometry.positions[name]
            for tensor, shape in ((force.translation, (3,)), (force.rotation, (3,)),
                                  (force.modal, (system.bodies[name].model.n_mode,))):
                PotentialInteraction._validate_tensor(tensor, reference, shape)

    @staticmethod
    def _validate_tensor(tensor: Any, reference: torch.Tensor, shape: Any) -> None:
        if not isinstance(tensor, torch.Tensor) or tensor.shape != shape:
            raise ValueError(f"force tensor must have shape {tuple(shape)}")
        if tensor.device != reference.device or tensor.dtype != reference.dtype:
            raise ValueError("force tensors must share geometry device and dtype")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("force tensors must be finite")

    def state_dict(self) -> dict[str, Any]:
        """Return callback state and identity; callback code stays in user setup."""
        state = {"version": 1, "config_key": self.config_key}
        for key, callback in (("energy", self.energy_fn), ("force", self.force_fn)):
            saver = getattr(callback, "state_dict", None)
            state[key] = copy.deepcopy(saver()) if callable(saver) else None
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("version") != 1 or state.get("config_key") != self.config_key:
            raise ValueError("potential checkpoint version or config_key differs")
        pending = []
        for key, callback in (("energy", self.energy_fn), ("force", self.force_fn)):
            if state.get(key) is not None:
                loader = getattr(callback, "load_state_dict", None)
                if not callable(loader):
                    raise ValueError(f"{key} callback cannot restore checkpoint state")
                pending.append((loader, copy.deepcopy(state[key])))
        for loader, value in pending:
            loader(value)


class MorsePairPotential(PotentialInteraction):
    """Conservative example between two nodes, optionally energy-shifted at cutoff.

    ``U = epsilon * ((1 - exp(-a * (r-r0)))**2 - 1)``. With a cutoff,
    subtract U(cutoff) inside and use zero outside. This continuous potential
    has a discontinuous force at cutoff. Minimum-image distances are used when
    the context provides a box. The tiny-distance clamp makes U constant below
    1e-12 nm, so its differentiated force there is zero.
    """

    def __init__(self, body_a: str, node_a: int, body_b: str, node_b: int, *,
                 epsilon_pn_nm: float, inverse_width_per_nm: float,
                 equilibrium_distance_nm: float, cutoff_nm: float | None = None,
                 name: str = "morse_pair") -> None:
        for index in (node_a, node_b):
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError("Morse node indices must be nonnegative integers")
        values = (float(epsilon_pn_nm), float(inverse_width_per_nm), float(equilibrium_distance_nm))
        if not all(math.isfinite(v) for v in values) or values[0] < 0 or values[1] <= 0 or values[2] < 0:
            raise ValueError("Morse parameters require epsilon >= 0, width > 0 and distance >= 0")
        self.body_a, self.node_a, self.body_b, self.node_b = body_a, node_a, body_b, node_b
        self.epsilon_pn_nm, self.inverse_width_per_nm, self.equilibrium_distance_nm = values
        self.cutoff_nm = None if cutoff_nm is None else float(cutoff_nm)
        config = dict(kind="morse_pair_v1", body_a=body_a, node_a=node_a, body_b=body_b, node_b=node_b,
                      epsilon_pn_nm=values[0], inverse_width_per_nm=values[1],
                      equilibrium_distance_nm=values[2], cutoff_nm=self.cutoff_nm)
        super().__init__(self._potential, name=name, config_key=json.dumps(config, sort_keys=True),
                         affected_body_ids=tuple(dict.fromkeys((body_a, body_b))), interaction_range_nm=cutoff_nm)

    def initialize(self, system: Any, context: Any) -> None:
        super().initialize(system, context)
        for name, index in ((self.body_a, self.node_a), (self.body_b, self.node_b)):
            if index >= system.bodies[name].model.n_node:
                raise IndexError(f"Morse node index is out of range for body {name!r}")

    def _potential(self, geometry: PotentialGeometry, context: Any) -> torch.Tensor:
        r = torch.linalg.vector_norm(geometry.displacement(self.body_a, self.node_a, self.body_b, self.node_b)).clamp_min(1e-12)
        z = torch.exp(-self.inverse_width_per_nm * (r - self.equilibrium_distance_nm))
        value = self.epsilon_pn_nm * ((1 - z)**2 - 1)
        if self.cutoff_nm is not None:
            zc = math.exp(-self.inverse_width_per_nm * (self.cutoff_nm - self.equilibrium_distance_nm))
            shift = self.epsilon_pn_nm * ((1 - zc)**2 - 1)
            value = torch.where(r < self.cutoff_nm, value - shift, torch.zeros_like(value))
        return value
