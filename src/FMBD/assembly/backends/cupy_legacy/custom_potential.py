"""Custom capture + calibrated Morse docking, using the FMBD interaction protocol.

This is the experiment potential, not a copy of the framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral
from typing import Any, Sequence

import torch

from FMBD.core.forces import GeneralizedForce
from FMBD.interaction.base import InteractionResult


@dataclass(frozen=True)
class DockingMorseParameters:
    """Optional short-range docking well, evaluated in the binding pair batch.

    This is added to the broad capture potential. ``rest_distance_nm`` is the
    minimum of the Morse term ALONE, not the equilibrium after DH is included.
    Use ``calibrate_docking_morse`` to balance a known nonbinding wrench at an
    intended docked geometry. All three physical parameters accept scalars or
    one value per binding pair. Depth is in kBT, inverse range in nm^-1.
    """

    rest_distance_nm: Any
    depth_kbt: Any = 8.0
    inverse_range_nm: Any = 3.0
    switch_on_nm: float = 1.0
    cutoff_nm: float = 2.0


@dataclass
class CalibratedCaptureInteraction:
    """Smooth, reversible attraction for all listed candidate endpoint pairs.

    Each row of ``pairs`` is ``(body_a, node_a, body_b, node_b)`` with zero-based
    body-local node indices. List all eligible body/port pairs in ONE instance.
    No orientation variables, bound/unbound state, or automatic valence rule
    are introduced. A candidate pair remains present after moving apart.

    With d = depth_kbt, w = width_nm, and a seventh-degree C3 switch S(r),
    U_p = -kBT log(1 + expm1(d_p) S(r_p) exp(-(r_p-r0_p)^2/(2w_p^2))).
    Force includes the derivative of S. S is one up to switch_on_nm and zero
    from cutoff_nm. r0, width and depth accept scalars or one value per row.

    Optional ``docking`` adds a short-range, independently stiff Morse well
    D*(exp(-2*a*(r-rm))-2*exp(-a*(r-rm))) times its own C3 switch. Its force
    includes the switch derivative. This enables a nonzero attractive preload
    at the intended combined DH/binding equilibrium. With docking=None the
    original capture-only potential is retained.

    Initialization packs unique attachment nodes, endpoint indices, parameters
    and attachment-mode matrices. compute has no Python loop over candidate
    pairs, CPU tensor transfer, or host read of a device scalar. Only used
    attachment nodes enter the force projection. Different bodies may have
    different node/mode counts, but must share a device and floating dtype.
    Reinitialize after editing candidates, parameters, or body models.
    """

    pairs: Sequence[tuple[str, int, str, int]]
    rest_distance_nm: Any = 0.38
    width_nm: Any = 1.0
    depth_kbt: Any = 2.0
    temperature: float = 300.0
    switch_on_nm: float = 4.0
    cutoff_nm: float = 6.0
    name: str = "distance_binding"
    docking: DockingMorseParameters | None = None
    _names: tuple[str, ...] | None = field(default=None, init=False, repr=False)
    _nodes: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    _groups: list[Any] = field(default_factory=list, init=False, repr=False)
    _index_a: torch.Tensor | None = field(default=None, init=False, repr=False)
    _index_b: torch.Tensor | None = field(default=None, init=False, repr=False)
    _rest: torch.Tensor | None = field(default=None, init=False, repr=False)
    _inverse_width2: torch.Tensor | None = field(default=None, init=False, repr=False)
    _amplitude: torch.Tensor | None = field(default=None, init=False, repr=False)
    _kBT: float = field(default=0.0, init=False, repr=False)
    _docking_parameters: Any = field(default=None, init=False, repr=False)

    def initialize(self, system: Any, context: Any) -> None:
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not (math.isfinite(self.switch_on_nm) and math.isfinite(self.cutoff_nm)
                and 0 < self.switch_on_nm < self.cutoff_nm):
            raise ValueError("require 0 < switch_on_nm < cutoff_nm, both finite")
        rows = list(self.pairs)
        if not rows:
            raise ValueError("pairs must contain at least one candidate endpoint pair")
        nodes, normalized, seen = {}, [], set()
        for row in rows:
            if len(row) != 4:
                raise ValueError("each pair must be (body_a, node_a, body_b, node_b)")
            a, ia, b, ib = row
            for name, node in ((a, ia), (b, ib)):
                if name not in system.bodies:
                    raise KeyError(f"binding body {name!r} does not exist")
                if not isinstance(node, Integral) or isinstance(node, bool):
                    raise TypeError("binding node indices must be integers")
                if node < 0 or node >= system.bodies[name].model.n_node:
                    raise IndexError(f"binding node out of range for body {name!r}")
                nodes.setdefault(name, set()).add(int(node))
            endpoints = ((a, int(ia)), (b, int(ib)))
            if endpoints[0] == endpoints[1]:
                raise ValueError("a node cannot bind to itself")
            key = frozenset(endpoints)
            if key in seen:
                raise ValueError("duplicate binding endpoint pair would double-count its energy")
            seen.add(key)
            normalized.append((a, int(ia), b, int(ib)))
        names = tuple(nodes)
        first = system.bodies[names[0]].model.X
        if not first.is_floating_point():
            raise TypeError("binding coordinates must use a floating dtype")
        for name in names:
            x = system.bodies[name].model.X
            if x.device != first.device or x.dtype != first.dtype:
                raise ValueError("binding bodies must share device and dtype")

        def parameter(value, name):
            tensor = torch.as_tensor(value, device=first.device, dtype=first.dtype)
            try:
                tensor = torch.broadcast_to(tensor, (len(rows),)).detach().clone()
            except RuntimeError as error:
                raise ValueError(f"{name} must be scalar or have one value per pair") from error
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} must contain finite values")
            return tensor

        rest = parameter(self.rest_distance_nm, "rest_distance_nm")
        width = parameter(self.width_nm, "width_nm")
        depth = parameter(self.depth_kbt, "depth_kbt")
        if bool(((rest < 0) | (rest >= self.switch_on_nm)).any()):
            raise ValueError("rest distances must satisfy 0 <= r0 < switch_on_nm")
        if bool((width <= 0).any()) or bool((depth < 0).any()):
            raise ValueError("width must be positive and depth must be nonnegative")
        amplitude = torch.expm1(depth)
        inverse_width2 = width.reciprocal().square()
        if not bool(torch.isfinite(amplitude).all() & torch.isfinite(inverse_width2).all()):
            raise ValueError("binding parameters exceed the representable range of the chosen dtype")
        self._docking_parameters = None
        if self.docking is not None:
            dock = self.docking
            if not isinstance(dock, DockingMorseParameters):
                raise TypeError("docking must be DockingMorseParameters or None")
            if not (math.isfinite(dock.switch_on_nm) and math.isfinite(dock.cutoff_nm)
                    and 0 < dock.switch_on_nm < dock.cutoff_nm <= self.cutoff_nm):
                raise ValueError("require 0 < docking switch_on < docking cutoff <= binding cutoff")
            dock_rest = parameter(dock.rest_distance_nm, "docking rest_distance_nm")
            dock_depth = parameter(dock.depth_kbt, "docking depth_kbt")
            dock_alpha = parameter(dock.inverse_range_nm, "docking inverse_range_nm")
            if bool(((dock_rest < 0) | (dock_rest >= dock.switch_on_nm)).any()):
                raise ValueError("docking rest distances must be below the docking switch-on distance")
            if bool(((dock_depth < 0) | (dock_alpha <= 0)).any()):
                raise ValueError("docking depth must be nonnegative and inverse range positive")
            dock_energy = dock_depth * (0.013806504*self.temperature)
            # r >= 0 bounds the largest exponential on the compressive branch.
            maximum_z = torch.exp(dock_alpha*dock_rest)
            if not bool(torch.isfinite(dock_energy*maximum_z.square()).all()):
                raise ValueError("docking parameters overflow the selected floating dtype")
            self._docking_parameters = (dock_rest, dock_energy, dock_alpha,
                                        dock.switch_on_nm, dock.cutoff_nm)

        # Compact layout: each attachment node appears once, even when it can
        # interact with many potential partners. Nonattachment nodes are not
        # gathered, zero-filled, or projected by this interaction.
        self._nodes, compact, groups = {}, {}, {}
        offset = 0
        for name in names:
            selected = sorted(nodes[name])
            ids = torch.tensor(selected, device=first.device, dtype=torch.long)
            self._nodes[name] = ids
            for local, node in enumerate(selected):
                compact[(name, node)] = offset + local
            model = system.bodies[name].model
            groups.setdefault((len(selected), model.n_mode), []).append((name, offset))
            offset += len(selected)
        self._groups = []
        for entries in groups.values():
            group_names = tuple(name for name, _ in entries)
            indices = torch.stack([
                torch.arange(start, start+len(self._nodes[name]), device=first.device)
                for name, start in entries
            ])
            phi = torch.stack([
                system.bodies[name].model.phi_pos[self._nodes[name]].detach()
                for name in group_names
            ])
            self._groups.append((group_names, indices, phi.reshape(len(entries), phi.shape[1]*3, phi.shape[-1])))
        self._index_a = torch.tensor([compact[(a, ia)] for a, ia, _, _ in normalized], device=first.device)
        self._index_b = torch.tensor([compact[(b, ib)] for _, _, b, ib in normalized], device=first.device)
        self._rest, self._inverse_width2, self._amplitude = rest, inverse_width2, amplitude
        self._kBT = 0.013806504 * self.temperature  # pN nm
        self._names = names

    def compute(self, system: Any, context: Any, diagnostics: bool = False) -> InteractionResult:
        if self._names is None:
            self.initialize(system, context)
        assert self._names is not None and self._index_a is not None and self._index_b is not None
        assert self._rest is not None and self._inverse_width2 is not None and self._amplitude is not None
        reconstructions = [system.bodies[name].reconstruction for name in self._names]
        if any(rec is None for rec in reconstructions):
            raise RuntimeError("binding bodies must be reconstructed before force evaluation")
        xyz = torch.cat([rec.x[self._nodes[name]] for name, rec in zip(self._names, reconstructions)])
        delta = xyz[self._index_b] - xyz[self._index_a]
        distance = torch.linalg.vector_norm(delta, dim=1)
        dr = distance - self._rest
        z = ((distance-self.switch_on_nm)/(self.cutoff_nm-self.switch_on_nm)).clamp(0., 1.)
        one_minus_z = 1. - z
        # Factored form avoids cancellation of the seventh-degree polynomial
        # near its outer endpoint. Its first three derivatives vanish there.
        switch = one_minus_z.pow(4) * (1. + z*(4. + z*(10. + 20.*z)))
        dswitch = -140.*z.pow(3)*one_minus_z.pow(3)/(self.cutoff_nm-self.switch_on_nm)
        gaussian = torch.exp(-0.5*dr.square()*self._inverse_width2)
        weight = self._amplitude * gaussian
        radial = self._kBT * weight/(1. + weight*switch) * (
            dr*self._inverse_width2*switch - dswitch)
        energy = -self._kBT*torch.log1p(weight*switch).sum() if diagnostics else None
        if self._docking_parameters is not None:
            rest, depth, alpha, inner, outer = self._docking_parameters
            zd = ((distance-inner)/(outer-inner)).clamp(0., 1.)
            remaining = 1.-zd
            sd = remaining.pow(4)*(1.+zd*(4.+zd*(10.+20.*zd)))
            dsd = -140.*zd.pow(3)*remaining.pow(3)/(outer-inner)
            exponential = torch.exp(-alpha*(distance-rest))
            morse_energy = depth*(exponential.square()-2.*exponential)
            morse_derivative = 2.*depth*alpha*exponential*(1.-exponential)
            radial = radial + sd*morse_derivative + dsd*morse_energy
            if diagnostics:
                energy = energy + (sd*morse_energy).sum()
        pair_force = (radial/distance.clamp_min(1e-12))[:, None] * delta
        node_force = torch.zeros_like(xyz)
        node_force.index_add_(0, self._index_a, pair_force)
        node_force.index_add_(0, self._index_b, -pair_force)

        generalized = {}
        for names, indices, phi in self._groups:
            forces = node_force[indices]
            rotations = torch.stack([system.bodies[name].state.R for name in names])
            centers = torch.stack([system.bodies[name].state.c for name in names])
            lever = xyz[indices] - centers[:, None, :]
            translation = forces.sum(dim=1)
            rotation = torch.linalg.cross(lever, forces, dim=-1).sum(dim=1)
            local = torch.bmm(forces, rotations).reshape(len(names), 1, -1)
            modal = torch.bmm(local, phi).squeeze(1)
            for index, name in enumerate(names):
                generalized[name] = GeneralizedForce(translation[index], rotation[index], modal[index])
        detail = {"n_pairs": self._index_a.numel(), "distances_nm": distance.detach(),
                  "radial_forces_pN": radial.detach()} if diagnostics else {}
        return InteractionResult(generalized_forces=generalized, energy=energy, diagnostics=detail)
