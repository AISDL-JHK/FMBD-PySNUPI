"""System-independent FMBD simulation orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from FMBD.core.elasticity import linear_reduced_force_and_energy
from FMBD.core.forces import GeneralizedForce, NodalWrench
from FMBD.core.projection import project_nodal_wrench
from FMBD.core.projection import project_nodal_wrenches_batch
from FMBD.core.batching import grouped_bodies
from FMBD.core.batching import BodyBatch
from FMBD.constitutive.base import InternalForceModel, validate_batch_result
import torch


@dataclass
class StepResult:
    context: Any
    forces: dict[str, GeneralizedForce]
    energies: dict[str, Any]
    interaction_diagnostics: dict[str, dict[str, Any]]
    integrator_diagnostics: dict[str, dict[str, Any]]


def _constitutive_model_signature(model):
    """Cheap cache key for mutable Torch geometry; never copy device values."""
    tensors = []
    for name in ('phi', 'X', 'Q0', 'phi_pos', 'phi_rot'):
        value = getattr(model, name)
        try:
            version = value._version
        except RuntimeError:
            # Inference tensors cannot expose mutation counters. Their providers
            # must validate actual content each time instead of trusting ids.
            return None
        tensors.append((id(value), version, tuple(value.shape), value.device,
                        value.dtype, value.requires_grad))
    return (model.n_node, model.n_mode, model.n_respod_mode, tuple(tensors))


@dataclass
class Simulation:
    system: Any
    protocol: Any
    integrator: Any
    observers: list[Any] | tuple[Any, ...] = ()
    output_dir: str | Path | None = None
    internal_force_model: Mapping[str, InternalForceModel] | None = field(default=None, kw_only=True)
    _initialized: bool = False
    last_completed_step: int | None = None

    def __post_init__(self) -> None:
        """Attach the framework-default output log when an output directory is given."""
        self.observers = list(self.observers)
        self.internal_force_model = dict(self.internal_force_model or {})
        self._internal_force_plan = None
        self._constitutive_groups()
        if self.output_dir is None:
            return
        from FMBD.observer.log import SimulationLogWriter
        if not any(isinstance(observer, SimulationLogWriter) for observer in self.observers):
            self.observers.append(SimulationLogWriter(Path(self.output_dir) / "simulation.log"))
        from FMBD.observer import MMCIFTopologyWriter, PSFTopologyWriter, PDBTopologyWriter
        if not any(isinstance(observer, (MMCIFTopologyWriter, PSFTopologyWriter, PDBTopologyWriter))
                   for observer in self.observers):
            self.observers.append(MMCIFTopologyWriter(Path(self.output_dir) / "system.cif"))

    def _constitutive_groups(self):
        """Validate changed registrations and group only identical model/provider pairs."""
        models = self.internal_force_model
        if not models:
            return ()
        unknown = set(models).difference(self.system.bodies)
        if unknown:
            raise ValueError(f"Internal force model registered for unknown bodies: {sorted(unknown)}")
        model_signatures = {}
        for name, body in self.system.bodies.items():
            if name in models and id(body.model) not in model_signatures:
                model_signatures[id(body.model)] = _constitutive_model_signature(body.model)
        cacheable = all(value is not None for value in model_signatures.values())
        signature = tuple((name, id(body), id(body.model), id(models.get(name)),
                           model_signatures.get(id(body.model)) if name in models else None)
                          for name, body in self.system.bodies.items())
        if cacheable and self._internal_force_plan is not None and self._internal_force_plan[0] == signature:
            return self._internal_force_plan[1]
        groups = {}
        validated = set()
        for name, body in self.system.bodies.items():
            if name not in models:
                continue
            provider = models[name]
            if not callable(getattr(provider, 'validate_model', None)) or not callable(getattr(provider, 'force_batch', None)):
                raise TypeError('Internal force models require validate_model() and force_batch()')
            key = (id(provider), id(body.model))
            if key not in validated:
                provider.validate_model(body.model)
                validated.add(key)
            groups.setdefault(key, (provider, []))[1].append((name, body))
        result = tuple((provider, BodyBatch(entries)) for provider, entries in groups.values())
        self._internal_force_plan = (signature, result) if cacheable else None
        return result

    def initialize(self) -> None:
        from FMBD.observer.trajectory import DCDTrajectoryWriter
        from FMBD.observer.log import SimulationLogWriter
        trajectory = next((observer for observer in self.observers
                           if isinstance(observer, DCDTrajectoryWriter)), None)
        if trajectory is not None:
            for observer in self.observers:
                if isinstance(observer, SimulationLogWriter):
                    observer.every = trajectory.every
        self._constitutive_groups()
        self.system.reconstruct_all()
        context0 = self.protocol.context(self.last_completed_step or 0)
        for interaction in self.system.interactions:
            interaction.initialize(self.system, context0)
        for observer in self.observers:
            observer.on_start(self, context0)
        self._initialized = True

    def evaluate_forces(self, context, diagnostics: bool = False) -> tuple[dict[str, GeneralizedForce], dict[str, Any], dict[str, dict[str, Any]]]:
        energies: dict[str, Any] = {}
        constitutive_groups = self._constitutive_groups()
        batching=getattr(self.system,'batch_bodies',False) and len(self.system.bodies)>1
        if batching:
            nodal,forces={},{}
            groups=grouped_bodies(self.system)
            for group in groups:
                model=group.bodies[0].model
                q=group.state('q')
                linear_entries = ([(name, body) for name, body in zip(group.names, group.bodies)
                                   if name not in self.internal_force_model]
                                  if self.internal_force_model else None)
                if linear_entries is None or len(linear_entries) == len(group.bodies):
                    modal = -group.apply('K', q)
                else:
                    modal = torch.zeros_like(q)
                    if linear_entries:
                        linear_group = BodyBatch(linear_entries)
                        linear_modal = -linear_group.apply('K', linear_group.state('q'))
                        linear_indices = {name: i for i, name in enumerate(linear_group.names)}
                        for i, name in enumerate(group.names):
                            if name in linear_indices:
                                modal[i] = linear_modal[linear_indices[name]]
                ft=model.X.new_zeros((len(group.bodies),3))
                fr=torch.zeros_like(ft)
                strain=-0.5*(q*modal).sum(dim=1) if diagnostics else None
                for i,name in enumerate(group.names):
                    forces[name]=GeneralizedForce(ft[i],fr[i],modal[i])
                    if diagnostics and name not in self.internal_force_model:
                        energies[f'body.{name}.strain']=strain[i]
        else:
            nodal = {}
            forces = {name: GeneralizedForce.zeros(body.model.n_mode, device=body.model.X.device, dtype=body.model.X.dtype) for name, body in self.system.bodies.items()}
            for name, body in self.system.bodies.items():
                if name in self.internal_force_model:
                    continue
                restoring_force, strain_energy = linear_reduced_force_and_energy(body, diagnostics=diagnostics)
                forces[name].modal.add_(restoring_force)
                if strain_energy is not None:
                    energies[f"body.{name}.strain"] = strain_energy
        for provider, group in constitutive_groups:
            q = group.state('q')
            displacement = torch.stack([body.reconstruction.U for body in group.bodies])
            positions = torch.stack([body.reconstruction.y for body in group.bodies])
            kwargs = dict(displacement=displacement, positions=positions)
            restoring = validate_batch_result(provider.force_batch(q, **kwargs), q)
            for i, name in enumerate(group.names):
                forces[name].modal.add_(restoring[i])
            energy_fn = getattr(provider, 'energy_batch', None)
            if diagnostics and callable(energy_fn):
                values = validate_batch_result(energy_fn(q, **kwargs), q, energy=True)
                for i, name in enumerate(group.names):
                    energies[f'body.{name}.strain'] = values[i]
        interaction_diagnostics: dict[str, dict[str, Any]] = {}
        from FMBD.interaction.single_strand import SingleStrandBeamInteraction
        from FMBD.interaction.tether import SingleStrandTetherInteraction
        linker_results = {}
        if getattr(self.system, 'batch_linkers', True):
            linker_groups = {}
            for index, interaction in enumerate(self.system.interactions):
                if type(interaction) in (SingleStrandBeamInteraction, SingleStrandTetherInteraction):
                    tensor = self.system.bodies[interaction.body_a].model.X
                    key = (type(interaction), interaction.parameters, tensor.device, tensor.dtype)
                    linker_groups.setdefault(key, []).append((index, interaction))
            for entries in linker_groups.values():
                results = type(entries[0][1]).compute_batch(
                    [entry[1] for entry in entries], self.system, context, diagnostics)
                linker_results.update(zip((entry[0] for entry in entries), results))
        for index, interaction in enumerate(self.system.interactions):
            result = linker_results[index] if index in linker_results else interaction.compute(self.system, context, diagnostics=diagnostics)
            for name, wrench in result.nodal_wrenches.items():
                if name in nodal:
                    nodal[name].add_(wrench)
                else:
                    # Interaction buffers may be reused. Never mutate or
                    # return an alias of a contributor's own force storage.
                    nodal[name] = NodalWrench(wrench.force.clone(), wrench.moment.clone())
            for name, force in result.generalized_forces.items():
                forces[name].add_(force)
            if result.energy is not None:
                if interaction.name in energies:
                    energies[interaction.name] = energies[interaction.name] + result.energy
                else:
                    energies[interaction.name] = result.energy
            if diagnostics:
                interaction_diagnostics[interaction.name] = result.diagnostics
        if batching:
            for group in groups:
                entries=[(name,body) for name,body in zip(group.names,group.bodies) if name in nodal]
                if not entries:
                    continue
                loaded=group if len(entries)==len(group.bodies) else BodyBatch(entries)
                projected=project_nodal_wrenches_batch(loaded,nodal)
                for name,force in projected.items():
                    forces[name].add_(force)
        else:
            for name, wrench in nodal.items():
                forces[name].add_(project_nodal_wrench(self.system.bodies[name], wrench))
        return forces, energies, interaction_diagnostics

    def step(self, step: int, diagnostics: bool = False) -> StepResult:
        if not self._initialized:
            self.initialize()
        from FMBD.observer.log import SimulationLogWriter
        diagnostics = diagnostics or any(
            isinstance(observer, SimulationLogWriter) and (step + 1) % observer.every == 0
            for observer in self.observers)
        context = self.protocol.context(step)
        forces, energies, interaction_diagnostics = self.evaluate_forces(context, diagnostics)
        integrator_diagnostics = self.integrator.step(
            self.system,
            forces,
            context,
            force_evaluator=lambda midpoint_context: self.evaluate_forces(midpoint_context)[0],
            diagnostics=diagnostics,
        )
        self.system.reconstruct_all()
        self.last_completed_step = step + 1
        result = StepResult(context, forces, energies, interaction_diagnostics, integrator_diagnostics)
        for observer in self.observers:
            observer.on_step(self, result)
        return result

    def finish(self) -> None:
        for observer in self.observers:
            observer.on_finish(self)
        if self.output_dir is not None and self._initialized:
            self.save_restart(Path(self.output_dir) / 'restart.pt')

    def save_restart(self, path) -> None:
        from FMBD.restart import save_restart
        save_restart(self, path)

    def load_restart(self, path):
        from FMBD.restart import load_restart
        return load_restart(self, path)

    def run(
        self,
        n_steps: int | None = None,
        *,
        diagnostics_every: int | None = None,
        callback: Callable[[StepResult], None] | None = None,
    ) -> None:
        """Run a finite protocol and always finalize registered observers.

        ``callback`` receives every completed step and is the appropriate place
        for application-specific logging or checkpoints.
        """
        if n_steps is None:
            try:
                n_steps = self.protocol.n_steps - (self.last_completed_step or 0)
            except AttributeError as exc:
                raise ValueError("n_steps is required for a protocol without n_steps") from exc
        try:
            start_step = self.last_completed_step or 0
            for step in range(start_step, start_step + n_steps):
                diagnostics = diagnostics_every is not None and (step + 1) % diagnostics_every == 0
                result = self.step(step, diagnostics=diagnostics)
                if callback is not None:
                    callback(result)
        finally:
            self.finish()
