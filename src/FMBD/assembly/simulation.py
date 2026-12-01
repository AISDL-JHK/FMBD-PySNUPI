"""Reference Torch MC/FMBD coordinator built on the public FMBD runtime.

Custom interactions are evaluated through their public energy/compute methods.
This correctness path does not claim the fused performance of the preset CUDA
backend and deliberately makes no generic FPT jumps.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import time
from datetime import datetime, timezone
from typing import Any
import torch
from FMBD import FMBDSystem, Simulation, IntegratorOptions, OverdampedFMBDIntegrator
from FMBD.protocol import SimulationContext
from FMBD.math.so3 import exp_so3
from .config import AssemblyOptions, BindingSite, DockingRule
from .state import connected_components, minimum_image, make_cluster


@dataclass
class AssemblyStepResult:
    context: SimulationContext
    phase: str
    active_groups: tuple[tuple[str, ...], ...]
    stats: dict[str, int]
    forces: dict = field(default_factory=dict)
    energies: dict = field(default_factory=dict)
    interaction_diagnostics: dict = field(default_factory=dict)
    integrator_diagnostics: dict = field(default_factory=dict)


class _Clock:
    def __init__(self, owner):
        self.owner = owner
    def context(self, step):
        return self.owner._context(step, self.owner.integrator.dt)


class AssemblySimulation:
    """Hybrid coordinator for bodies registered in an existing FMBDSystem.

    Energy-capable finite-range pair interactions can enter rigid MC outside
    their support. Unbounded, many-body, and force-only interactions retain
    their affected bodies in FMBD. No unsafe zero-energy approximation is made.
    Input bodies must be dynamic, share a device and floating dtype, and use
    NMA without residual OU. Node/mode counts and body models may differ.
    The supplied system remains the authoritative state.
    """
    def __init__(self, system: FMBDSystem, *, options: AssemblyOptions | None = None,
                 binding_sites=(), docking_rules=(), observers=(), output_dir=None,
                 integrator=None):
        self.system = system
        self.options = options or AssemblyOptions()
        self.binding_sites = tuple(binding_sites)
        self.docking_rules = tuple(docking_rules)
        self.observers = list(observers)
        self.output_dir = None if output_dir is None else Path(output_dir)
        if not system.bodies:
            raise ValueError('assembly requires at least one body')
        models = [b.model for b in system.bodies.values()]
        first = models[0].X
        if not first.is_floating_point() or any(
            m.X.device != first.device or m.X.dtype != first.dtype for m in models
        ):
            raise ValueError('assembly body models must share a device and floating dtype')
        if any(m.n_respod_mode for m in models):
            raise ValueError('assembly reference backend currently supports NMA without OU')
        if any(not b.dynamic for b in system.bodies.values()):
            raise ValueError('assembly requires dynamic bodies')
        self.generator = torch.Generator(device=first.device).manual_seed(self.options.seed)
        self.integrator = integrator or OverdampedFMBDIntegrator(self.options.dt_fmbd_ps,
            IntegratorOptions(scheme='euler_brownian', internal_scheme='nma'), generator=self.generator)
        if self.integrator.options.internal_scheme != 'nma':
            raise ValueError('assembly requires internal_scheme=nma')
        if self.integrator.generator is None:
            self.integrator.generator = self.generator
        self.time_ps = 0.0
        self.last_completed_step = 0
        self._fine_step = 0
        self._fine_time = 0.0
        self._initialized = False
        self._finished = False
        self._state_valid = True
        self._advancing = False
        self._started = None
        self._output = None
        self._clusters = {}
        self.active_groups = ()
        self.bonds = {}  # (site_name, site_name) -> rule index
        self.dwell_since = {}
        self.release_since = {}
        self.relaxation = {}  # bond -> {started_ps, until_ps}
        self.stats = dict(mc_sweeps=0, mc_attempts=0, mc_accepted=0,
                          fmbd_steps=0, fmbd_body_steps=0, rigidifications=0,
                          encounters=0, reentries=0, joins=0, dockings=0, releases=0)
        self.event_history = []
        self._seen_pairs = set()
        self._sites = {s.name: s for s in self.binding_sites}
        if len(self._sites) != len(self.binding_sites):
            raise ValueError('binding site names must be unique')
        for site in self.binding_sites:
            if site.body not in system.bodies or max(site.nodes) >= system.bodies[site.body].model.n_node:
                raise ValueError(f'invalid body or nodes in binding site {site.name}')
        kinds = [(r.kind_a, r.kind_b) for r in self.docking_rules]
        if len({tuple(sorted(k)) for k in kinds}) != len(kinds):
            raise ValueError('only one docking rule per unordered kind pair is supported')
        names = [i.name for i in system.interactions]
        if len(set(names)) != len(names):
            raise ValueError('assembly interaction names must be unique')
        for interaction in system.interactions:
            ids = getattr(interaction, 'affected_body_ids', None)
            if ids is not None and (not ids or set(ids)-set(system.bodies)):
                raise ValueError(f'invalid affected_body_ids for {interaction.name}')
            radius = getattr(interaction, 'interaction_range_nm', None)
            if radius is not None and (not math.isfinite(radius) or radius <= 0):
                raise ValueError('interaction_range_nm must be finite and positive')
        for rule in self.docking_rules:
            if rule.energy_name is not None:
                candidates = [i for i in system.interactions if i.name == rule.energy_name]
                if not candidates or not getattr(candidates[0], 'conservative', False):
                    raise ValueError('docking energy_name requires a conservative potential')
        self._sim = Simulation(system, _Clock(self), self.integrator)

    @property
    def time_us(self):
        return self.time_ps / 1.e6

    @property
    def clusters(self):
        edges = [(self._sites[a].body, self._sites[b].body) for a, b in self.bonds]
        return connected_components(self.system.bodies, edges)

    @property
    def active(self):
        return {n for group in self.active_groups for n in group}

    def _context(self, step=None, dt=None):
        return SimulationContext(step=self._fine_step if step is None else step,
            time=self._fine_time, dt=self.options.dt_fmbd_ps if dt is None else dt,
            temperature=self.options.temperature_K, kBT=self.options.kBT,
            environment={'box_nm': self.options.box_nm})

    def _event(self, event, **details):
        row = dict(event=event, time_ps=self.time_ps, time_us=self.time_us,
                   wall_time=datetime.now(timezone.utc).isoformat(), **details)
        self.event_history.append(row)
        if self._output is not None:
            self._output.event(row)

    def initialize(self):
        if self._initialized:
            return
        if not getattr(self, '_restored', False):
            self._sim.initialize()  # once: stateful interactions survive routing
        self._initialized = True
        self._started = time.perf_counter()
        if self.output_dir is not None:
            from .output import AssemblyOutput
            self._output = AssemblyOutput(self)
        for observer in self.observers:
            observer.on_start(self, self._context())
        self._event('start', backend='torch_reference')
        self._route()
        if self._output is not None:
            self._output.snapshot(self, 'initial')
            self.save_restart(self.output_dir/'restart.pt')

    def _distance(self, a, b):
        x = self.system.bodies[a].reconstruction.x
        y = self.system.bodies[b].reconstruction.x
        d = minimum_image(x[:, None]-y[None, :], self.options.box_nm)
        return float(torch.linalg.vector_norm(d, dim=-1).min())

    def _site_distances(self, a, b):
        sa, sb = self._sites[a], self._sites[b]
        if len(sa.nodes) != len(sb.nodes):
            raise ValueError('compatible binding sites must have equal node counts')
        x = self.system.bodies[sa.body].reconstruction.x[list(sa.nodes)]
        y = self.system.bodies[sb.body].reconstruction.x[list(sb.nodes)]
        return torch.linalg.vector_norm(minimum_image(y-x, self.options.box_nm), dim=-1)

    def _rule_for(self, a, b):
        sa, sb = self._sites[a], self._sites[b]
        for index, rule in enumerate(self.docking_rules):
            if (sa.kind, sb.kind) in ((rule.kind_a, rule.kind_b), (rule.kind_b, rule.kind_a)):
                return index, rule
        return None, None

    def _good(self, key, rule):
        distances = self._site_distances(*key)
        bound = distances.new_tensor(rule.docked_nm)
        if bound.ndim and bound.numel() != distances.numel():
            raise ValueError('per-node docking bound count must match binding sites')
        if not bool(torch.all(distances <= bound)):
            return False
        if rule.energy_name is not None:
            interaction = next(i for i in self.system.interactions if i.name == rule.energy_name)
            return float(interaction.energy(self.system, self._context())) <= rule.energy_upper_pn_nm
        return True

    def _ready(self, members):
        selected = set(members)
        for key, index in self.bonds.items():
            if self._sites[key[0]].body in selected:
                timer = self.relaxation.get(key)
                if timer and self.time_ps < timer['until_ps']-1.e-8:
                    return False
                if not self._good(key, self.docking_rules[index]):
                    return False
        return True

    def _cohere(self, members):
        # Unwrap through the bond graph, not independently about one anchor.
        adjacency = {n: [] for n in members}
        for a, b in self.bonds:
            a, b = self._sites[a].body, self._sites[b].body
            if a in adjacency and b in adjacency:
                adjacency[a].append(b); adjacency[b].append(a)
        seen = {members[0]}; todo = [members[0]]
        while todo:
            a = todo.pop()
            for b in adjacency[a]:
                if b in seen:
                    continue
                ca = self.system.bodies[a].state.c
                body = self.system.bodies[b]
                body.state.c = ca + minimum_image(body.state.c-ca, self.options.box_nm)
                seen.add(b); todo.append(b)
        self.system.reconstruct_all()

    def _route(self):
        parts = self.clusters
        owner = {n: members for members in parts for n in members}
        edges = [(p[0], n) for p in parts for n in p[1:]]
        selected = set()
        potential_edges = []
        for interaction in self.system.interactions:
            ids = tuple(getattr(interaction, 'affected_body_ids', None) or self.system.bodies)
            radius = getattr(interaction, 'interaction_range_nm', None)
            conservative = getattr(interaction, 'conservative', False) and callable(getattr(interaction, 'energy', None))
            if not conservative or radius is None or len(ids) != 2:
                selected.update(ids)
                edges.extend((ids[0], n) for n in ids[1:])
            elif owner[ids[0]] != owner[ids[1]]:
                gap = self._distance(*ids)
                threshold = max(radius, self.options.handoff_nm,
                                self.options.guard_nm if set(ids) & self.active else 0)
                if gap <= threshold:
                    selected.update(ids); potential_edges.append(ids)
        occupied = {site for bond in self.bonds for site in bond}
        names = list(self._sites)
        contacts = set()
        for i, a in enumerate(names):
            for b in names[i+1:]:
                sa, sb = self._sites[a], self._sites[b]
                if sa.body == sb.body or a in occupied or b in occupied:
                    continue
                _, rule = self._rule_for(a, b)
                if rule is not None and float(self._site_distances(a, b).min()) <= rule.capture_nm:
                    selected.update((sa.body, sb.body)); potential_edges.append((sa.body, sb.body))
                    contacts.add(tuple(sorted((sa.body, sb.body))))
        for pair in contacts-self._seen_pairs:
            seen = pair in getattr(self, '_ever_seen', set())
            joining = owner[pair[0]] != owner[pair[1]] and any(len(owner[n]) > 1 for n in pair)
            self.stats['reentries' if seen else 'encounters'] += 1
            if joining:
                self.stats['joins'] += 1
            self._event('fmbd_reentry' if seen else 'fmbd_encounter', bodies=list(pair), joining_cluster=joining)
        self._ever_seen = getattr(self, '_ever_seen', set()) | contacts
        self._seen_pairs = contacts
        for part in parts:
            if not self._ready(part):
                selected.update(part)
        edges += list(potential_edges)
        groups = connected_components(self.system.bodies, edges)
        groups = tuple(g for g in groups if set(g) & selected)
        previous = self.active
        self.active_groups = groups
        active = self.active
        # Build/rebuild only when a cluster enters MC, so its noise frame remains
        # continuous across steps and checkpoints.
        self._clusters = {p: c for p, c in self._clusters.items() if p in parts and not set(p)&active}
        for part in parts:
            if set(part)&active:
                continue
            if part not in self._clusters:
                self._cohere(part)
                self._clusters[part] = make_cluster(self.system, part, self.options.kBT)
                if set(part)&previous:
                    self.stats['rigidifications'] += 1
            for key in list(self.relaxation):
                if self._sites[key[0]].body in part:
                    timer = self.relaxation.pop(key)
                    self._event('post_dock_relaxation_completed', bond=list(key), members=list(part),
                                elapsed_ns=(self.time_ps-timer['started_ps'])/1000)
        if active != previous:
            self._event('routing', groups=[list(g) for g in groups], clusters=[list(p) for p in parts])

    def _energy(self):
        energy = next(iter(self.system.bodies.values())).state.c.new_zeros(())
        for interaction in self.system.interactions:
            if getattr(interaction, 'conservative', False):
                value = interaction.energy(self.system, self._context())
                if value.numel() != 1 or not bool(torch.isfinite(value)):
                    raise ValueError(f'nonfinite or nonscalar MC energy from {interaction.name}')
                energy = energy + value.detach()
        return energy

    def _put_cluster(self, cl, center, rotation):
        cl.center, cl.rotation = center, rotation
        for name in cl.members:
            body = self.system.bodies[name]
            body.state.c = center + rotation @ cl.offsets[name]
            body.state.R = rotation @ cl.orientations[name]
        self.system.reconstruct_all()

    def _advance_mc(self, dt):
        if not self._clusters:
            return
        self.stats['mc_sweeps'] += 1
        current = self._energy()
        for cl in self._clusters.values():
            self.stats['mc_attempts'] += 1
            bodies = [self.system.bodies[n] for n in cl.members]
            if not all(b.dynamics.pose_brownian for b in bodies):
                continue
            noise = torch.randn(6, device=cl.center.device, dtype=cl.center.dtype, generator=self.generator)
            increment = cl.noise @ noise * math.sqrt(dt)
            center, rotation = cl.center, cl.rotation
            proposal_c = center + rotation @ (exp_so3(increment[3:]*.5) @ increment[:3])
            proposal_r = rotation @ exp_so3(increment[3:])
            self._put_cluster(cl, proposal_c, proposal_r)
            proposed = self._energy()
            log_u = torch.log(torch.rand((), device=center.device, dtype=center.dtype, generator=self.generator))
            if bool(log_u < -(proposed-current)/self.options.kBT):
                current = proposed
                self.stats['mc_accepted'] += 1
            else:
                self._put_cluster(cl, center, rotation)

    def _detect_docking(self):
        active = self.active
        for key, index in list(self.bonds.items()):
            rule = self.docking_rules[index]
            if not all(self._sites[k].body in active for k in key):
                continue
            if bool(torch.all(self._site_distances(*key) > rule.release_nm)):
                since = self.release_since.setdefault(key, self.time_ps)
                if self.time_ps-since >= rule.release_dwell_ns*1000-1.e-8:
                    del self.bonds[key]
                    self.release_since.pop(key, None)
                    if self.relaxation.pop(key, None) is not None:
                        self._event('post_dock_relaxation_cancelled', bond=list(key), reason='bond_released')
                    self.stats['releases'] += 1
                    self._event('bond_released', bond=list(key))
            else:
                self.release_since.pop(key, None)
        occupied = {s for key in self.bonds for s in key}
        names = list(self._sites)
        valid_timers = set()
        for i, a in enumerate(names):
            for b in names[i+1:]:
                sa, sb = self._sites[a], self._sites[b]
                if sa.body == sb.body or a in occupied or b in occupied or not {sa.body, sb.body} <= active:
                    continue
                index, rule = self._rule_for(a, b)
                key = (a, b)
                if rule is None or not self._good(key, rule):
                    continue
                valid_timers.add(key)
                since = self.dwell_since.setdefault(key, self.time_ps)
                if self.time_ps-since < rule.dwell_ns*1000-1.e-8:
                    continue
                self.bonds[key] = index
                occupied.update(key)
                self.stats['dockings'] += 1
                self._event('docked', bond=list(key), dwell_ns=(self.time_ps-since)/1000)
                duration = self.options.post_dock_relaxation_ns*1000
                if duration:
                    self.relaxation[key] = dict(started_ps=self.time_ps, until_ps=self.time_ps+duration)
                    self._event('post_dock_relaxation_started', bond=list(key), duration_ns=duration,
                                until_time_us=(self.time_ps+duration)/1.e6)
        self.dwell_since = {k:v for k,v in self.dwell_since.items() if k in valid_timers and not set(k)&occupied}

    def step(self, dt_ps=None):
        try:
            return self._step_impl(dt_ps)
        except BaseException:
            if self._advancing:
                # An integrator/MC/route failure can leave only part of a macro
                # interval advanced. Never label that state as a resumable clock.
                self._state_valid = False
            self._advancing = False
            raise

    def _step_impl(self, dt_ps=None):
        if self._finished or not self._state_valid:
            raise RuntimeError('simulation finalized or has an incomplete failed step')
        self.initialize()
        dt = self.options.dt_mc_ps if dt_ps is None else float(dt_ps)
        if not math.isfinite(dt) or dt <= 0 or dt > self.options.dt_mc_ps:
            raise ValueError('step dt must be positive and <= dt_mc_ps')
        self._fine_time = self.time_ps
        self._route()
        active = self.active
        self._advancing = True
        self._advance_mc(dt)
        fine_results = None
        if active:
            # Keep the full system and interactions alive; only inactive bodies
            # are static for the FMBD integrator during this macro interval.
            try:
                for name, body in self.system.bodies.items():
                    body.dynamic = name in active
                elapsed = 0.0
                while elapsed < dt-1.e-10:
                    fine_dt = min(self.options.dt_fmbd_ps, dt-elapsed)
                    self.integrator.dt = fine_dt
                    self._fine_time = self.time_ps + elapsed
                    fine_results = self._sim.step(self._fine_step)
                    self._fine_step += 1
                    self.stats['fmbd_steps'] += 1
                    self.stats['fmbd_body_steps'] += len(active)
                    elapsed += fine_dt
            finally:
                for body in self.system.bodies.values():
                    body.dynamic = True
                self.integrator.dt = self.options.dt_fmbd_ps
        self.time_ps += dt
        self._fine_time = self.time_ps
        self.last_completed_step += 1
        self._detect_docking()
        self._route()
        self._advancing = False
        phase = 'mixed' if active and self._clusters else 'fmbd' if active else 'mc'
        result = AssemblyStepResult(self._context(self.last_completed_step, dt), phase,
                                    self.active_groups, dict(self.stats))
        if fine_results:
            result.forces, result.energies = fine_results.forces, fine_results.energies
            result.integrator_diagnostics = fine_results.integrator_diagnostics
            result.interaction_diagnostics = fine_results.interaction_diagnostics
        for observer in self.observers:
            observer.on_step(self, result)
        if self._output is not None:
            self._output.maybe_write(self, phase)
        return result

    def progress(self):
        return dict(status='finished' if self._finished else 'running', state_consistent=self._state_valid, time_ps=self.time_ps,
            time_us=self.time_us, backend='torch_reference', active_groups=[list(g) for g in self.active_groups],
            clusters=[list(p) for p in self.clusters], bonds=[list(b) for b in self.bonds],
            relaxation=[dict(bond=list(k), remaining_ns=max(0., (v['until_ps']-self.time_ps)/1000), **v)
                        for k,v in self.relaxation.items()], stats=dict(self.stats))

    def save_restart(self, path):
        if not self._state_valid:
            raise RuntimeError('incomplete failed step: retain the last valid checkpoint')
        self.initialize()
        from .restart import save_restart
        save_restart(self, path)

    def load_restart(self, path):
        if self._initialized:
            raise RuntimeError('load_restart must be called before initialize/run/step')
        from .restart import load_restart
        return load_restart(self, path)

    def finish(self, reason='finished'):
        if self._finished:
            return
        failures = []
        for observer in self.observers:
            try:
                observer.on_finish(self)
            except BaseException as error:
                failures.append(error)
        if failures:
            reason = 'error'
            self._event('error', type=type(failures[0]).__name__, message=str(failures[0]), stage='observer_finish')
        self._event('finish', reason=reason)
        self._finished = True
        if self._output is not None:
            try:
                self._output.finish(self, reason)
            except BaseException as error:
                failures.append(error)
        if failures:
            raise failures[0]

    def run(self, *, end_us=None, wall_limit_s=None, callback=None):
        if end_us is None and wall_limit_s is None:
            raise ValueError('provide an absolute end_us and/or wall_limit_s')
        for value, name in ((end_us, 'end_us'), (wall_limit_s, 'wall_limit_s')):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be finite and positive')
        if end_us is not None and end_us*1.e6 < self.time_ps:
            raise ValueError('end_us is before the current checkpoint time')
        started = time.perf_counter()
        reason = 'time_reached'
        original_error = None
        try:
            self.initialize()
            while end_us is None or self.time_ps < end_us*1.e6-1.e-8:
                if wall_limit_s is not None and time.perf_counter()-started >= wall_limit_s:
                    reason = 'wall_limit'; break
                dt = self.options.dt_mc_ps if end_us is None else min(self.options.dt_mc_ps, end_us*1.e6-self.time_ps)
                result = self.step(dt)
                if callback is not None:
                    callback(result)
        except BaseException as error:
            original_error = error
            self._event('error', type=type(error).__name__, message=str(error))
            reason = 'error'
            raise
        finally:
            if self._initialized:
                try:
                    self.finish(reason)
                except BaseException as final_error:
                    if original_error is None:
                        raise
                    if hasattr(original_error, 'add_note'):
                        original_error.add_note(f'Assembly finalization also failed: {final_error}')
        return self.progress()
