"""Versioned hybrid checkpoints. Callables/models are supplied by the caller."""
from dataclasses import asdict, fields
import hashlib
import json
import os
from pathlib import Path
import torch
from .state import RigidCluster
from FMBD.restart import _convert

SCHEMA = 'fmbd.assembly.restart'
VERSION = 1

# The ordinary FMBD checkpoint preserves these built-in reference frames.
# Public state hooks remain the preferred extension mechanism.
_REFERENCE_FIELDS = ('_frames', '_frame_a', '_frame_b', '_references',
                     '_rotation_a0', '_rotation_b0', '_axis')


def cpu(value):
    """Detach recursively, including built-in beam reference dataclasses."""
    return _convert(value)


def _model_key(model):
    digest = hashlib.sha256()
    for f in fields(model):
        value = getattr(model, f.name)
        if f.name.startswith('_') or f.name == 'metadata':
            continue
        digest.update(f.name.encode())
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(str(array.dtype).encode()); digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        elif hasattr(value, 'tobytes'):
            digest.update(value.tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def signature(sim):
    interactions = []
    for item in sim.system.interactions:
        key = getattr(item, 'config_key', None)
        if not isinstance(key, str) or not key:
            raise ValueError(f'{item.name}: set a stable config_key before assembly checkpoints; '
                             'include all physical parameters in it')
        interactions.append(dict(type=f'{type(item).__module__}.{type(item).__qualname__}',
            name=item.name, config_key=key, affected_body_ids=getattr(item,'affected_body_ids',None),
            interaction_range_nm=getattr(item,'interaction_range_nm',None),
            conservative=getattr(item,'conservative',False)))
    options = asdict(sim.options)
    for key in ('snapshot_interval_us', 'checkpoint_interval_s',
                'dcd_publish_min_interval_s', 'dcd_copy_budget_fraction'):
        options.pop(key, None)
    # A shared immutable model is common for 47/94-body assembly. Hash its
    # tensor data once per signature call, not once per body. Do not retain a
    # cross-call cache: callers can still mutate tensors in a frozen model.
    model_keys = {}
    for body in sim.system.bodies.values():
        if id(body.model) not in model_keys:
            model_keys[id(body.model)] = _model_key(body.model)
    rng = dict(shared=sim.generator is sim.integrator.generator,
               mc_device_type=torch.device(sim.generator.device).type,
               fmbd_device_type=torch.device(sim.integrator.generator.device).type)
    return dict(options=options, integrator=asdict(sim.integrator.options), rng=rng,
        body_order=tuple(sim.system.bodies),
        bodies={n:dict(model=model_keys[id(b.model)], dynamics=asdict(b.dynamics)) for n,b in sim.system.bodies.items()},
        binding_sites=[asdict(s) for s in sim.binding_sites], docking_rules=[asdict(r) for r in sim.docking_rules],
        interactions=interactions, units='nm,pN,ps,rad,pN nm')


def save_restart(sim, path):
    if not sim._state_valid or sim._advancing:
        raise RuntimeError('cannot checkpoint an incomplete or in-progress assembly step')
    data = dict(schema=SCHEMA, version=VERSION, signature=signature(sim), time_ps=sim.time_ps,
        completed_steps=sim.last_completed_step, fine_step=sim._fine_step,
        bodies={n:{k:cpu(getattr(b.state,k)) for k in ('q','R','c','a')} for n,b in sim.system.bodies.items()},
        bonds=sim.bonds, dwell_since=sim.dwell_since, release_since=sim.release_since,
        relaxation=sim.relaxation, active_groups=sim.active_groups,
        clusters=[cpu(asdict(c)) for c in sim._clusters.values()], stats=sim.stats,
        seen_pairs=tuple(sim._seen_pairs), ever_seen=tuple(getattr(sim,'_ever_seen',set())),
        mc_rng=sim.generator.get_state().cpu(), fmbd_rng=sim.integrator.generator.get_state().cpu(),
        interaction_states=[cpu(i.state_dict()) if callable(getattr(i,'state_dict',None)) else {}
                            for i in sim.system.interactions],
        interaction_references=[cpu({key:getattr(i,key) for key in _REFERENCE_FIELDS if hasattr(i,key)})
                                for i in sim.system.interactions])
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(data, temporary)
    os.replace(temporary, path)


def load_restart(sim, path):
    # Trusted local checkpoints only; models and executable callbacks are not loaded.
    data = torch.load(path, map_location='cpu', weights_only=False)
    if data.get('schema') != SCHEMA or data.get('version') != VERSION:
        raise ValueError('unsupported assembly checkpoint; use CampaignAssemblySimulation for campaign checkpoints')
    if data['signature'] != signature(sim):
        raise ValueError('checkpoint model, body order, interaction, units, dynamics, policy or RNG topology/device configuration differs')
    first = next(iter(sim.system.bodies.values())).model.X
    def device(value):
        return _convert(value, device=first.device, dtype=first.dtype)
    interactions = sim.system.interactions
    states, references = data['interaction_states'], data['interaction_references']
    if len(states) != len(interactions) or len(references) != len(interactions):
        raise ValueError('checkpoint interaction state count differs')
    for item, state in zip(interactions, states):
        if state and not callable(getattr(item, 'load_state_dict', None)):
            raise ValueError(f'{item.name} lacks load_state_dict')
    sim.time_ps = float(data['time_ps']); sim._fine_time = sim.time_ps
    sim.last_completed_step = data['completed_steps']; sim._fine_step = data['fine_step']
    for name, state in data['bodies'].items():
        for key,value in device(state).items(): setattr(sim.system.bodies[name].state, key, value)
    # Initialize interactions only after body restoration and before state hooks.
    # Delay observers and file creation until run/initialize.
    sim.system.reconstruct_all()
    for item,state,reference in zip(interactions, states, references):
        item.initialize(sim.system, sim._context())
        for key, value in device(reference).items():
            setattr(item, key, value)
        if state:
            item.load_state_dict(device(state))
    sim._sim._initialized = True
    # Outer initialize must not call interaction.initialize again on resume.
    sim._restored = True
    for key in ('bonds','dwell_since','release_since','relaxation','active_groups','stats'):
        setattr(sim,key,data[key])
    sim._clusters = {tuple(row['members']):RigidCluster(**device(row)) for row in data['clusters']}
    sim._seen_pairs = set(data['seen_pairs']); sim._ever_seen = set(data['ever_seen'])
    sim.generator.set_state(data['mc_rng'])
    sim.integrator.generator.set_state(data['fmbd_rng'])
    return data
