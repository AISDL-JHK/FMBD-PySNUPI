"""Optional accelerated compatibility path for the existing assembly preset.

This facade deliberately supports the calibrated six-helix capture/Morse/DH
model, not arbitrary Python potential callbacks. Use ``AssemblySimulation``
for the general interaction API. Importing this module needs no CuPy, SciPy,
CUDA context, compiler, or writable cache directory. Constructing a simulation
explicitly initializes its optional CUDA backend and creates fresh outputs.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


# These are the existing campaign defaults, expressed independently of any
# experiment directory. A model is always supplied explicitly by the caller.
_DEFAULT_CONFIG = dict(
    seed=202611092332, device=0, n_units=47, box_nm=2500.,
    target_concentration_nM=5., handoff_nm=3., post_dock_relax_ns=200.,
    mc_output_us=10., wall_limit_s=None, end_us=100000.,
    dcd_publish_wall_s=5., publish_wall_s=5., checkpoint_wall_s=30.,
    dcd_publish_min_interval_s=60., dcd_copy_budget_fraction=.05,
    routing_backend='gpu_batched_cached_shape',
    mc_backend='gpu_resident_cluster_packets', mc_packet_steps=64,
    mc_rng_layout='packet_normal_keys_uniform_v1',
    fpt_backend='gpu_cached_protection_radii',
    rng_checkpoint_schema='cupy_call_tape_v1', scenario='natural',
    rigid_mc_clusters_only=True, FMBD_all_member_DOF=True,
    dt_FMBD_ps=5., dt_near_MC_ps=10., OU=False,
    fmbd_execution='eager',
    temperature_K=300., Mg_mM=20.,
)
_RESTART_OVERRIDES = frozenset((
    'end_us', 'wall_limit_s', 'device', 'dcd_publish_wall_s',
    'publish_wall_s', 'checkpoint_wall_s', 'mc_output_us',
    'dcd_publish_min_interval_s', 'dcd_copy_budget_fraction',
))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _merge(base, updates):
    result = deepcopy(base)
    for key, value in (updates or {}).items():
        if isinstance(value, Mapping) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def campaign_preset() -> tuple[dict, dict]:
    """Return independent copies of the bundled calibration and docking basin.

    Numbers and source hashes describe an operational geometric/energetic
    docking basin, not a chemical binding-state or equilibrium guarantee.
    """
    from .backends.cupy_legacy.defaults import INTERACTION_PARAMETERS, DOCKING_CRITERIA
    return deepcopy(INTERACTION_PARAMETERS), deepcopy(DOCKING_CRITERIA)


def initialize_campaign_cuda(*, runtime_dir=None, cuda_path=None,
                             configure_windows_dlls=True):
    """Explicitly configure process-local writable CUDA temp/cache locations.

    This only prepares directories/environment and DLL search paths. It does
    not import CuPy, compile a kernel, or create a CUDA context. The simulation
    constructor calls it before importing the private optional CUDA modules.
    """
    from .backends.cupy_legacy.runtime import initialize_cuda_runtime
    return initialize_cuda_runtime(runtime_dir=runtime_dir, cuda_path=cuda_path,
                                   configure_windows_dlls=configure_windows_dlls)


def _validate_preset(parameters, criteria):
    default_parameters, default_criteria = campaign_preset()
    binding, default_binding = parameters['binding'], default_parameters['binding']
    for key in ('pairs', 'depth_kbt', 'width_nm', 'temperature', 'switch_on_nm', 'cutoff_nm'):
        if binding.get(key) != default_binding[key]:
            raise ValueError(f'The optimized preset fixes binding.{key}; use the general assembly API for custom physics')
    for key in ('switch_on_nm', 'cutoff_nm'):
        if binding['docking'].get(key) != default_binding['docking'][key]:
            raise ValueError(f'The optimized preset fixes binding.docking.{key}')
    if parameters['DH'] != default_parameters['DH']:
        raise ValueError('The optimized preset fixes the DH configuration; custom screening/cutoffs require the general assembly API')
    if set(binding) != set(default_binding) or set(binding['docking']) != set(default_binding['docking']):
        raise ValueError('Unsupported binding parameter key in optimized preset')
    if set(parameters) != set(default_parameters):
        raise ValueError('Unsupported interaction parameter group in optimized preset')
    for data, keys in ((binding, ('rest_distance_nm',)),
                       (binding['docking'], ('rest_distance_nm', 'depth_kbt', 'inverse_range_nm'))):
        for key in keys:
            values = data.get(key)
            if not isinstance(values, (list, tuple)) or len(values) != 12:
                raise ValueError(f'{key} must contain twelve values in the preset helix order')
            if any(not math.isfinite(float(value)) or float(value) <= 0. for value in values):
                raise ValueError(f'{key} values must be finite and positive')
            if list(values[:6]) != list(values[6:]):
                raise ValueError('The optimized preset requires matching six-helix parameters at both ports')
    bounds = criteria.get('per_pair_upper_nm')
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 6:
        raise ValueError('Docking criteria require six per-pair distance bounds')
    if any(not math.isfinite(float(value)) or float(value) <= 0. for value in bounds):
        raise ValueError('Docking distance bounds must be finite and positive')
    if not math.isfinite(float(criteria['binding_energy_upper_kBT'])):
        raise ValueError('Docking energy threshold must be finite')
    if not math.isfinite(float(criteria['main_dwell_ns'])) or float(criteria['main_dwell_ns']) < 0.:
        raise ValueError('Docking dwell must be finite and nonnegative')
    # The existing CUDA/contact guards implement these structural choices.
    tunable = {'per_pair_upper_nm', 'binding_energy_upper_kBT', 'main_dwell_ns'}
    if set(criteria) != set(default_criteria):
        raise ValueError('Unsupported docking criterion key in optimized preset')
    for key, value in default_criteria.items():
        if key not in tunable and criteria[key] != value:
            raise ValueError(f'The optimized preset fixes docking criterion {key}')


def _validate_config(config):
    for key in ('n_units', 'seed', 'device', 'mc_packet_steps'):
        value = config[key]
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f'{key} must be an integer')
        config[key] = int(value)
    if not 2 <= config['n_units'] <= 128:
        raise ValueError('The optimized preset supports 2..128 identical bodies')
    if min(config['seed'], config['device']) < 0:
        raise ValueError('seed and device must be nonnegative')
    if not 1 <= config['mc_packet_steps'] <= 256:
        raise ValueError('mc_packet_steps must be in [1, 256]')
    devices=config.get('mc_prefetch_devices')
    if devices is not None:
        if (not isinstance(devices,(list,tuple)) or not 1<=len(devices)<=4 or
                any(isinstance(d,bool) or not isinstance(d,(int,float)) or
                    not math.isfinite(d) or int(d)!=d or d<0 for d in devices)):
            raise ValueError('mc_prefetch_devices must contain 1..4 distinct nonnegative device integers')
        devices=list(map(int,devices))
        if len(set(devices))!=len(devices) or devices[0]!=config['device']:
            raise ValueError('mc_prefetch_devices must be distinct and start with the authoritative device')
        if config.get('mc_backend')!='gpu_resident_cluster_packets':
            raise ValueError('MC prefetch requires gpu_resident_cluster_packets')
        chunk=config.get('mc_prefetch_chunk_steps',32)
        if isinstance(chunk,bool) or not isinstance(chunk,(int,float)) or not math.isfinite(chunk) or int(chunk)!=chunk or not 1<=chunk<=128:
            raise ValueError('mc_prefetch_chunk_steps must be an integer in [1,128]')
        config['mc_prefetch_devices']=devices
        config['mc_prefetch_chunk_steps']=int(chunk)
    for key in ('box_nm', 'mc_output_us', 'dcd_publish_wall_s', 'publish_wall_s', 'checkpoint_wall_s', 'dcd_publish_min_interval_s'):
        value = float(config[key])
        if not math.isfinite(value) or value <= 0.:
            raise ValueError(f'{key} must be finite and positive')
        config[key] = value
    budget=float(config['dcd_copy_budget_fraction'])
    if not math.isfinite(budget) or not 0.<budget<1.:
        raise ValueError('dcd_copy_budget_fraction must be between zero and one')
    config['dcd_copy_budget_fraction']=budget
    if not math.isfinite(float(config['handoff_nm'])) or not 0. < float(config['handoff_nm']) <= 5.:
        raise ValueError('handoff_nm must be in (0, 5] for the optimized preset')
    if not math.isfinite(float(config['post_dock_relax_ns'])) or float(config['post_dock_relax_ns']) < 0.:
        raise ValueError('post_dock_relax_ns must be finite and nonnegative')
    for key in ('end_us', 'wall_limit_s'):
        if config[key] is not None:
            value = float(config[key])
            if not math.isfinite(value) or value <= 0.:
                raise ValueError(f'{key} must be None or finite and positive')
            config[key] = value
    if config['end_us'] is None and config['wall_limit_s'] is None:
        raise ValueError('Provide a physical-time or wall-time termination condition')
    fixed = dict(dt_FMBD_ps=5., dt_near_MC_ps=10., temperature_K=300., Mg_mM=20.,
                 OU=False, rigid_mc_clusters_only=True, FMBD_all_member_DOF=True,
                 routing_backend='gpu_batched_cached_shape', fpt_backend='gpu_cached_protection_radii')
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f'The optimized preset fixes {key}={value!r}')
    if config['mc_backend'] not in ('gpu_resident_cluster_packets', 'gpu_batched_conservative_proposals'):
        raise ValueError('Unsupported optimized MC backend')
    if config['fmbd_execution'] not in ('eager','cuda_graph'):
        raise ValueError('fmbd_execution must be eager or cuda_graph')
    layout = ('packet_normal_keys_uniform_v1' if config['mc_backend'] == 'gpu_resident_cluster_packets'
              else 'sequential_conditional_v1')
    config['mc_rng_layout'] = layout
    config['rng_checkpoint_schema'] = 'cupy_call_tape_v1'
    config['actual_concentration_nM'] = config['n_units'] / (6.02214076e23 * config['box_nm'] ** 3 * 1.e-24) * 1.e9


def _validate_ports(ports, parameters, criteria):
    """Validate an explicit homogeneous two-port topology, without six-HB data."""
    if set(ports) != {'left', 'right'}:
        raise ValueError('ports must contain left and right node-index lists')
    left, right = ports['left'], ports['right']
    if not 1 <= len(left) <= 128 or len(left) != len(right):
        raise ValueError('Each port requires the same 1..128 corresponding nodes')
    for ids in (left, right):
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('Port node indices must be unique nonnegative integers')
    if set(left) & set(right):
        raise ValueError('Left and right ports must use distinct nodes')
    h = len(left)
    # Reuse the proven finite-support CUDA law. Only topology/rest lengths and
    # operational docking distances change, not its screening or force law.
    reference, basin = campaign_preset()
    expected = [["unit_A", r, "unit_B", l] for r, l in zip(right, left)]
    expected += [["unit_B", r, "unit_A", l] for r, l in zip(right, left)]
    if parameters['binding']['pairs'] != expected:
        raise ValueError('Binding pairs must match the supplied right/left port order')
    compact = deepcopy(parameters)
    compact['binding']['pairs'] = reference['binding']['pairs']
    compact['DH']['excluded_pairs'] = reference['DH']['excluded_pairs']
    for obj, old, keys in ((compact['binding'], parameters['binding'], ('rest_distance_nm',)),
                          (compact['binding']['docking'], parameters['binding']['docking'],
                           ('rest_distance_nm', 'depth_kbt', 'inverse_range_nm'))):
        for key in keys:
            values = old[key]
            if len(values) != 2*h or values[:h] != values[h:]:
                raise ValueError(f'{key} requires matching parameters for both {h}-node ports')
            if any(not math.isfinite(float(v)) or float(v) <= 0 for v in values):
                raise ValueError(f'{key} must be finite and positive')
            obj[key] = [values[0]]*12
    native = list(map(list, zip(right, left)))
    excluded = sorted(native + [p[::-1] for p in native])
    if sorted(parameters['DH']['excluded_pairs']) != excluded:
        raise ValueError('DH exclusions must be exactly the compatible port pairs')
    bounds = criteria['per_pair_upper_nm']
    if len(bounds) != h or any(not math.isfinite(float(v)) or float(v) <= 0 for v in bounds):
        raise ValueError('Docking requires one positive bound per port pair')
    if criteria['native_pair_order'] != native or criteria['full_pairs_required'] != h:
        raise ValueError('Docking topology differs from ports')
    required = {'per_pair_upper_nm', 'binding_energy_upper_kBT', 'main_dwell_ns',
                'native_pair_order', 'full_pairs_required'}
    if not required <= set(criteria) or set(criteria) - required - {'schema_version', 'definition', 'stable_binding'}:
        raise ValueError('Explicit topology requires its own operational docking criteria')
    if 'stable_binding' in criteria:
        from .stable_binding import validate_stable_binding
        validate_stable_binding(criteria['stable_binding'], h)
    compact_basin = deepcopy(basin)
    for key in ('binding_energy_upper_kBT', 'main_dwell_ns'):
        compact_basin[key] = criteria[key]
    # A geometric/dwell-only basin (e.g. the 24HB reference) adds no energy
    # threshold. The frozen six-HB preset still requires its finite threshold.
    if compact_basin['binding_energy_upper_kBT'] is None:
        compact_basin['binding_energy_upper_kBT'] = 0.
    compact_basin['per_pair_upper_nm'] = [bounds[0]]*6
    _validate_preset(compact, compact_basin)


def _load_checkpoint(path):
    # Import occurs only after an explicit trusted-local checkpoint request.
    # Legacy .pt files contain Python/NumPy objects and require this mode.
    import torch
    result = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(result, dict) or not isinstance(result.get('config'), dict):
        raise ValueError('Expected a trusted legacy assembly restart.pt checkpoint')
    if not all(key in result for key in ('time_ps', 'q', 'R', 'c', 'clusters', 'stats')):
        raise ValueError('Incomplete assembly checkpoint')
    return result


class CampaignAssemblySimulation:
    """Packaged accelerated compatibility driver for the calibrated preset.

    ``model_path`` is an explicit FMBD_data.pkl for the homogeneous 882-node
    six-helix body. ``config`` uses the legacy campaign keys (length nm, FMBD
    time ps, ``end_us`` in microseconds). New runs default to 47 bodies in a
    2500 nm cube, 200 ns post-dock relaxation and a 100 ms physical-time cap.
    Passing ``checkpoint`` preserves the saved physical state and policy;
    only termination, output intervals and device may be overridden.

    The output directory must be new or empty; existing outputs/checkpoints
    are never overwritten in place. Construction writes initial artifacts;
    ``run()`` is the sole operation that advances the simulation. Optional
    CUDA dependencies are required only when constructing this class.
    """

    def __init__(self, model_path, output_dir, *, config: Mapping[str, Any] | None = None,
                 initial=None, checkpoint=None, interaction_parameters=None,
                 docking_criteria=None, runtime_options=None, timings=True,
                 _ports=None, _flexible_setup=None, _dynamics_signature=None):
        requested = dict(config or {})
        if requested.get('fmbd_execution')=='cuda_graph' and _flexible_setup is None:
            raise ValueError('CUDA graph assembly requires explicit GPUCellPairInteraction flexible_setup')
        if _ports is not None:
            requested['ports'] = deepcopy(_ports)
            requested['dynamics_signature'] = _dynamics_signature
            from .backends.cupy_legacy.source_manifest import CUDA_CONSTANT_SHA256
            requested['accelerated_algorithm_signature'] = _json_sha256(dict(
                version='explicit_ports_resident_v1', kernels=CUDA_CONSTANT_SHA256,
                mobility='full_6x6_sum_resistance_CoM',
                FPT='trace_Dtt_isotropic_killed_survivors_separate_rotation',
                buffer_diffusion='max_eigenvalue_Dtt'))
            if docking_criteria and 'stable_binding' in docking_criteria:
                requested['stable_binding_algorithm_sha256'] = _sha256(Path(__file__).with_name('stable_binding.py'))
            if not isinstance(_dynamics_signature, str) or not _dynamics_signature:
                raise ValueError('Explicit accelerated topology requires a dynamics_signature')
        model_path = Path(model_path).expanduser().resolve()
        output_dir = Path(output_dir).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        saved = None
        if checkpoint is not None:
            checkpoint = Path(checkpoint).expanduser().resolve()
            if initial is not None:
                raise ValueError('Provide initial state or checkpoint, not both')
            saved = _load_checkpoint(checkpoint)
            previous = saved['config']
            changed = [key for key, value in requested.items()
                       if key not in _RESTART_OVERRIDES and value != previous.get(key)]
            if changed:
                raise ValueError(f'Restart physical/policy settings cannot change: {", ".join(sorted(changed))}')
            resolved = _merge(_DEFAULT_CONFIG, previous)
            resolved.update(requested)
            old_hash = previous.get('model_sha256')
            old_model = Path(previous['model']).expanduser()
            if old_hash is None and old_model.is_file():
                old_hash = _sha256(old_model)
            if old_hash is None:
                raise ValueError('Legacy model identity cannot be verified; retain the source model or provide a migrated checkpoint with model_sha256')
            if _sha256(model_path) != old_hash:
                raise ValueError('Checkpoint body model differs from the supplied model')
        else:
            resolved = _merge(_DEFAULT_CONFIG, requested)
        resolved['model'] = str(model_path)
        resolved['model_sha256'] = _sha256(model_path)
        _validate_config(resolved)
        parameters, criteria = campaign_preset()
        if _ports is not None:criteria = {}
        saved_parameters = resolved.get('interaction_parameters')
        saved_criteria = resolved.get('docking_criteria')
        parameters = _merge(parameters, saved_parameters)
        criteria = _merge(criteria, saved_criteria)
        if saved is not None:
            if interaction_parameters is not None and _merge(parameters, interaction_parameters) != parameters:
                raise ValueError('Restart interaction parameters cannot change')
            if docking_criteria is not None and _merge(criteria, docking_criteria) != criteria:
                raise ValueError('Restart docking criteria cannot change')
        parameters = _merge(parameters, interaction_parameters)
        criteria = _merge(criteria, docking_criteria)
        if _ports is None:
            if 'ports' in resolved:
                raise ValueError('Use AcceleratedAssemblySimulation with explicit ports and dynamics for this checkpoint')
            _validate_preset(parameters, criteria)
        else:
            _validate_ports(_ports, parameters, criteria)
        resolved['interaction_parameters'] = parameters
        resolved['docking_criteria'] = criteria
        resolved['interaction_parameters_sha256'] = _json_sha256(parameters)
        resolved['docking_criteria_sha256'] = _json_sha256(criteria)
        resolved['assembly_checkpoint_schema'] = ('fmbd_cupy_explicit_ports_v1' if _ports
                                                   else 'fmbd_cupy_campaign_v1')
        if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
            raise FileExistsError(f'Use a new or empty assembly output directory: {output_dir}')
        if checkpoint is not None and checkpoint.parent == output_dir:
            raise ValueError('A restart must write to a separate output directory')
        if saved is not None and resolved['end_us'] is not None and resolved['end_us'] * 1.e6 < float(saved['time_ps']) - 1.e-6:
            raise ValueError('The requested end time precedes the checkpoint physical time')
        initialize_campaign_cuda(**dict(runtime_options or {}))
        try:
            if timings:
                from .backends.cupy_legacy.timed_assembly import Assembly
            else:
                from .backends.cupy_legacy.assembly import Assembly
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split('.')[0] in ('cupy', 'scipy'):
                raise ImportError('The campaign backend requires optional CuPy (matching your CUDA toolkit) and SciPy dependencies') from exc
            raise
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'config.json').write_text(json.dumps(resolved, indent=2, allow_nan=False), encoding='utf-8')
        from .backends.cupy_legacy.source_manifest import SOURCE_SHA256, CUDA_CONSTANT_SHA256
        provenance = dict(backend='FMBD.assembly.campaign',
                          preset=('explicit_ports_capture_morse_dh' if _ports else 'six_helix_capture_morse_dh'),
                          source_snapshot_sha256=SOURCE_SHA256, current_cuda_constants_sha256=CUDA_CONSTANT_SHA256, model_sha256=resolved['model_sha256'],
                          parent_restart=str(checkpoint) if checkpoint is not None else None,
                          parent_restart_sha256=_sha256(checkpoint) if checkpoint is not None else None,
                          exact_rng_replay_requires='matching CuPy/CUDA runtime and GPU RNG backend',
                          legacy_calibration_assumed=(saved is not None and 'interaction_parameters' not in saved['config']))
        (output_dir / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        self._world = Assembly(resolved, output_dir, initial=({k: saved[k] for k in ("q","R","c")} if saved is not None else initial), checkpoint=checkpoint,
                               parameters=parameters, criteria=criteria, flexible_setup=_flexible_setup)
        self.output_dir = output_dir
        self._ran = False
        if saved is not None:
            import numpy as np
            transfer = {key: bool(np.array_equal(getattr(self._world, key).get(), saved[key]))
                        for key in ('q', 'R', 'c')}
            transfer['clock'] = self._world.t_ps == float(saved['time_ps'])
            (output_dir / 'restart_transfer.json').write_text(json.dumps(transfer, indent=2), encoding='utf-8')
            if not all(transfer.values()):
                self.close()
                raise RuntimeError('Assembly restart state transfer failed')

    @classmethod
    def from_checkpoint(cls, checkpoint, output_dir, *, model_path=None,
                        config_overrides=None, **kwargs):
        """Read a trusted legacy or packaged checkpoint into separate outputs."""
        if model_path is None:
            model_path = _load_checkpoint(Path(checkpoint).expanduser().resolve())['config']['model']
        return cls(model_path, output_dir, checkpoint=checkpoint,
                   config=config_overrides, **kwargs)

    @property
    def world(self):
        """Private compatibility engine for diagnostics; do not mutate a live run."""
        return self._world

    @property
    def config(self):
        return deepcopy(self._world.cfg)

    @property
    def time_ps(self):
        return float(self._world.t_ps)

    @property
    def time_us(self):
        return self.time_ps / 1.e6

    @property
    def stats(self):
        return deepcopy(self._world.stats)

    def run(self, *, max_intervals=None):
        """Advance once to a physical-time/wall-time/explicit stop condition."""
        if self._ran:
            raise RuntimeError('This simulation has already run; construct a new checkpoint continuation')
        if max_intervals is not None and (isinstance(max_intervals, bool) or
                not isinstance(max_intervals, int) or max_intervals < 0):
            raise ValueError('max_intervals must be a nonnegative integer or None')
        self._ran = True
        return self._world.run(max_intervals=max_intervals)

    def save_checkpoint(self):
        """Persist current state without advancing the physical clock."""
        self._world.save_checkpoint()
        return self.output_dir / 'restart.pt'

    def close(self):
        """Close output handles without stopping any external process or advancing."""
        publisher=getattr(self._world,'_dcd_publisher',None)
        if publisher is not None:publisher.wait()
        for name in ('frames', 'events', 'log'):
            handle = getattr(self._world, name, None)
            if handle is not None and not handle.closed:
                handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class AcceleratedAssemblySimulation(CampaignAssemblySimulation):
    """GPU-resident MC/FPT for identical flexible bodies with explicit ports.

    ``ports={'left': [...], 'right': [...]}`` supplies corresponding physical
    nodes (1..128 per end). Capture/Morse/DH retains the validated finite-support
    law; no legacy body geometry or mobility is substituted. ``flexible_setup``
    is called with ``(world, system)`` after all active bodies are added. It may
    add batched interactions and returns an internal-force provider mapping;
    omit it for linear ROM and the built-in interactions. Its interactions must
    equal the supplied MC energy law. ``dynamics_signature`` identifies that
    implementation and constitutive inputs and must match on restart.

    Far FPT retains the archived isotropic center-of-mobility approximation
    (trace(Dtt)/3), killed-kernel survivors and separate rotational walk/mixing.
    It is not an exact anisotropic six-dimensional first-passage solver.
    """

    def __init__(self, model_path, output_dir, *, ports, dynamics_signature,
                 flexible_setup=None, **kwargs):
        super().__init__(model_path, output_dir, _ports=ports,
                         _flexible_setup=flexible_setup,
                         _dynamics_signature=dynamics_signature, **kwargs)
