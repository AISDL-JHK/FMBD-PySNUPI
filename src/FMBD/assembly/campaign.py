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
    layout = ('packet_normal_keys_uniform_v1' if config['mc_backend'] == 'gpu_resident_cluster_packets'
              else 'sequential_conditional_v1')
    config['mc_rng_layout'] = layout
    config['rng_checkpoint_schema'] = 'cupy_call_tape_v1'
    config['actual_concentration_nM'] = config['n_units'] / (6.02214076e23 * config['box_nm'] ** 3 * 1.e-24) * 1.e9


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
                 docking_criteria=None, runtime_options=None, timings=True):
        requested = dict(config or {})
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
        _validate_preset(parameters, criteria)
        resolved['interaction_parameters'] = parameters
        resolved['docking_criteria'] = criteria
        resolved['interaction_parameters_sha256'] = _json_sha256(parameters)
        resolved['docking_criteria_sha256'] = _json_sha256(criteria)
        resolved['assembly_checkpoint_schema'] = 'fmbd_cupy_campaign_v1'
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
        from .backends.cupy_legacy.source_manifest import SOURCE_SHA256
        provenance = dict(backend='FMBD.assembly.campaign', preset='six_helix_capture_morse_dh',
                          source_snapshot_sha256=SOURCE_SHA256, model_sha256=resolved['model_sha256'],
                          parent_restart=str(checkpoint) if checkpoint is not None else None,
                          parent_restart_sha256=_sha256(checkpoint) if checkpoint is not None else None,
                          exact_rng_replay_requires='matching CuPy/CUDA runtime and GPU RNG backend',
                          legacy_calibration_assumed=(saved is not None and 'interaction_parameters' not in saved['config']))
        (output_dir / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        self._world = Assembly(resolved, output_dir, initial=initial, checkpoint=checkpoint,
                               parameters=parameters, criteria=criteria)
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

    def run(self):
        """Advance once to a physical-time/wall-time/explicit stop condition."""
        if self._ran:
            raise RuntimeError('This simulation has already run; construct a new checkpoint continuation')
        self._ran = True
        return self._world.run()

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
