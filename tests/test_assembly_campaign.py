"""CPU-only packaging and restart validation for the optional CUDA facade.

No test initializes CUDA or executes a GPU kernel. Backend construction is
replaced explicitly when facade state transfer or output policy is checked.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import pytest

from FMBD.assembly import campaign


BACKEND = Path(campaign.__file__).parent / 'backends' / 'cupy_legacy'


def test_public_campaign_import_needs_no_cuda_and_writes_no_install_files(tmp_path):
    script = r"""
import importlib.abc
import os
from pathlib import Path
import sys
class NoOptionalCuda(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('cupy', 'scipy'):
            raise AssertionError('Optional dependency imported: '+fullname)
sys.meta_path.insert(0, NoOptionalCuda())
keys=('TEMP','TMP','CUPY_CACHE_DIR','CUDA_PATH')
before={key:os.environ.get(key) for key in keys}
import FMBD.assembly.campaign as campaign
parameters,criteria=campaign.campaign_preset()
assert len(parameters['binding']['pairs']) == 12
assert criteria['full_pairs_required'] == 6
assert before == {key:os.environ.get(key) for key in keys}
assert 'cupy' not in sys.modules
import torch
assert not torch.cuda.is_initialized()
"""
    package = Path(campaign.__file__).parents[1]
    before = {str(path.relative_to(package)) for path in package.rglob('*')}
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(package.parent), CUDA_VISIBLE_DEVICES='')
    result = subprocess.run([sys.executable, '-B', '-c', script], cwd=tmp_path,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert before == {str(path.relative_to(package)) for path in package.rglob('*')}


def test_preset_data_is_independent_and_custom_dh_is_rejected():
    parameters, criteria = campaign.campaign_preset()
    original, _ = campaign.campaign_preset()
    parameters['binding']['rest_distance_nm'][0] = 0.123
    assert campaign.campaign_preset()[0] == original
    parameters, criteria = campaign.campaign_preset()
    parameters['DH']['magnesium_mM'] = 40.
    with pytest.raises(ValueError, match='fixes the DH'):
        campaign._validate_preset(parameters, criteria)


@pytest.mark.parametrize('updates', [
    {'n_units': 129}, {'n_units': 1}, {'OU': True}, {'dt_FMBD_ps': 10.},
    {'dt_near_MC_ps': 20.}, {'end_us': None, 'wall_limit_s': None},
    {'mc_packet_steps': 0}, {'box_nm': float('nan')},
])
def test_unsupported_config_fails_without_cuda(updates):
    config = {**campaign._DEFAULT_CONFIG, **updates}
    with pytest.raises(ValueError):
        campaign._validate_config(config)


def test_missing_optional_dependencies_have_meaningful_error(monkeypatch, tmp_path):
    model = tmp_path / 'model.pkl'
    model.write_bytes(b'model identity only; no backend must load this')
    initialized = []
    monkeypatch.setattr(campaign, 'initialize_campaign_cuda', lambda **kwargs: initialized.append(kwargs))
    original_import = builtins.__import__
    def unavailable(name, *args, **kwargs):
        if name.endswith('cupy_legacy.timed_assembly'):
            raise ModuleNotFoundError("No module named 'cupy'", name='cupy')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', unavailable)
    with pytest.raises(ImportError, match='optional CuPy.*SciPy'):
        campaign.CampaignAssemblySimulation(model, tmp_path / 'out')
    assert len(initialized) == 1
    assert not (tmp_path / 'out').exists()


def test_existing_output_is_never_overwritten(monkeypatch, tmp_path):
    model = tmp_path / 'model.pkl'
    model.write_bytes(b'model')
    output = tmp_path / 'existing'
    output.mkdir()
    sentinel = output / 'restart.pt'
    sentinel.write_bytes(b'existing scientific state')
    monkeypatch.setattr(campaign, 'initialize_campaign_cuda', lambda **kwargs: pytest.fail('Unexpected CUDA setup'))
    with pytest.raises(FileExistsError, match='new or empty'):
        campaign.CampaignAssemblySimulation(model, output)
    assert sentinel.read_bytes() == b'existing scientific state'


def test_relocated_equal_model_and_legacy_state_transfer(monkeypatch, tmp_path):
    original = tmp_path / 'old-model.pkl'
    relocated = tmp_path / 'relocated-model.pkl'
    original.write_bytes(b'identical reduced model')
    relocated.write_bytes(original.read_bytes())
    checkpoint = tmp_path / 'restart.pt'
    checkpoint.write_bytes(b'trusted legacy checkpoint, replaced by CPU fixture loader')
    arrays = dict(q=np.arange(6).reshape(2, 3), R=np.stack((np.eye(3), np.eye(3))),
                  c=np.arange(6).reshape(2, 3))
    saved = dict(config=dict(model=str(original), n_units=2, box_nm=2500., handoff_nm=3.,
                             post_dock_relax_ns=200.), time_ps=1234.5,
                 clusters=[], stats=dict(mc_sweeps=10), **arrays)
    monkeypatch.setattr(campaign, '_load_checkpoint', lambda path: saved)
    monkeypatch.setattr(campaign, 'initialize_campaign_cuda', lambda **kwargs: None)
    class FakeDeviceArray:
        def __init__(self, value): self.value = value
        def get(self): return self.value
    class FakeAssembly:
        def __init__(self, config, output, initial=None, checkpoint=None, **kwargs):
            self.cfg, self.t_ps, self.stats = config, saved['time_ps'], saved['stats']
            for key, value in arrays.items(): setattr(self, key, FakeDeviceArray(value.copy()))
    monkeypatch.setitem(sys.modules, 'FMBD.assembly.backends.cupy_legacy.assembly',
                        types.SimpleNamespace(Assembly=FakeAssembly))
    output = tmp_path / 'continuation'
    simulation = campaign.CampaignAssemblySimulation.from_checkpoint(
        checkpoint, output, model_path=relocated,
        config_overrides=dict(end_us=200000.), timings=False)
    assert simulation.config['model'] == str(relocated.resolve())
    assert simulation.time_ps == saved['time_ps']
    assert json.loads((output / 'restart_transfer.json').read_text()) == dict(q=True, R=True, c=True, clock=True)
    assert simulation.config['post_dock_relax_ns'] == 200.
    assert json.loads((output / 'provenance.json').read_text())['legacy_calibration_assumed'] is True
    assert checkpoint.read_bytes().startswith(b'trusted legacy')


def test_restart_policy_change_is_rejected_before_cuda(monkeypatch, tmp_path):
    model = tmp_path / 'model.pkl'
    model.write_bytes(b'model')
    saved = dict(config=dict(model=str(model), n_units=2, handoff_nm=3., post_dock_relax_ns=200.))
    monkeypatch.setattr(campaign, '_load_checkpoint', lambda path: saved)
    monkeypatch.setattr(campaign, 'initialize_campaign_cuda', lambda **kwargs: pytest.fail('Unexpected CUDA setup'))
    with pytest.raises(ValueError, match='physical/policy'):
        campaign.CampaignAssemblySimulation(model, tmp_path / 'out', checkpoint=tmp_path / 'restart.pt',
                                            config=dict(post_dock_relax_ns=0.))


def _cuda_constants(path):
    result = {}
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            value = node.value.value
            if isinstance(value, str) and ('__global__' in value or '__device__' in value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        result[target.id] = hashlib.sha256(value.encode('utf-8')).hexdigest()
    return result


def test_all_packaged_cuda_source_strings_match_versioned_hashes():
    from FMBD.assembly.backends.cupy_legacy.source_manifest import CUDA_CONSTANT_SHA256
    actual = {path.name: constants for path in BACKEND.glob('*.py')
              if (constants := _cuda_constants(path))}
    assert actual == CUDA_CONSTANT_SHA256
    assert sum(map(len, actual.values())) == 12


@pytest.mark.parametrize('devices', [[], [1,0], [0,0], [0,1,2,3,4], [False,1], [0,1.5]])
def test_invalid_mc_prefetch_device_selection_is_rejected(devices):
    from copy import deepcopy
    from FMBD.assembly.campaign import _DEFAULT_CONFIG, _validate_config
    config=deepcopy(_DEFAULT_CONFIG)
    config.update(device=0,mc_prefetch_devices=devices)
    with pytest.raises(ValueError,match='mc_prefetch_devices'):
        _validate_config(config)


def test_helpers_have_no_archive_imports_or_install_directory_writes():
    helper_names = {path.stem for path in BACKEND.glob('*.py')}
    for path in BACKEND.glob('*.py'):
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source)
        assert 'sys.path' not in source
        assert 'ASSEMBLY_SIMULATIONS/' not in source
        assert 'user_runs/' not in source
        assert 'gpu_runtime_temp' not in source
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in helper_names:
                assert node.level > 0, (path.name, node.module)
    restore = next(node for node in ast.walk(ast.parse((BACKEND / 'assembly.py').read_text()))
                   if isinstance(node, ast.FunctionDef) and node.name == 'restore')
    assert "('model', 'n_units'" not in ast.unparse(restore)


def test_timing_write_error_does_not_hide_primary_error(monkeypatch, tmp_path, capsys):
    name = 'FMBD.assembly.backends.cupy_legacy.timed_assembly'
    base_name = 'FMBD.assembly.backends.cupy_legacy.assembly'
    class Base:
        def __init__(self):
            self.out, self.started, self.t_ps, self.n = tmp_path, time.perf_counter(), 0., 2
        def method(self, *args, **kwargs): pass
        route = advance_singleton_search = advance_far = advance_mc = advance_mc_packet = method
        advance_fmbd = build_fmbd = detect_docking = snapshot = save_checkpoint = method
        def run(self):
            self.save_checkpoint()
            raise ValueError('primary integration failure')
    def broken_json(*args, **kwargs): raise OSError('metrics write failed')
    monkeypatch.setitem(sys.modules, base_name, types.SimpleNamespace(Assembly=Base, atomic_json=broken_json, now=lambda: 'now'))
    spec = importlib.util.spec_from_file_location(name, BACKEND / 'timed_assembly.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    world = module.Assembly()
    with pytest.raises(ValueError, match='primary integration failure'):
        world.run()
    assert 'metrics write failed' in world._timing_write_error
    assert 'performance timings could not be saved' in capsys.readouterr().err


def test_final_output_failure_preserves_primary_exception_and_other_outputs(tmp_path):
    # Exercise the real scheduler's error/finalization method without importing
    # the CuPy module or executing routing, potentials, dynamics, or GPU code.
    tree = ast.parse((BACKEND / 'assembly.py').read_text(encoding='utf-8'))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Assembly')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    namespace = dict(math=__import__('math'), time=time, sys=sys, now=lambda: 'now',
                     atomic_json=lambda path, value: path.write_text(json.dumps(value)))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(BACKEND / 'assembly.py'), 'exec'), namespace)
    class World:
        cfg, t_ps, started, out = dict(end_us=1., wall_limit_s=None), 0., time.perf_counter(), tmp_path
        stats, bonds, active_groups, clusters = {}, set(), [], {}
        frames, events, log = io.StringIO(), io.StringIO(), io.StringIO()
        def route(self): raise ValueError('primary route failure')
        def event(self, *args, **kwargs): pass
        def snapshot(self, phase): raise OSError('DCD write failed')
        def write_structure(self, path): path.write_text('final mmCIF')
        def save_checkpoint(self): (self.out / 'restart.pt').write_text('final checkpoint')
        def relaxation_status(self): return []
    world = World()
    with pytest.raises(ValueError, match='primary route failure'):
        namespace['run'](world)
    assert (tmp_path / 'final_structure.cif').is_file()
    assert (tmp_path / 'restart.pt').is_file()
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['reason'] == 'finalization_error'
    assert summary['simulation_stop_reason'] == 'error'
    assert summary['status'] == 'error'
    assert all(handle.closed for handle in (world.frames, world.events, world.log))



def _packaged_legacy_method(name):
    tree = ast.parse((BACKEND / 'assembly.py').read_text(encoding='utf-8'))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Assembly')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = dict(math=__import__('math'), time=time, sys=sys, now=lambda: 'now',
                     atomic_json=lambda path, value: path.write_text(json.dumps(value)))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(BACKEND / 'assembly.py'), 'exec'), namespace)
    return namespace[name]


@pytest.mark.parametrize('stage', ['MC', 'FMBD'])
@pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt, SystemExit])
def test_partial_interval_error_preserves_checkpoint_and_clock(tmp_path, stage, error_type):
    checkpoint = tmp_path / 'restart.pt'
    checkpoint.write_bytes(b'last consistent scientific checkpoint')
    class World:
        def __init__(self):
            self.cfg = dict(end_us=1., wall_limit_s=None, mc_backend='gpu_resident_cluster_packets')
            self.out, self.started, self.t_ps = tmp_path, time.perf_counter(), 12.
            self.stats, self.bonds, self.active_groups, self.clusters = {}, set(), [], {}
            self.active = {0, 1} if stage == 'FMBD' else set()
            self.frames, self.events, self.log = io.StringIO(), io.StringIO(), io.StringIO()
            self._state_valid, self._last_checkpoint_time_ps = True, 10.
            self.exports = []
            self.pose = 'consistent'
        def route(self): return 8., None
        def advance_singleton_search(self, end_ps): return False
        def advance_mc_packet(self, end_ps):
            self.pose = 'partial MC proposal state'
            raise error_type('failed interval')
        def advance_mc(self, dt): self.pose = 'MC advanced but FMBD not yet committed'
        def advance_fmbd(self, dt):
            self.pose = 'partially integrated FMBD state'
            raise error_type('failed interval')
        def event(self, *args, **kwargs): pass
        def relaxation_status(self): return []
        def snapshot(self, phase): self.exports.append(('snapshot', phase))
        def write_structure(self, path): self.exports.append(('structure', path))
        def save_checkpoint(self):
            self.exports.append(('restart', None))
            checkpoint.write_bytes(b'INVALID partial state')
    world = World()
    with pytest.raises(error_type, match='failed interval'):
        _packaged_legacy_method('run')(world)
    assert world.t_ps == 12.
    assert world.pose != 'consistent'
    assert world._state_valid is False
    assert world.exports == []
    assert checkpoint.read_bytes() == b'last consistent scientific checkpoint'
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['state_consistent'] is False
    assert summary['checkpoint_preserved'] is True
    assert summary['last_checkpoint_time_us'] == 10. / 1.e6
    assert summary['reason'] == summary['simulation_stop_reason'] == 'error'
    assert summary['status'] == 'error'
    assert all(handle.closed for handle in (world.frames, world.events, world.log))


@pytest.mark.parametrize('state_valid,advancing', [(False, False), (True, True)])
def test_checkpoint_refuses_invalid_or_incomplete_interval(state_valid, advancing):
    world = types.SimpleNamespace(_state_valid=state_valid, _advancing=advancing)
    with pytest.raises(RuntimeError, match='last consistent checkpoint is preserved'):
        _packaged_legacy_method('save_checkpoint')(world)


def test_successful_interval_commits_before_checkpoint(tmp_path):
    class World:
        def __init__(self):
            self.cfg = dict(end_us=1.e-5, wall_limit_s=None, mc_backend='gpu_resident_cluster_packets', mc_output_us=10.)
            self.out, self.started, self.t_ps = tmp_path, time.perf_counter(), 0.
            self.stats, self.bonds, self.active_groups, self.clusters, self.active = {}, set(), [], {}, set()
            self.frames, self.events, self.log = io.StringIO(), io.StringIO(), io.StringIO()
            self._state_valid, self._last_checkpoint_time_ps, self.next_mc_output_ps = True, 0., 0.
            self.checkpoint_states = []
        def route(self): return 8., None
        def advance_singleton_search(self, end_ps): return False
        def advance_mc_packet(self, end_ps): self.t_ps = end_ps
        def event(self, *args, **kwargs): pass
        def relaxation_status(self): return []
        def snapshot(self, phase): pass
        def write_structure(self, path): path.write_text('valid final mmCIF')
        def save_checkpoint(self):
            assert self._state_valid and not self._advancing
            self.checkpoint_states.append(self.t_ps)
            self._last_checkpoint_time_ps = self.t_ps
            (self.out / 'restart.pt').write_text('valid committed state')
    world = World()
    assert _packaged_legacy_method('run')(world) == 'time_reached'
    assert world.checkpoint_states == [10.]
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['state_consistent'] is True
    assert summary['checkpoint_preserved'] is False
    assert summary['last_checkpoint_time_us'] == 1.e-5



def _offline_wrapper_path():
    path = Path(__file__).resolve().parents[2] / 'ASSEMBLY_SIMULATIONS' / 'hybrid_assembly_draft_[20261109_223228]' / 'run_with_async_dcd.py'
    if not path.is_file():
        pytest.skip('offline research continuation wrapper is outside the installed package')
    return path


def test_offline_async_wrapper_import_and_help_do_not_bootstrap_gpu(monkeypatch,capsys):
    original_import=builtins.__import__
    def no_gpu_import(name,*args,**kwargs):
        if name.split('.')[0] in ('FMBD','torch','cupy','run_with_timings'):
            raise AssertionError('GPU/runtime import during offline wrapper inspection: '+name)
        return original_import(name,*args,**kwargs)
    spec=importlib.util.spec_from_file_location('offline_async_dcd_inspection',_offline_wrapper_path())
    module=importlib.util.module_from_spec(spec)
    monkeypatch.setattr(builtins,'__import__',no_gpu_import)
    spec.loader.exec_module(module)
    assert module.main(['--help']) == 0
    assert '--dcd-publish-min-seconds' in capsys.readouterr().out


def test_offline_async_wrapper_preserves_frames_and_original_physics_methods(tmp_path):
    spec=importlib.util.spec_from_file_location('offline_async_dcd_policy_test',_offline_wrapper_path())
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Writer:
        def __init__(self): self.frame_count,self.publications=0,0
        def append(self,coordinates): self.frame_count+=1
        def publish(self,destination=None): self.publications+=1;return True
    class Publisher:
        def __init__(self,writer,**kwargs):
            self.writer,self.requests,self.finishes=writer,0,0
            self.options=kwargs
        @property
        def status(self): return dict(running=False,scheduled=self.requests,published=self.finishes)
        def request(self): self.requests+=1;return True
        def wait(self): pass
        def finish(self,destination=None): self.finishes+=1;return self.writer.publish(destination)
    class Base:
        def __init__(self,cfg,out,initial=None,checkpoint=None):
            self.cfg,self.out,self.t_ps=dict(cfg),Path(out),17.
            self.dcd=Writer()
            self.snapshot('initial')
            self.save_checkpoint()
        def snapshot(self,phase):
            self.dcd.append(phase)
            self.dcd.publish()
            (self.out/'progress.json').write_text(json.dumps(dict(time_ps=self.t_ps,phase=phase)))
        def save_checkpoint(self): (self.out/'restart.pt').write_text('consistent checkpoint')
        def advance_mc(self,*args): pass
        def advance_fmbd(self,*args): pass
        def route(self,*args): pass
        def detect_docking(self,*args): pass
        def run(self): return 'original'
    def timings(world,final=False):
        (world.out/'performance_timings.json').write_text(json.dumps(dict(final=final,methods={})))
    def guarded_run(world):
        world.snapshot('final')
        world.save_checkpoint()
        world._dcd_publisher.finish()
        return 'time_reached'
    original=types.SimpleNamespace(Assembly=Base,original_run=Base.run,save_timings=timings)
    cls=module.make_async_assembly(original,Publisher,guarded_run,min_interval_s=60.,copy_budget_fraction=.05)
    for name in ('advance_mc','advance_fmbd','route','detect_docking'):
        assert getattr(cls,name) is getattr(Base,name)
    world=cls(dict(seed=123),tmp_path)
    raw=world.dcd.writer
    assert raw.frame_count == raw.publications == 1
    world.snapshot('MC');world.snapshot('FMBD')
    assert raw.frame_count == 3 and raw.publications == 1
    assert world._dcd_publisher.requests == 2
    assert world.run() == 'time_reached'
    assert raw.frame_count == 4 and raw.publications == 2
    assert world._dcd_publisher.finishes == 1
    assert world.cfg['seed'] == 123
    assert world._dcd_publisher.options == dict(min_interval_s=60.,copy_budget_fraction=.05)
    assert json.loads((tmp_path/'performance_timings.json').read_text())['dcd_publication']['published'] == 1
    previous=(tmp_path/'restart.pt').read_bytes()
    world._advancing=True
    with pytest.raises(RuntimeError,match='incomplete interval'):
        world.save_checkpoint()
    assert (tmp_path/'restart.pt').read_bytes() == previous
