"""Zero-energy prefixes retain only original certified cache writes/rows."""
import numpy as np
import pytest

from test_free_mc_cuda import cuda,make_engine,aggregate_engine
from test_mc_packet_domains_cuda import capture,assert_equal


@pytest.mark.parametrize('bodies',[2,8,15,16,94,128])
@pytest.mark.parametrize('explicit',[None,False,True])
def test_free_prefix_default_policy_and_explicit_override(cuda,bodies,explicit):
    from types import SimpleNamespace
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    # Construction-policy fixture only: no physical arrays or step is needed.
    world=SimpleNamespace(n=bodies,port_size=6,device=0,model=SimpleNamespace(n_node=48))
    e=ResidentClusterMC(world,POSE_CUDA,free_prefix_packets=explicit)
    assert e.free_prefix_packets==(bodies>=16 if explicit is None else explicit)


@pytest.mark.parametrize('bodies',[2,8,15,16,94,128])
@pytest.mark.parametrize('explicit',[None,False,True])
def test_energy_endpoint_default_policy_and_explicit_override(cuda,bodies,explicit):
    from types import SimpleNamespace
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    world=SimpleNamespace(n=bodies,port_size=6,device=0,model=SimpleNamespace(n_node=48))
    e=ResidentClusterMC(world,POSE_CUDA,energy_endpoint_reuse=explicit)
    assert e.energy_endpoint_reuse==(bodies>=16 if explicit is None else explicit)


@pytest.mark.parametrize('case',['near_free','near_switch'])
def test_disabling_free_packets_also_disables_prefix_prediction(cuda,case):
    cp=cuda;values=[];supplied=tape(cp,11751)
    for enabled in [False,True]:
        e=make_engine(cp,case,False);e.free_prefix_packets=enabled
        out=e.run_tape(*supplied,trace=True);values.append(capture(e,out))
        assert not e.counters.get('free_predictions',0)
        assert not e.counters.get('energy_predictions',0)
    assert_equal(values[0],values[1])


def compare(cp,case,supplied,**options):
    values=[]
    for enabled in [False,True]:
        e=make_engine(cp,case,True);e.energy_packets=False;e.free_prefix_packets=enabled
        out=e.run_tape(*supplied,trace=True,**options)
        assert e.w.t_ps==0.
        values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    for key in ['reason','steps','time_ps','attempts','accepted','buffer','gap','minimum_binding','protection_radius']:
        assert values[0][1][key]==values[1][1][key],key
    return values


def tape(cp,seed=11701):
    r=cp.random.RandomState(seed)
    return r.standard_normal((64,8,6)),r.random_sample((64,8)),r.random_sample((64,8))


@pytest.mark.parametrize('case',['free','periodic','coupled','permuted','false_positive',
    'cached_empty','false_positive_slow','near_free','near_periodic','near_switch',
    'near_nonzero_cache','cached_nonempty','threshold','far'])
@pytest.mark.parametrize('events',[False,True])
def test_free_prefix_every_pose_cache_and_clock_matches(cuda,case,events):
    cp=cuda
    compare(cp,case,tape(cp),events=events,fixed_h=0. if events else 1.e-5)


@pytest.mark.parametrize('option,value',[('end_ps',235.),('output_at',235.),('end_ps',23500.),('output_at',23500.)])
def test_free_prefix_keeps_partial_ends_and_unclipped_output(cuda,option,value):
    cp=cuda;compare(cp,'near_free',tape(cp,11711),**{option:value})


@pytest.mark.parametrize('case',['reference','adaptive','fpt','domain'])
def test_free_prefix_recovers_exactly_at_unverified_sweep(cuda,case):
    cp=cuda;kind=dict(reference='near_free',adaptive='near_switch',fpt='threshold',domain='free')[case]
    e=make_engine(cp,kind,True);e.layout()
    noise=cp.zeros((64,8,6));keys=cp.full((64,8),.5);uniform=cp.full((64,8),.5)
    if case=='reference':step=6;body=1;h=1.e-5;move=[0.,2.1,0.,0.,0.,0.]
    elif case=='adaptive':step=5;body=1;h=1.e-5;move=[1.,0.,0.,0.,0.,0.]
    elif case=='fpt':step=7;body=1;h=.001;move=[1.,0.,0.,0.,0.,0.]
    else:step=13;body=1;h=.001;move=[-136.,0.,0.,0.,0.,0.]
    noise[step,body]=cp.linalg.solve(e.engine.B[body],cp.asarray(move))/np.sqrt(h)
    values=compare(cp,kind,(noise,keys,uniform))
    assert values[1][0].counters.get('free_committed_steps',0)>0
    if case=='fpt':assert values[1][1]['reason']==2 and values[1][1]['steps']==8
    else:assert values[1][0].counters.get('free_recovery_sweeps',0)>0


@pytest.mark.parametrize('permuted',[False,True])
def test_free_prefix_handles_unequal_body_cluster_maps(cuda,permuted):
    cp=cuda;r=cp.random.RandomState(11721)
    supplied=(r.standard_normal((64,7,6)),r.random_sample((64,7)),r.random_sample((64,7)))
    values=[]
    for enabled in [False,True]:
        e=aggregate_engine(cp,True,permuted=permuted);e.energy_packets=False;e.free_prefix_packets=enabled
        out=e.run_tape(*supplied,trace=True);values.append(capture(e,out))
    assert_equal(values[0],values[1])


@pytest.mark.parametrize('case',['near_free','near_switch','false_positive'])
def test_free_prefix_draws_no_new_random_rows(cuda,case):
    cp=cuda;values=[]
    for enabled in [False,True]:
        e=make_engine(cp,case,True);e.energy_packets=False;e.free_prefix_packets=enabled
        e.w.rng=cp.random.RandomState(11731)
        out=e.advance(steps=64);out['trace']=cp.empty(0)
        values.append((capture(e,out),e.w.rng.standard_normal(256).get()))
    assert_equal(values[0][0],values[1][0]);np.testing.assert_array_equal(values[0][1],values[1][1])


@pytest.mark.parametrize('case',['free','near_free','permuted'])
def test_free_prefix_noninteger_fixed_intervals_preserve_clock_bits(cuda,case):
    cp=cuda
    compare(cp,case,tape(cp,11741),fixed_h=3.142e-5,events=False,end_ps=255.123)
