"""Nonzero-energy lookahead may commit only the unchanged small-step chain."""
import numpy as np
import pytest

from test_free_mc_cuda import cuda
from test_mc_packet_domains_cuda import capture,assert_equal


def engine(cp,enabled,case='interacting'):
    from test_mc_packet_domains_cuda import make_engine
    e=make_engine(cp,case,True)
    e.free_packets=True;e.energy_packets=enabled
    # Establish canonical lists AND initialized nonzero energies. The owner
    # clock is unchanged; a zero-displacement sweep draws no random numbers.
    e.run_tape(cp.zeros((1,8,6)),cp.full((1,8),.5),cp.full((1,8),.5),events=True)
    return e


def compare(cp,tape,*,case='interacting',setup=None,**kwargs):
    values=[]
    for enabled in [False,True]:
        e=engine(cp,enabled,case)
        if setup:setup(e)
        out=e.run_tape(*tape,trace=True,**kwargs)
        assert e.w.t_ps==0.
        values.append((e,out,capture(e,out)))
    for key in ['reason','steps','time_ps','attempts','accepted','buffer','gap',
                'minimum_binding','protection_radius']:
        assert values[0][1][key]==values[1][1][key],key
    assert_equal(values[0][2],values[1][2])
    return values


def tape(cp,seed=11421):
    r=cp.random.RandomState(seed)
    # Small but genuinely energy-changing proposals with essentially certain
    # acceptance permit a deterministic positive test of the lookahead path.
    return (r.standard_normal((64,8,6))*.001,r.random_sample((64,8)),cp.full((64,8),1.e-250))


@pytest.mark.parametrize('events',[False,True])
def test_positive_energy_every_pose_cache_and_clock_match(cuda,events):
    cp=cuda
    values=compare(cp,tape(cp),events=events,fixed_h=0. if events else 1.e-5)
    e=values[1][0]
    assert e.counters.get('energy_committed_steps',0)==64,e.counters
    assert float(e.energies[0,1].get())!=0.


@pytest.mark.parametrize('option,value',[('end_ps',235.),('output_at',230.)])
def test_energy_packet_keeps_partial_end_and_output_semantics(cuda,option,value):
    cp=cuda;values=compare(cp,tape(cp),**{option:value})
    assert values[1][0].counters.get('energy_committed_steps',0)>0


def test_rejected_metropolis_move_recovers_same_tape_after_verified_prefix(cuda):
    cp=cuda;noise,keys,uniform=tape(cp)
    uniform[:]=1.
    values=compare(cp,(noise,keys,uniform))
    assert values[0][1]['accepted']<values[0][1]['attempts']
    assert 0<values[1][0].counters.get('energy_committed_steps',0)<64
    assert values[1][0].counters.get('energy_recovery_sweeps',0)>0


def test_stale_energy_cache_cannot_be_replaced_by_recomputed_energy(cuda):
    cp=cuda
    def setup(e):e.energies[0,1]=123.
    values=compare(cp,tape(cp),setup=setup)
    assert values[1][0].counters.get('energy_committed_steps',0)==63
    assert values[1][0].counters.get('energy_recovery_sweeps',0)==1
    assert values[1][0].counters.get('energy_discard_reason_2',0)==1


def test_possible_reference_rebuild_runs_original_same_tape(cuda):
    cp=cuda;noise,keys,uniform=tape(cp);e=engine(cp,False);e.layout()
    noise[6,1]=cp.linalg.solve(e.engine.B[1],cp.asarray([0.,2.1,0.,0.,0.,0.]))/np.sqrt(1.e-5)
    values=compare(cp,(noise,keys,uniform))
    assert 0<values[1][0].counters.get('energy_committed_steps',0)<64
    assert values[1][0].counters.get('energy_recovery_sweeps',0)>0


def test_many_nonzero_packets_preserve_initialized_cache_bits(cuda):
    cp=cuda;engines=[engine(cp,enabled) for enabled in [False,True]]
    for seed in range(11440,11448):
        supplied=tape(cp,seed);values=[]
        for e in engines:
            out=e.run_tape(*supplied,trace=True)
            e.w.t_ps=out['time_ps'];values.append((out,capture(e,out)))
        for key in ['steps','time_ps','attempts','accepted','buffer','reason']:
            assert values[0][0][key]==values[1][0][key],key
        assert_equal(values[0][1],values[1][1])
    assert engines[1].counters.get('energy_committed_steps',0)==512


def test_multiple_interacting_pairs_keep_ordered_energy_sums(cuda):
    cp=cuda;values=compare(cp,tape(cp),case='three_interacting')
    assert values[1][0].counters.get('energy_committed_steps',0)==64


@pytest.mark.parametrize('permuted',[False,True])
def test_group_order_and_periodic_images_keep_exact_energy_bits(cuda,permuted):
    from test_mc_packet_domains_cuda import make_engine
    cp=cuda;values=[];supplied=tape(cp)
    for enabled in [False,True]:
        e=make_engine(cp,'interacting',True);w=e.w
        delta=cp.asarray([2500.,-2500.,0.]);w.c[1]+=delta;w.xyz[1]+=delta;w.clusters[1].C+=delta
        if permuted:w.clusters={i:w.clusters[i] for i in [3,0,5,1,7,2,6,4]}
        e.free_packets=True;e.energy_packets=enabled
        e.run_tape(cp.zeros((1,8,6)),cp.full((1,8),.5),cp.full((1,8),.5),events=True)
        out=e.run_tape(*supplied,trace=True)
        values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    assert values[1][0].counters.get('energy_committed_steps',0)==64


def test_native_capture_morse_and_exclusion_energy_matches(cuda):
    from test_accelerated_ports_cuda import make_world
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    cp=cuda;r=cp.random.RandomState(11490)
    supplied=(r.standard_normal((64,2,6))*.0001,r.random_sample((64,2)),cp.full((64,2),1.e-250))
    values=[]
    for enabled in [False,True]:
        e=ResidentClusterMC(make_world(cp),POSE_CUDA,free_packets=True,packet_domains=True,energy_packets=enabled)
        # Fixed-interval K=0 has no event/energy screen and therefore does not
        # initialize a Verlet list. A zero-displacement sweep establishes it.
        e.run_tape(cp.zeros((1,2,6)),cp.full((1,2),.5),cp.full((1,2),.5),events=False,fixed_h=1.e-5)
        out=e.run_tape(*supplied,trace=True,events=False,fixed_h=1.e-5)
        values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    assert values[1][0].counters.get('energy_committed_steps',0)==64
    assert values[1][1]['accepted']==128


def test_free_port_handoff_is_not_skipped_by_positive_energy_prediction(cuda):
    cp=cuda
    def setup(e):e.w.cfg['handoff_nm']=5000.
    values=compare(cp,tape(cp),setup=setup)
    assert values[0][1]['reason']==1 and values[0][1]['steps']==0
    assert not values[1][0].counters.get('energy_committed_steps',0)


def test_rng_draws_are_unchanged_with_speculative_energy_evaluation(cuda):
    cp=cuda;values=[]
    for enabled in [False,True]:
        e=engine(cp,enabled);e.w.rng=cp.random.RandomState(11511)
        out=e.advance(steps=64);out['trace']=cp.empty(0)
        values.append((capture(e,out),e.w.rng.standard_normal(256).get()))
    assert_equal(values[0][0],values[1][0])
    np.testing.assert_array_equal(values[0][1],values[1][1])


def test_a_rejected_sweep_after_a_long_prefix_does_not_redo_that_prefix(cuda):
    cp=cuda;noise,keys,uniform=tape(cp);e=engine(cp,False)
    noise[17,1]=cp.linalg.solve(e.engine.B[1],cp.asarray([-1.,0.,0.,0.,0.,0.]))/np.sqrt(1.e-5)
    uniform[17]=1.
    values=compare(cp,(noise,keys,uniform),fixed_h=1.e-5,events=False)
    assert values[0][1]['accepted']<values[0][1]['attempts']
    assert values[1][0].counters.get('energy_committed_steps',0)>=17
    assert values[1][0].counters.get('energy_recovery_sweeps',0)>0


def test_mid_packet_domain_escape_recovers_before_the_unproved_trial(cuda):
    cp=cuda;noise,keys,uniform=tape(cp);e=engine(cp,False)
    noise[13,2]=cp.linalg.solve(e.engine.B[2],cp.asarray([-596.,0.,0.,0.,0.,0.]))/np.sqrt(1.e-5)
    values=compare(cp,(noise,keys,uniform),fixed_h=1.e-5,events=False)
    assert values[1][0].counters.get('energy_committed_steps',0)>0
    assert values[1][0].counters.get('energy_recovery_sweeps',0)>0


def test_maximum_packet_with_frequent_rejections_uses_bounded_python_stack(cuda):
    cp=cuda;r=cp.random.RandomState(11590)
    supplied=(r.standard_normal((256,8,6))*.001,r.random_sample((256,8)),cp.ones((256,8)))
    values=compare(cp,supplied)
    assert values[1][1]['steps']==256
    assert values[1][0].counters.get('energy_recovery_sweeps',0)>0


@pytest.mark.parametrize('option,value',[('end_ps',235.),('output_at',235.)])
def test_recovery_keeps_fractional_end_and_unclipped_output_times(cuda,option,value):
    cp=cuda;noise,keys,uniform=tape(cp);uniform[:]=1.
    values=compare(cp,(noise,keys,uniform),**{option:value})
    assert values[1][1]['time_ps']==(235. if option=='end_ps' else 240.)


@pytest.mark.parametrize('case',['adaptive_change','fpt_crossing'])
def test_prefix_recovery_preserves_timestep_change_and_fpt_event_priority(cuda,case):
    cp=cuda;values=[]
    noise=cp.zeros((64,8,6));keys=cp.full((64,8),.5);uniform=cp.full((64,8),.5)
    for enabled in [False,True]:
        e=engine(cp,enabled)
        if case=='adaptive_change':step=5;move=cp.asarray([10.,0.,0.,0.,0.,0.])
        else:step=8;move=cp.asarray([296.5,300.,300.,0.,0.,0.])
        noise[step,1]=cp.linalg.solve(e.engine.B[1],move)/np.sqrt(1.e-5)
        out=e.run_tape(noise,keys,uniform,trace=True)
        values.append((e,out,capture(e,out)))
        assert e.w.t_ps==0.
    assert_equal(values[0][2],values[1][2])
    for key in ['steps','time_ps','attempts','accepted','buffer','reason','gap','minimum_binding','protection_radius']:
        assert values[0][1][key]==values[1][1][key],key
    assert values[1][0].counters.get('energy_recovery_sweeps',0)>0
    if case=='fpt_crossing':assert values[1][1]['reason']==2 and values[1][1]['steps']==9
    else:assert values[1][1]['buffer']>0 and values[1][1]['steps']==64


def test_zero_energy_uncertainty_does_not_enter_the_nonzero_lookahead(cuda):
    from test_free_mc_cuda import make_engine
    cp=cuda;values=[];supplied=tape(cp)
    for enabled in [False,True]:
        e=make_engine(cp,'cached_nonempty',True)
        # This fixture's current list/reference cannot certify free motion;
        # with unknown energies the old bulk fallback is still authoritative.
        e.energies.fill(cp.nan);e.energy_packets=enabled
        out=e.run_tape(*supplied,trace=True)
        values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    assert not values[1][0].counters.get('energy_predictions',0)


def test_unknown_energy_uses_bulk_sampler_then_enables_nonzero_prediction(cuda):
    from test_mc_packet_domains_cuda import make_engine
    cp=cuda;values=[]
    engines=[]
    for enabled in [False,True]:
        e=make_engine(cp,'interacting',True);e.free_packets=True;e.energy_packets=enabled
        engines.append(e)
    for seed in [11610,11611]:
        supplied=tape(cp,seed);values=[]
        for e in engines:
            out=e.run_tape(*supplied,trace=True);e.w.t_ps=out['time_ps']
            values.append((out,capture(e,out)))
        assert_equal(values[0][1],values[1][1])
        assert values[0][0]['accepted']==values[1][0]['accepted']
        if seed==11610:assert not engines[1].counters.get('energy_predictions',0)
    assert engines[1].counters.get('energy_committed_steps',0)==64
