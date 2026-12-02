"""Nonzero-energy lookahead may commit only the unchanged small-step chain."""
import numpy as np
import pytest

from test_free_mc_cuda import cuda
from test_mc_packet_domains_cuda import capture,assert_equal


def engine(cp,enabled,case='interacting'):
    from test_mc_packet_domains_cuda import make_engine
    e=make_engine(cp,case,True)
    e.free_packets=True;e.energy_packets=enabled;e.energy_node_cache=enabled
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
        e.free_packets=True;e.energy_packets=enabled;e.energy_node_cache=enabled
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
        e=ResidentClusterMC(make_world(cp),POSE_CUDA,free_packets=True,packet_domains=True,energy_packets=enabled,energy_node_cache=enabled)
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
        e=make_engine(cp,'interacting',True);e.free_packets=True;e.energy_packets=enabled;e.energy_node_cache=enabled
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


@pytest.mark.parametrize('budget',[0,1,256*1024*1024])
def test_node_cache_budget_only_selects_the_computation_path(cuda,budget):
    cp=cuda;supplied=tape(cp,11650);values=[]
    for enabled in [False,True]:
        e=engine(cp,True);e.energy_node_cache=enabled;e.energy_node_cache_max_bytes=budget
        out=e.run_tape(*supplied,trace=True);values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    assert bool(values[1][0].counters.get('energy_node_cache_builds',0))==(budget>1)
    assert values[1][0].counters.get('energy_committed_steps',0)==64


def test_node_cache_allocation_failure_keeps_the_original_tape(cuda,monkeypatch):
    cp=cuda;supplied=tape(cp,11651);values=[];real_empty=cp.empty;failures=[]
    for oom in [False,True]:
        e=engine(cp,True);e.energy_node_cache=oom
        def allocate(shape,*args,**kwargs):
            if isinstance(shape,tuple) and len(shape)==3 and shape[-1]==6*e.w.model.n_node:
                failures.append(shape)
                raise cp.cuda.memory.OutOfMemoryError(int(np.prod(shape))*8,0)
            return real_empty(shape,*args,**kwargs)
        with monkeypatch.context() as patch:
            if oom:patch.setattr(cp,'empty',allocate)
            out=e.run_tape(*supplied,trace=True)
        values.append((e,out,capture(e,out)))
    assert len(failures)==1
    assert_equal(values[0][2],values[1][2])
    assert values[1][0].counters.get('energy_node_cache_oom',0)==1
    assert values[1][0].counters.get('energy_committed_steps',0)==64


def large_aggregate_engine(cp,enabled,cache,permuted=False):
    from test_mc_geometry_cuda import _world
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly,PairEnergy,POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    w=_world(cp,'empty');w.n=12
    centers=np.zeros((12,3));centers[:10,2]=np.arange(10)*60.
    centers[10]=[3.5,0.,0.];centers[11]=[1100.,1100.,1100.]
    w.c=cp.asarray(centers);w.R=cp.repeat(cp.eye(3)[None],12,axis=0)
    w.y=cp.repeat(w.y[:1],12,axis=0)
    w.xyz=cp.einsum('nij,nkj->nki',w.R,w.y)+w.c[:,None]
    w.body_radii=cp.linalg.norm(w.y,axis=2).max(axis=1)
    w.bonds={(i,'R',i+1,'L') for i in range(9)}
    w.occupied={(i,p) for edge in w.bonds for i,p in [(edge[0],edge[1]),(edge[2],edge[3])]}
    w.energy=PairEnergy(w)
    members=[(0,tuple(range(10))),(10,(10,)),(11,(11,))]
    if permuted:members=[members[2],members[0],members[1]]
    w.clusters={key:Assembly.make_cluster(w,ids) for key,ids in members}
    e=ResidentClusterMC(w,POSE_CUDA,free_packets=True,packet_domains=True,
        energy_packets=enabled,energy_node_cache=cache)
    e.run_tape(cp.zeros((1,3,6)),cp.full((1,3),.5),cp.full((1,3),.5),events=True)
    return e


@pytest.mark.parametrize('cache',[False,True])
@pytest.mark.parametrize('events',[False,True])
@pytest.mark.parametrize('permuted',[False,True])
def test_many_internal_pairs_do_not_disable_external_energy_work(cuda,cache,events,permuted):
    cp=cuda;r=cp.random.RandomState(11670)
    supplied=(r.standard_normal((64,3,6))*.001,r.random_sample((64,3)),cp.full((64,3),1.e-250))
    values=[]
    for enabled in [False,True]:
        e=large_aggregate_engine(cp,enabled,cache,permuted)
        out=e.run_tape(*supplied,trace=True,events=events,fixed_h=0. if events else 1.e-5)
        values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    for key in ['steps','time_ps','attempts','accepted','buffer','reason','gap','minimum_binding','protection_radius']:
        assert values[0][1][key]==values[1][1][key],key
    e=values[1][0]
    assert int(e.domain_count.get()[0])>16
    assert 0<int(e._energy_packet.work_counts.get()[0])<=16
    assert e.counters.get('energy_internal_pair_work_omissions',0)>0
    assert e.counters.get('energy_committed_steps',0)==64


def test_compacting_energy_pairs_keeps_internal_free_port_handoff(cuda):
    from test_free_mc_cuda import aggregate_engine
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly
    cp=cuda;values=[]
    for enabled in [False,True]:
        e=aggregate_engine(cp,True);w=e.w
        w.c[2]=cp.asarray([3.5,0.,0.]);w.xyz=cp.einsum('nij,nkj->nki',w.R,w.y)+w.c[:,None]
        w.clusters={key:Assembly.make_cluster(w,cl.members) for key,cl in w.clusters.items()}
        # Only the rigid dimer's internal unused ports remain available.
        # Otherwise an external handoff could mask accidentally dropped
        # internal checks when the diagnostic threshold is made very large.
        w.occupied.update((i,p) for i in range(2,w.n) for p in ['L','R'])
        e.energy_packets=enabled;e.energy_node_cache=True
        e.run_tape(cp.zeros((1,7,6)),cp.full((1,7),.5),cp.full((1,7),.5),events=True)
        cross=e.group[:,None]!=e.group[None,:]
        assert int(cp.sum(e.free*cross[:,:,None]).get())==0
        assert int(cp.sum(e.free[0,1]).get())>0
        assert float(e.energies[0,2].get())>0.
        w.cfg['handoff_nm']=5000.
        out=e.run_tape(cp.zeros((64,7,6)),cp.full((64,7),.5),cp.full((64,7),.5),trace=True)
        values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    assert values[1][1]['reason']==1 and values[1][1]['steps']==0
    assert not values[1][0].counters.get('energy_committed_steps',0)


def test_recovery_suffixes_reuse_one_bounded_node_storage(cuda):
    cp=cuda;values=[];supplied=tape(cp,11680)
    for cache in [False,True]:
        e=engine(cp,True);e.energy_node_cache=cache
        first=e.run_tape(*supplied,trace=True);e.w.t_ps=first['time_ps']
        pointer=e._energy_packet.node_storage.data.ptr if cache else None
        out=e.run_tape(*(a[:32] for a in supplied),trace=True)
        if cache:
            assert e._energy_packet.node_storage.data.ptr==pointer
            assert e._energy_packet.node_storage.nbytes<=e.energy_node_cache_max_bytes
        values.append(capture(e,out))
    assert_equal(values[0],values[1])


@pytest.mark.parametrize('length',[1,3,4,7,15,16,31,64])
def test_short_energy_suffixes_preserve_the_original_rows_and_clock(cuda,length):
    cp=cuda;supplied=tuple(a[:length] for a in tape(cp,11690))
    values=compare(cp,supplied)
    assert values[1][1]['steps']==length
    assert values[1][0].counters.get('energy_committed_steps',0)==(length if length>=4 else 0)


def test_last_verified_energy_sweep_can_end_exactly_at_native_handoff(cuda):
    from test_accelerated_ports_cuda import make_world
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly,POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    cp=cuda;values=[]
    for enabled in [False,True]:
        w=make_world(cp);w.c[1,2]=14.;w.xyz=w.y+w.c[:,None]
        w.clusters={i:Assembly.make_cluster(w,(i,)) for i in range(2)}
        e=ResidentClusterMC(w,POSE_CUDA,free_packets=True,packet_domains=True,
            energy_packets=enabled,energy_node_cache=True)
        e.run_tape(cp.zeros((1,2,6)),cp.full((1,2),.5),cp.full((1,2),.5),events=True)
        noise=cp.zeros((64,2,6));keys=cp.full((64,2),.5);uniform=cp.full((64,2),.5)
        noise[5,1]=cp.linalg.solve(e.engine.B[1],cp.asarray([0.,0.,-1.1,0.,0.,0.]))/np.sqrt(1.e-5)
        out=e.run_tape(noise,keys,uniform,trace=True)
        values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    assert values[0][1]['reason']==values[1][1]['reason']==1
    assert values[0][1]['steps']==values[1][1]['steps']==6
    assert values[1][0].counters.get('energy_committed_steps',0)==6
