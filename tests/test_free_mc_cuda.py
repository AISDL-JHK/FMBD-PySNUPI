"""Verified free packets must reproduce the original small-step MC path."""
import numpy as np
import pytest


@pytest.fixture
def cuda():
    cp=pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():pytest.skip('CUDA unavailable')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA unavailable')
    cp.cuda.Device(0).use()
    return cp


def make_engine(cp,case,enabled,padding=8.):
    from test_mc_packet_domains_cuda import make_engine as spatial_engine
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly
    e=spatial_engine(cp,'coupled' if case=='coupled' else 'buffer',True,padding=padding)
    w=e.w
    w.c[1]=cp.asarray([140.,0.,0.])
    if case in ('false_positive','false_positive_slow','cached_empty','cached_nonempty'):w.c[1]=cp.asarray([40.,0.,0.])
    if case=='false_positive_slow':
        w.model.Z_rigid=w.model.Z_rigid.clone()
        w.model.Z_rigid[3:,3:]*=100.
    if case in ('near_free','near_periodic','near_switch','near_nonzero_cache'):
        w.c[1]=cp.asarray([11.4 if case=='near_switch' else 9.5,0.,0.])
        w.model.Z_rigid=w.model.Z_rigid.clone();w.model.Z_rigid[3:,3:]*=100.
        if case=='near_periodic':w.c[1]+=cp.asarray([2500.,-2500.,0.])
    if case=='far':w.c[1]=cp.asarray([600.,600.,600.])
    if case=='periodic':w.c[1]+=cp.asarray([2500.,-2500.,0.]);w.c[2]+=cp.asarray([2.5e6,0.,0.])
    if case=='threshold':
        radius=w.clusters[0].radius
        w.c[1]=cp.asarray([2.*radius+7.+2.*109.9,0.,0.])
        w.c[2]=cp.asarray([900.,0.,0.])
    w.xyz=cp.einsum('nij,nkj->nki',w.R,w.y)+w.c[:,None]
    w.clusters={i:Assembly.make_cluster(w,(i,)) for i in range(w.n)}
    if case=='permuted':w.clusters={i:w.clusters[i] for i in [3,0,5,1,7,2,6,4]}
    e.free_packets=enabled
    if case in ('near_free','near_periodic','near_switch','near_nonzero_cache'):
        e.run_tape(cp.empty((0,8,6)),cp.empty((0,8)),cp.empty((0,8)),events=True)
        if case=='near_nonzero_cache':e.energies[0,1]=-123.
    if case in ('cached_empty','cached_nonempty'):
        e.layout();e.slots[0,1]=0;e.used[:]=1;e.counts[0]=int(case=='cached_nonempty')
        e.refs[0]=cp.r_[w.xyz[0].ravel(),(w.xyz[1]-cp.asarray([30.,0.,0.])).ravel()]
        e.lists[0,0]=0;e.energies[0,1]=123.
    return e


def compare(cp,case,tape,*,expect_commit,**options):
    from test_mc_packet_domains_cuda import capture,assert_equal
    values=[]
    for enabled in [False,True]:
        e=make_engine(cp,case,enabled)
        out=e.run_tape(*tape,trace=True,**options)
        assert e.w.t_ps==0. # The owner, not run_tape, advances global time.
        values.append((e,out,capture(e,out)))
    for key in ['reason','steps','time_ps','attempts','accepted','buffer','gap','minimum_binding','protection_radius']:
        assert values[0][1][key]==values[1][1][key],key
    assert_equal(values[0][2],values[1][2])
    assert bool(values[1][0].counters.get('free_committed_steps',0))==expect_commit
    return values


@pytest.mark.parametrize('case',['free','periodic','coupled','permuted','false_positive','cached_empty','false_positive_slow','near_free','near_periodic'])
@pytest.mark.parametrize('fixed_h',[0.,1.e-5,3.142e-5])
def test_free_paths_preserve_every_pose_and_cache(cuda,case,fixed_h):
    cp=cuda;rng=cp.random.RandomState(6831)
    tape=(rng.standard_normal((64,8,6)),rng.random_sample((64,8)),rng.random_sample((64,8)))
    # The deliberately very fast rotational toy model loses AABB separation
    # during 64 ns. That uncertain path must fall back, not force acceptance.
    commit=not(fixed_h==0. and case in ('false_positive','cached_empty'))
    compare(cp,case,tape,expect_commit=commit,fixed_h=fixed_h,events=fixed_h==0.)


@pytest.mark.parametrize('key,value',[('end_ps',235.),('end_ps',23_500.),('output_at',230.),('output_at',23_500.)])
def test_partial_ends_and_unclipped_output_steps_match(cuda,key,value):
    cp=cuda;rng=cp.random.RandomState(7242)
    tape=(rng.standard_normal((64,8,6)),rng.random_sample((64,8)),rng.random_sample((64,8)))
    compare(cp,'free',tape,expect_commit=True,**{key:value})


def test_fpt_opportunity_at_initial_state_discards_prediction(cuda):
    cp=cuda;rng=cp.random.RandomState(8962)
    tape=(rng.standard_normal((64,8,6)),rng.random_sample((64,8)),rng.random_sample((64,8)))
    values=compare(cp,'far',tape,expect_commit=False)
    assert values[1][1]['reason']==2 and values[1][1]['steps']==0
    assert values[1][0].counters['free_discarded_predictions']==1


def test_fpt_threshold_crossing_in_middle_does_not_get_skipped(cuda):
    cp=cuda;e=make_engine(cp,'threshold',False);e.layout()
    noise=cp.zeros((64,8,6));keys=cp.full((64,8),.5);uniform=cp.full((64,8),.5)
    noise[0,1]=cp.linalg.solve(e.engine.B[1],cp.asarray([1.,0.,0.,0.,0.,0.]))/np.sqrt(.001)
    values=compare(cp,'threshold',(noise,keys,uniform),expect_commit=False)
    assert values[1][1]['steps']==1 and values[1][1]['reason']==2


def test_domain_escape_reuses_the_same_interacting_proposal(cuda):
    cp=cuda;e=make_engine(cp,'free',False);e.layout()
    rng=cp.random.RandomState(9224)
    noise=rng.standard_normal((64,8,6));keys=rng.random_sample((64,8));uniform=rng.random_sample((64,8))
    noise[3,1]=cp.linalg.solve(e.engine.B[1],cp.asarray([-136.,0.,0.,0.,0.,0.]))/np.sqrt(.001)
    values=compare(cp,'free',(noise,keys,uniform),expect_commit=False)
    assert values[1][0].counters['free_discarded_predictions']==1


def test_rng_draws_are_unchanged_for_free_and_fallback_packets(cuda):
    cp=cuda
    from test_mc_packet_domains_cuda import capture,assert_equal
    for case in ['free','far']:
        values=[]
        for enabled in [False,True]:
            e=make_engine(cp,case,enabled);e.w.rng=cp.random.RandomState(9323)
            out=e.advance(steps=64)
            out['trace']=cp.empty((0,))
            values.append((capture(e,out),e.w.rng.standard_normal(256).get()))
        assert_equal(values[0][0],values[1][0])
        np.testing.assert_array_equal(values[0][1],values[1][1])


def test_a_nonempty_current_verlet_list_requires_original_screening(cuda):
    cp=cuda;rng=cp.random.RandomState(9832)
    tape=(rng.standard_normal((64,8,6)),rng.random_sample((64,8)),rng.random_sample((64,8)))
    values=compare(cp,'cached_nonempty',tape,expect_commit=False)
    assert values[1][0].counters['free_discarded_predictions']==1


def test_changing_adaptive_interval_discards_the_constant_interval_prediction(cuda):
    cp=cuda;e=make_engine(cp,'near_switch',False);e.layout()
    noise=cp.zeros((64,8,6));keys=cp.full((64,8),.5);uniform=cp.full((64,8),.5)
    noise[0,1]=cp.linalg.solve(e.engine.B[1],cp.asarray([1.,0.,0.,0.,0.,0.]))/np.sqrt(1.e-5)
    values=compare(cp,'near_switch',(noise,keys,uniform),expect_commit=False)
    assert values[1][1]['buffer']>0


def test_any_verlet_reference_change_uses_original_same_tape_fallback(cuda):
    cp=cuda;e=make_engine(cp,'near_free',False);e.layout()
    noise=cp.zeros((64,8,6));keys=cp.full((64,8),.5);uniform=cp.full((64,8),.5)
    noise[5,1]=cp.linalg.solve(e.engine.B[1],cp.asarray([0.,2.1,0.,0.,0.,0.]))/np.sqrt(1.e-5)
    values=compare(cp,'near_free',(noise,keys,uniform),expect_commit=False)
    assert values[1][0].counters['free_discarded_predictions']==1


def test_nonzero_cached_energy_cannot_be_silently_replaced_by_a_free_move(cuda):
    cp=cuda;rng=cp.random.RandomState(9921)
    tape=(rng.standard_normal((64,8,6)),rng.random_sample((64,8)),rng.random_sample((64,8)))
    values=compare(cp,'near_nonzero_cache',tape,expect_commit=False)
    assert values[1][0].counters['free_discarded_predictions']==1


def test_long_packet_sequence_preserves_every_initialized_cache_bit(cuda):
    cp=cuda
    from test_mc_packet_domains_cuda import capture,assert_equal
    rng=cp.random.RandomState(9933)
    tape=(rng.standard_normal((1024,8,6)),rng.random_sample((1024,8)),rng.random_sample((1024,8)))
    engines=[make_engine(cp,'near_free',enabled) for enabled in [False,True]]
    for at in range(0,1024,64):
        values=[]
        for e in engines:
            out=e.run_tape(*(x[at:at+64] for x in tape),events=True,trace=True)
            e.w.t_ps=out['time_ps']
            values.append((out,capture(e,out)))
        for key in ['steps','time_ps','attempts','accepted','buffer','reason']:
            assert values[0][0][key]==values[1][0][key],key
        assert_equal(values[0][1],values[1][1])
    assert engines[1].counters['free_committed_steps']>0


def test_near_zero_energy_partial_final_step_keeps_the_original_clock(cuda):
    cp=cuda;rng=cp.random.RandomState(9963)
    tape=(rng.standard_normal((64,8,6)),rng.random_sample((64,8)),rng.random_sample((64,8)))
    compare(cp,'near_free',tape,expect_commit=True,end_ps=235.)


def aggregate_engine(cp,enabled,*,permuted=False,whole=False):
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly
    e=make_engine(cp,'free',enabled);w=e.w
    w.c[1]=cp.asarray([0.,0.,100.34]);w.c[2]=cp.asarray([140.,0.,0.])
    w.xyz=cp.einsum('nij,nkj->nki',w.R,w.y)+w.c[:,None]
    w.bonds={(0,'R',1,'L')};w.occupied={(0,'R'),(1,'L')}
    members=[tuple(range(8))] if whole else [(0,1)]+[(i,) for i in range(2,8)]
    w.clusters={m[0]:Assembly.make_cluster(w,m) for m in members}
    if permuted:w.clusters={i:w.clusters[i] for i in [3,0,5,7,2,6,4]}
    return e


@pytest.mark.parametrize('permuted',[False,True])
@pytest.mark.parametrize('events',[False,True])
def test_heterogeneous_rigid_clusters_keep_body_and_cluster_mappings(cuda,permuted,events):
    cp=cuda
    from test_mc_packet_domains_cuda import capture,assert_equal
    rng=cp.random.RandomState(9981)
    tape=(rng.standard_normal((64,7,6)),rng.random_sample((64,7)),rng.random_sample((64,7)))
    values=[]
    for enabled in [False,True]:
        e=aggregate_engine(cp,enabled,permuted=permuted)
        out=e.run_tape(*tape,trace=True,fixed_h=0. if events else 1.e-5,events=events)
        values.append((e,out,capture(e,out)))
    for key in ['reason','steps','time_ps','attempts','accepted','buffer','gap','minimum_binding','protection_radius']:
        assert values[0][1][key]==values[1][1][key],key
    assert_equal(values[0][2],values[1][2])
    assert values[1][0].counters['free_committed_steps']>0


@pytest.mark.parametrize('events',[False,True])
def test_one_rigid_cluster_retains_original_fpt_semantics(cuda,events):
    cp=cuda
    from test_mc_packet_domains_cuda import capture,assert_equal
    rng=cp.random.RandomState(9987)
    tape=(rng.standard_normal((64,1,6)),rng.random_sample((64,1)),rng.random_sample((64,1)))
    values=[]
    for enabled in [False,True]:
        e=aggregate_engine(cp,enabled,whole=True)
        out=e.run_tape(*tape,trace=True,fixed_h=0. if events else 1.e-5,events=events)
        values.append((e,out,capture(e,out)))
    for key in ['reason','steps','time_ps','attempts','accepted']:assert values[0][1][key]==values[1][1][key],key
    assert_equal(values[0][2],values[1][2])
    assert bool(values[1][0].counters.get('free_committed_steps',0))==(not events)


def test_internal_free_port_handoff_is_not_skipped_in_a_rigid_cluster(cuda):
    cp=cuda
    from test_mc_packet_domains_cuda import capture,assert_equal
    rng=cp.random.RandomState(9991)
    tape=(rng.standard_normal((64,7,6)),rng.random_sample((64,7)),rng.random_sample((64,7)))
    values=[]
    for enabled in [False,True]:
        e=aggregate_engine(cp,enabled);e.w.cfg['handoff_nm']=5000.
        out=e.run_tape(*tape,trace=True)
        values.append((e,out,capture(e,out)))
    assert values[0][1]['reason']==values[1][1]['reason']==1
    assert values[0][1]['steps']==values[1][1]['steps']==0
    assert_equal(values[0][2],values[1][2])
    assert not values[1][0].counters.get('free_committed_steps',0)
