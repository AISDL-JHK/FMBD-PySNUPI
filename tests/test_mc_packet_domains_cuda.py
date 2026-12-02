"""Spatial packet certificates preserve the original finite-step MC chain."""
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


def make_engine(cp,case,enabled,*,padding=8.,guard=False):
    from test_mc_geometry_cuda import _world
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly,PairEnergy,POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    w=_world(cp,'empty')
    n=8;w.n=n
    centers=np.array([[0.,0.,0.],[9.5,0.,0.],[600.,0.,0.],[0.,600.,0.],
                      [0.,0.,600.],[600.,600.,0.],[600.,0.,600.],[0.,600.,600.]])
    if case=='interacting':centers[1,0]=3.5
    if case=='three_interacting':centers[1,0]=3.5;centers[2]=[7.,0.,0.]
    if case=='far':centers[1]=[600.,600.,600.]
    if case=='periodic':centers[1]+=[2500.,-2500.,0.]
    w.c=cp.asarray(centers)
    w.R=cp.repeat(cp.eye(3)[None],n,axis=0)
    w.y=cp.repeat(w.y[:1],n,axis=0)
    w.xyz=cp.einsum('nij,nkj->nki',w.R,w.y)+w.c[:,None]
    w.body_radii=cp.linalg.norm(w.y,axis=2).max(axis=1)
    if case=='high_diffusion':
        # A coarse gap of 35 nm is NOT at the 1 ns saturation interval for
        # this high D. Pruning solely at 8.5 nm would change the trajectory.
        w.c[1]=cp.asarray([2.*float(w.body_radii[0].get())+35.,0.,0.])
        w.xyz=cp.einsum('nij,nkj->nki',w.R,w.y)+w.c[:,None]
    w.energy=PairEnergy(w)
    if case=='coupled':
        import torch
        L=np.diag([1.,1.3,.8,.5,1.2,1.5])+np.tril(np.full((6,6),.13),-1)
        w.model.Z_rigid=torch.as_tensor(L@L.T*1.e6,dtype=torch.float64)
    w.clusters={i:Assembly.make_cluster(w,(i,)) for i in range(n)}
    if case=='aggregate':
        w.clusters={0:Assembly.make_cluster(w,(0,1)),
                    **{i:w.clusters[i] for i in range(2,n)}}
        w.bonds={(0,'R',1,'L')};w.occupied={(0,'R'),(1,'L')}
    if case=='high_diffusion':
        for cl in w.clusters.values():cl.D*=1000.;cl.B*=np.sqrt(1000.)
    if case=='flexible':w.active={7}
    return ResidentClusterMC(w,POSE_CUDA,packet_domains=enabled,
        domain_padding_nm=padding,verlet_guard=guard)


def capture(e,out):
    used=int(e.used.get()[0]);counts=e.counts[:used].get()
    return dict(c=e.w.c.get(),R=e.w.R.get(),xyz=e.w.xyz.get(),trace=out['trace'].get(),
        slots=e.slots.get(),counts=counts,refs=e.refs[:used].get(),energies=e.energies.get(),
        lists=[e.lists[i,:int(n)].get() for i,n in enumerate(counts)])


def assert_equal(a,b):
    for key in a:
        if key=='lists':
            assert len(a[key])==len(b[key])
            for x,y in zip(a[key],b[key]):np.testing.assert_array_equal(x,y)
        else:
            np.testing.assert_array_equal(a[key],b[key],err_msg=key)
            if a[key].dtype==np.float64:
                np.testing.assert_array_equal(a[key].view(np.uint64),b[key].view(np.uint64),err_msg=key+' bits')


@pytest.mark.parametrize('case',['buffer','periodic','interacting','high_diffusion','far','flexible','coupled','aggregate'])
@pytest.mark.parametrize('events',[False,True])
def test_sparse_domains_match_every_pose_cache_and_endpoint(cuda,case,events):
    if events and case=='flexible':pytest.skip('Event screening excludes active FMBD')
    cp=cuda;rng=np.random.default_rng(6322);g=7 if case in ('flexible','aggregate') else 8
    host=(rng.standard_normal((64,g,6)),rng.random((64,g)),rng.random((64,g)))
    tape=tuple(cp.asarray(x) for x in host);values=[]
    for enabled in [False,True]:
        e=make_engine(cp,case,enabled)
        out=e.run_tape(*tape,fixed_h=0. if events else 1.e-5,events=events,trace=True)
        values.append((out,capture(e,out)))
    for key in ['reason','steps','time_ps','attempts','accepted','buffer','gap',
                'minimum_binding','protection_radius','trial_cell_rebuilds','trial_dense_rebuilds']:
        assert values[0][0][key]==values[1][0][key],key
    assert_equal(values[0][1],values[1][1])
    assert values[1][0]['domain_candidate_pairs']<8*7//2
    if events and values[1][0]['steps']:
        assert values[1][0]['domain_sparse_screens']>0


@pytest.mark.parametrize('padding',[0.,1.e-8,8.])
def test_domain_escape_does_not_reject_or_redraw_the_proposal(cuda,padding):
    cp=cuda;rng=np.random.default_rng(2366)
    noise=rng.standard_normal((12,8,6))
    # This initially distant sphere leaves its packet domain and approaches
    # a pair excluded from the sparse graph. The original MH must decide.
    noise[3,2,:3]=[-2.1e6,0.,0.]
    tape=tuple(cp.asarray(x) for x in (noise,rng.random((12,8)),rng.random((12,8))))
    values=[]
    for enabled in [False,True]:
        e=make_engine(cp,'buffer',enabled,padding=padding)
        out=e.run_tape(*tape,fixed_h=1.e-5,events=False,trace=True)
        values.append((out,capture(e,out)))
    assert values[1][0]['domain_fallbacks']>=1
    assert values[0][0]['accepted']==values[1][0]['accepted']
    assert_equal(values[0][1],values[1][1])


@pytest.mark.parametrize('option,value',[('end_ps',235.),('output_at',230.)])
def test_output_and_end_restore_exact_global_diagnostic_minimum(cuda,option,value):
    cp=cuda;rng=cp.random.RandomState(5643)
    tape=(rng.standard_normal((64,8,6)),rng.random_sample((64,8)),rng.random_sample((64,8)))
    values=[]
    for enabled in [False,True]:
        e=make_engine(cp,'buffer',enabled,guard=True)
        out=e.run_tape(*tape,fixed_h=1.e-5,events=True,trace=True,**{option:value})
        values.append((out,capture(e,out)))
    for key in ['reason','steps','time_ps','gap','minimum_binding','protection_radius']:
        assert values[0][0][key]==values[1][0][key],key
    assert_equal(values[0][1],values[1][1])


def test_neighbor_capacity_retries_preserve_the_original_tape(cuda):
    cp=cuda;rng=cp.random.RandomState(2014)
    tape=(rng.standard_normal((8,8,6)),rng.random_sample((8,8)),rng.random_sample((8,8)))
    values=[]
    for enabled in [False,True]:
        e=make_engine(cp,'three_interacting',enabled)
        e.layout();e.list_stride=1;e.allocate(1,preserve=False)
        out=e.run_tape(*tape,fixed_h=1.e-5,events=False,trace=True)
        assert e.counters['capacity_retries']>0
        assert e.counters['list_capacity_retries']>0
        values.append((out,capture(e,out)))
    for key in ['steps','time_ps','attempts','accepted']:assert values[0][0][key]==values[1][0][key]
    assert_equal(values[0][1],values[1][1])


def test_external_moves_get_fresh_domains_on_the_next_packet(cuda):
    cp=cuda;rng=cp.random.RandomState(7763)
    tape=(rng.standard_normal((8,8,6)),rng.random_sample((8,8)),rng.random_sample((8,8)))
    values=[]
    for enabled in [False,True]:
        e=make_engine(cp,'buffer',enabled)
        out=e.run_tape(*tape,fixed_h=1.e-5,events=False)
        e.w.t_ps=out['time_ps']
        displacement=cp.asarray([7.,0.,0.])-e.w.c[2]
        e.engine.C[2]+=displacement;e.w.c[2]+=displacement;e.w.xyz[2]+=displacement
        e.invalidate()
        out=e.run_tape(*tape,fixed_h=1.e-5,events=False,trace=True)
        values.append((out,capture(e,out)))
    assert values[0][0]['accepted']==values[1][0]['accepted']
    assert_equal(values[0][1],values[1][1])
