"""A rigid-motion certificate may skip only an original-valid Verlet check."""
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


def make_engine(cp,case,enabled):
    from test_mc_geometry_cuda import _world
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA,Assembly
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    w=_world(cp,'interacting' if case=='interacting' else 'empty')
    if case!='interacting':
        w.c[1]=cp.asarray([9.5,0.,0.])
        if case=='periodic':w.c[1]+=cp.asarray([2500.,-2500.,0.])
        w.xyz=cp.einsum('nij,nkj->nki',w.R,w.y)+w.c[:,None]
        w.clusters={i:Assembly.make_cluster(w,(i,)) for i in range(2)}
    return ResidentClusterMC(w,POSE_CUDA,verlet_guard=enabled)


@pytest.mark.parametrize('case',['buffer','periodic','interacting'])
@pytest.mark.parametrize('events',[False,True])
def test_guard_preserves_every_pose_and_original_list_cache(cuda,case,events):
    cp=cuda
    rng=np.random.default_rng(2215)
    host=(rng.standard_normal((128,2,6)),rng.random((128,2)),rng.random((128,2)))
    tape=tuple(cp.asarray(x) for x in host)
    values=[]
    for enabled in [False,True]:
        e=make_engine(cp,case,enabled)
        out=e.run_tape(*tape,fixed_h=1.e-5,events=events,trace=True)
        used=int(e.used.get()[0]);counts=e.counts[:used].get()
        values.append((e,out,dict(c=e.w.c.get(),R=e.w.R.get(),xyz=e.w.xyz.get(),
            trace=out['trace'].get(),slots=e.slots.get(),counts=counts,refs=e.refs[:used].get(),
            energies=e.energies.get(),lists=[e.lists[i,:int(n)].get() for i,n in enumerate(counts)])))
    for key in ['reason','steps','time_ps','attempts','accepted','buffer','gap',
                'minimum_binding','protection_radius','trial_cell_rebuilds','trial_dense_rebuilds']:
        assert values[0][1][key]==values[1][1][key],key
    for key in values[0][2]:
        if key=='lists':
            for a,b in zip(values[0][2][key],values[1][2][key]):np.testing.assert_array_equal(a,b)
        else:np.testing.assert_array_equal(values[0][2][key],values[1][2][key],err_msg=key)
    if not events or values[1][1]['steps']>0:
        assert values[1][1]['verlet_guard_skips']>0


def test_external_reference_updates_cannot_reuse_a_launch_certificate(cuda):
    cp=cuda
    rng=cp.random.RandomState(811)
    tape=(rng.standard_normal((32,2,6)),rng.random_sample((32,2)),rng.random_sample((32,2)))
    values=[]
    for enabled in [False,True]:
        e=make_engine(cp,'buffer',enabled)
        warm=e.run_tape(*tape,fixed_h=1.e-5,events=False)
        e.w.t_ps=warm['time_ps']
        # Simulate a replacement reference between packets. The first check
        # after any external rebuild must not use the old certificate.
        e.refs[0]+=1.25
        out=e.run_tape(*tape,fixed_h=1.e-5,events=False,trace=True)
        values.append((e.w.xyz.get(),out['trace'].get(),out['accepted']))
    for a,b in zip(*values):np.testing.assert_array_equal(a,b)
