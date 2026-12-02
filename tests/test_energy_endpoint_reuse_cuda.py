"""Consecutive accepted endpoint reuse preserves the original energy tree."""
import numpy as np
import pytest

from test_free_mc_cuda import cuda
from test_energy_packets_cuda import engine,tape
from test_mc_packet_domains_cuda import capture,assert_equal


@pytest.mark.parametrize('case',['interacting','three_interacting'])
@pytest.mark.parametrize('cache',[False,True])
@pytest.mark.parametrize('events',[False,True])
def test_previous_trial_trial_is_exact_next_old_old(cuda,case,cache,events):
    cp=cuda;values=[];supplied=tape(cp,11811)
    for reuse in [False,True]:
        e=engine(cp,True,case);e.energy_endpoint_reuse=reuse;e.energy_node_cache=cache
        out=e.run_tape(*supplied,trace=True,events=events,fixed_h=0. if events else 1.e-5)
        assert e.counters['energy_committed_steps']==64
        values.append((e,out,capture(e,out)))
    assert_equal(values[0][2],values[1][2])
    a,b=[e._energy_packet.values.get() for e,_,_ in values]
    # This assertion directly validates the reuse identity, independently
    # of the resulting MH trajectory and canonical-cache comparison.
    np.testing.assert_array_equal(a[1:,:,0].view(np.uint64),a[:-1,:,3].view(np.uint64))
    np.testing.assert_array_equal(a[0,:,0].view(np.uint64),b[0,:,0].view(np.uint64))
    np.testing.assert_array_equal(a[:,:,1:].view(np.uint64),b[:,:,1:].view(np.uint64))
    assert np.isnan(b[1:,:,0]).all()


@pytest.mark.parametrize('case',['accepted','rejected','stale_cache','reference_rebuild'])
def test_recovery_keeps_all_original_pose_cache_and_clock_bits(cuda,case):
    cp=cuda;noise,keys,uniform=tape(cp,11821);values=[]
    if case=='rejected':uniform[:]=1.
    for reuse in [False,True]:
        e=engine(cp,True);e.energy_endpoint_reuse=reuse
        supplied=noise.copy()
        if case=='stale_cache':e.energies[0,1]=123.
        if case=='reference_rebuild':
            supplied[6,1]=cp.linalg.solve(e.engine.B[1],cp.asarray([0.,2.1,0.,0.,0.,0.]))/np.sqrt(1.e-5)
        out=e.run_tape(supplied,keys,uniform,trace=True)
        values.append((out,capture(e,out)))
    assert_equal(values[0][1],values[1][1])
    for key in ['reason','steps','time_ps','attempts','accepted','buffer','gap','minimum_binding','protection_radius']:
        assert values[0][0][key]==values[1][0][key]


def test_many_original_random_tapes_draw_no_extra_rows(cuda):
    cp=cuda;values=[]
    for reuse in [False,True]:
        e=engine(cp,True);e.energy_endpoint_reuse=reuse
        e.w.rng=cp.random.RandomState(11831)
        frames=[]
        for _ in range(8):
            out=e.advance(steps=64);e.w.t_ps=out['time_ps']
            out['trace']=cp.empty(0);frames.append(capture(e,out))
        values.append((frames,e.w.rng.standard_normal(256).get()))
    for a,b in zip(values[0][0],values[1][0]):assert_equal(a,b)
    np.testing.assert_array_equal(values[0][1],values[1][1])
