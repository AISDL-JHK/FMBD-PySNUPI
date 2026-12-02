"""Exact single-chain speculative slices, optional two-device CUDA checks."""
import numpy as np
import pytest
import torch


@pytest.fixture
def cuda_pair():
    cp = pytest.importorskip('cupy')
    if not torch.cuda.is_available() or cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip('Two CUDA devices required')
    torch.set_num_threads(1)
    yield cp
    cp.cuda.Device(0).use()
    torch.cuda.set_device(0)


def world(cp, device, case):
    from test_accelerated_ports_cuda import make_world
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    with cp.cuda.Device(device):
        torch.cuda.set_device(device)
        w = make_world(cp)
        w.device = device
        if case == 'far':
            w.c[1] = cp.asarray([80., 0., 0.])
        elif case == 'fpt':
            w.c[1] = cp.asarray([400., 0., 0.])
        elif case == 'buffer':
            w.c[1] = cp.asarray([0., 0., 16.5])
        elif case == 'periodic':
            w.c[1] = cp.asarray([2500., -2500., 16.5])
        elif case == 'interacting':
            w.c[1] = cp.asarray([0., 0., 13.5])
        elif case == 'handoff':
            w.c[1] = cp.asarray([0., 0., 10.34])
        else:
            raise ValueError(case)
        w.xyz[:] = w.y+w.c[:, None]
        w.clusters = {i: Assembly.make_cluster(w, (i,)) for i in range(w.n)}
        engine = ResidentClusterMC(w, POSE_CUDA)
        engine.layout()
        return engine


@pytest.mark.parametrize('case', ['far', 'buffer', 'periodic', 'interacting', 'handoff', 'fpt'])
@pytest.mark.parametrize('chunk', [1, 8, 16])
def test_prefetch_preserves_every_pose_clock_and_metropolis_result(cuda_pair, case, chunk):
    cp = cuda_pair
    from FMBD.assembly.backends.cupy_legacy.mc_prefetch import PrefetchedClusterMC
    rng = np.random.default_rng(9812)
    host = (rng.standard_normal((32, 2, 6)), rng.random((32, 2)), rng.random((32, 2)))
    if case in ['far', 'buffer', 'periodic']:
        host[0][:] *= .02
    reference, root, remote = (world(cp, d, case) for d in [0, 0, 1])
    cp.cuda.Device(0).use()
    torch.cuda.set_device(0)
    tape = tuple(cp.asarray(x) for x in host)
    options = dict(fixed_h=1.e-5 if case == 'interacting' else 0.,
                   events=case != 'interacting', trace=True)
    # Populate the energy cache identically before testing useful overlap.
    # Cold NaN->zero cache transitions must reject speculation, too.
    for e in [reference, root]:
        warm = e.run_tape(*(x[:4] for x in tape), **options)
        e.w.t_ps = warm['time_ps']
    expected = reference.run_tape(*tape, **options)
    wrapper = PrefetchedClusterMC([root, remote], chunk_steps=chunk)
    try:
        actual = wrapper.run_tape(*tape, **options)
    finally:
        wrapper.close()
    for key in ['reason', 'steps', 'time_ps', 'attempts', 'accepted', 'buffer',
                'gap', 'minimum_binding', 'protection_radius']:
        assert actual[key] == expected[key], (key, wrapper.counters)
    np.testing.assert_array_equal(actual['trace'].get(), expected['trace'].get())
    for name in ['c', 'R', 'xyz']:
        np.testing.assert_array_equal(getattr(root.w, name).get(), getattr(reference.w, name).get())
    if case in ['far', 'buffer', 'periodic']:
        assert wrapper.counters['committed_steps'] > 0, wrapper.counters


@pytest.mark.parametrize('options', [dict(end_ps=35.), dict(output_at=25.),
                                     dict(end_ps=0.), dict(output_at=0.)])
def test_prefetch_preserves_physical_end_and_output_gates(cuda_pair, options):
    cp = cuda_pair
    from FMBD.assembly.backends.cupy_legacy.mc_prefetch import PrefetchedClusterMC
    engines = [world(cp, d, 'buffer') for d in [0, 0, 1]]
    cp.cuda.Device(0).use()
    tape = (cp.zeros((16, 2, 6)), cp.zeros((16, 2)), cp.full((16, 2), .5))
    expected = engines[0].run_tape(*tape, trace=True, **options)
    wrapper = PrefetchedClusterMC(engines[1:], chunk_steps=2)
    try:
        actual = wrapper.run_tape(*tape, trace=True, **options)
    finally:
        wrapper.close()
    for key in ['reason', 'steps', 'time_ps', 'attempts', 'accepted', 'buffer']:
        assert actual[key] == expected[key]
    np.testing.assert_array_equal(actual['trace'].get(), expected['trace'].get())


def test_persistent_cache_changes_are_not_ignored(cuda_pair):
    cp = cuda_pair
    from FMBD.assembly.backends.cupy_legacy.mc_prefetch import _Cache
    e = world(cp, 0, 'buffer')
    e.run_tape(cp.zeros((0, 2, 6)), cp.zeros((0, 2)), cp.zeros((0, 2)))
    snapshot = _Cache.capture(e)
    assert snapshot.used > 0 and snapshot.unchanged(e)
    e.refs[0, 0] += 1.e-12
    assert not snapshot.unchanged(e)
    snapshot.host().restore(e)
    assert snapshot.unchanged(e)
    e.lists[0, 0] += 1
    assert not snapshot.unchanged(e)


def test_invalid_remote_physics_is_rejected(cuda_pair):
    cp = cuda_pair
    from FMBD.assembly.backends.cupy_legacy.mc_prefetch import PrefetchedClusterMC
    root, remote = world(cp, 0, 'far'), world(cp, 1, 'far')
    with cp.cuda.Device(1):
        remote.engine.B[0, 0, 0] *= 1.01
    with pytest.raises(ValueError, match='identical static physics'):
        wrapper = PrefetchedClusterMC([root, remote])
        wrapper.close()


def test_rigid_mirror_factory_and_original_packet_rng_draws(cuda_pair):
    cp = cuda_pair
    from FMBD.assembly.backends.cupy_legacy.mc_prefetch import PrefetchedClusterMC
    reference, root = world(cp, 0, 'far'), world(cp, 0, 'far')
    reference.w.rng = cp.random.RandomState(3123)
    root.w.rng = cp.random.RandomState(3123)
    wrapper = PrefetchedClusterMC.from_engine(root, [0, 1], chunk_steps=8)
    try:
        for _ in range(3):
            expected = reference.advance(steps=32)
            actual = wrapper.advance(steps=32)
            for key in ['reason', 'steps', 'time_ps', 'attempts', 'accepted']:
                assert expected[key] == actual[key]
            reference.w.t_ps = expected['time_ps']
            root.w.t_ps = actual['time_ps']
            np.testing.assert_array_equal(root.engine.C.get(), reference.engine.C.get())
            np.testing.assert_array_equal(root.engine.R.get(), reference.engine.R.get())
        np.testing.assert_array_equal(root.w.rng.random_sample(100).get(),
                                      reference.w.rng.random_sample(100).get())
        assert wrapper.counters['cache_reuses'] > 0
    finally:
        wrapper.close()


def test_real_cache_change_discards_speculation_and_reuses_noise(cuda_pair):
    cp = cuda_pair
    from FMBD.assembly.backends.cupy_legacy.mc_prefetch import PrefetchedClusterMC
    engines = [world(cp, d, 'buffer') for d in [0, 0, 1]]
    cp.cuda.Device(0).use()
    rng = np.random.default_rng(9812)
    tape = tuple(cp.asarray(x) for x in (rng.standard_normal((32, 2, 6)),
                                        rng.random((32, 2)), rng.random((32, 2))))
    for e in engines[:2]:
        warm = e.run_tape(*(x[:4] for x in tape))
        e.w.t_ps = warm['time_ps']
    expected = engines[0].run_tape(*tape, trace=True)
    wrapper = PrefetchedClusterMC(engines[1:], chunk_steps=8)
    try:
        actual = wrapper.run_tape(*tape, trace=True)
        assert wrapper.counters['cache_mismatches'] > 0
        assert wrapper.counters['discarded_slices'] > 0
        np.testing.assert_array_equal(actual['trace'].get(), expected['trace'].get())
        np.testing.assert_array_equal(engines[1].w.xyz.get(), engines[0].w.xyz.get())
        assert actual['accepted'] == expected['accepted']
        assert actual['time_ps'] == expected['time_ps']
    finally:
        wrapper.close()


def test_assembly_packet_uses_two_devices_and_rebuilds_mirrors_on_topology_change(cuda_pair):
    from types import MethodType
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly
    cp = cuda_pair
    e = world(cp, 0, 'far')
    w = e.w
    w.rng = cp.random.RandomState(412)
    w._resident_cluster = e
    w.cfg.update(mc_prefetch_devices=[0, 1], mc_prefetch_chunk_steps=8, mc_packet_steps=32)
    w.stats = dict(mc_sweeps=0, mc_attempts=0, mc_accepted=0, buffer_sweeps=0)
    w.next_mc_output_ps = float('inf')
    w._record_mc_packet = MethodType(Assembly._record_mc_packet, w)
    events = []
    w.event = lambda name, **data: events.append((name, data))
    try:
        Assembly.advance_mc_packet(w, 1.e6)
        old = w._prefetched_cluster
        assert old.devices == [0, 1] and old.counters['committed_steps'] > 0
        w.occupied.add((0, 'R'))
        Assembly.advance_mc_packet(w, 1.e6)
        assert w._prefetched_cluster is not old
        assert len(events) == 2
        assert w.stats['mc_sweeps'] == 64 and w.t_ps == 64000.
    finally:
        if hasattr(w, '_prefetched_cluster'):
            w._prefetched_cluster.close()
