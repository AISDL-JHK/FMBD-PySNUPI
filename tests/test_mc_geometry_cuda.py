"""Conservative geometry/sparse-list regression checks, optional CUDA."""
from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch


@pytest.fixture
def cuda():
    cp = pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CuPy CUDA unavailable')
    return cp


@pytest.mark.parametrize('case', ['random', 'periodic', 'boundary', 'empty'])
def test_cell_neighbors_match_dense_pair_order_and_references(cuda, case):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.gpu_neighbor_list import CellNeighborBuilder
    m = 600
    rng = np.random.default_rng(829)
    xyz = rng.uniform(-35., 35., (2, m, 3))
    centers = np.zeros((2, 3))
    if case == 'periodic':
        xyz[1] += np.array([2500., -2500., 0.])
        centers[1] = [2500., -2500., 0.]
    elif case == 'boundary':
        xyz[0, :12] = np.c_[np.arange(12)*10.5, np.zeros((12, 2))]
        xyz[1, :12] = xyz[0, :12] + [10.5, 0., 0.]
        xyz[1, 0, 0] = np.nextafter(10.5, 0.)
        xyz[1, 1, 0] = np.nextafter(21., math.inf)
    elif case == 'empty':
        xyz[1] += 300.
        centers[1] += 300.
    w = SimpleNamespace(model=SimpleNamespace(n_node=m), box=2500.,
                        xyz=cp.asarray(xyz), c=cp.asarray(centers))
    backend = SimpleNamespace(w=w, counts=cp.empty(1, dtype=cp.int32),
        lists=cp.empty((1, m*m), dtype=cp.int32), refs=cp.empty((1, 6*m)))
    builder = CellNeighborBuilder(backend)
    builder.rebuild(0, 1, 0)
    shift = -w.box*cp.rint((w.c[1]-w.c[0])/w.box)
    xb = w.xyz[1]+shift
    square = cp.sum((w.xyz[0, :, None]-xb[None])**2, axis=2)
    expected = cp.flatnonzero(square.ravel() <= 110.25).astype(cp.int32)
    count = int(backend.counts[0].get())
    np.testing.assert_array_equal(backend.lists[0, :count].get(), expected.get())
    np.testing.assert_array_equal(backend.refs[0, :3*m].get(), xyz[0].ravel())
    np.testing.assert_array_equal(backend.refs[0, 3*m:].get(), xb.get().ravel())


def test_small_models_keep_existing_gpu_builder(cuda):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.gpu_neighbor_list import PreallocatedNeighborBuilder
    m = 882
    w = SimpleNamespace(model=SimpleNamespace(n_node=m), box=2500.,
        xyz=cp.zeros((2, m, 3)), c=cp.zeros((2, 3)))
    backend = SimpleNamespace(w=w, counts=cp.empty(1, dtype=cp.int32),
        lists=cp.empty((1, m*m), dtype=cp.int32), refs=cp.empty((1, 6*m)))
    builder = PreallocatedNeighborBuilder(backend)
    builder.rebuild(0, 1, 0)
    assert builder.cell_rebuilds == 0 and builder.gpu_rebuilds == 1
    assert int(backend.counts[0].get()) == m*m


@pytest.mark.parametrize('case', ['random', 'empty', 'wide_fallback'])
def test_routing_sparse_builder_matches_dense_including_order(cuda, case):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.gpu_neighbor_list import SparsePairBuilder
    xyz = np.random.default_rng(94).uniform(-80., 80., (2, 4096, 3))
    if case == 'empty':
        xyz[1] += 500.
    elif case == 'wide_fallback':
        xyz[1, 0, 0] = 3.e7
    xa, xb = cp.asarray(xyz[0]), cp.asarray(xyz[1])
    fast, reference = SparsePairBuilder(), SparsePairBuilder(use_cells=False)
    actual, expected = fast.build(xa, xb), reference.build(xa, xb)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a.get(), b.get())
    assert fast.cell_rebuilds == (case != 'wide_fallback')


def test_cell_builder_boundary_geometry_and_empty_input(cuda):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.gpu_neighbor_list import CellNeighborBuilder, SparsePairBuilder
    x = cp.asarray([[0., 0., 0.], [10.5, 0., 0.]])
    y = cp.asarray([[np.nextafter(10.5, 0.), 0., 0.], [np.nextafter(21., np.inf), 0., 0.]])
    pairs = CellNeighborBuilder().build(x, y)
    expected = cp.flatnonzero(cp.sum((x[:, None]-y[None])**2, axis=2).ravel() <= 110.25)
    np.testing.assert_array_equal(pairs.get(), expected.get())
    a, b = SparsePairBuilder().build(cp.empty((0, 3)), cp.empty((0, 3)))
    assert len(a) == len(b) == 0 and a.dtype == cp.int64


def _world(cp, case):
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly, PairEnergy
    from test_accelerated_ports_cuda import make_world
    w = make_world(cp)
    m = 768
    z = np.linspace(-50., 50., m)
    X = np.c_[np.cos(z)*1.5, np.sin(z)*1.5, z]
    w.model.X = torch.as_tensor(X, dtype=torch.float64, device='cuda')
    w.model.n_node = m
    w.c[:] = cp.asarray([[0., 0., 0.], [40., 0., 0.]])
    if case == 'periodic':
        w.c[1] += cp.asarray([2500., -2500., 0.])
    if case == 'interacting':
        w.c[1] = cp.asarray([3.5, 0., 0.])
    w.y = cp.repeat(cp.asarray(X)[None], 2, axis=0)
    w.xyz = cp.einsum('nij,nkj->nki', w.R, w.y)+w.c[:, None]
    w.body_radii = cp.linalg.norm(w.y, axis=2).max(axis=1)
    w.energy = PairEnergy(w)
    w.clusters = {i: Assembly.make_cluster(w, (i,)) for i in range(2)}
    return w


@pytest.mark.parametrize('case', ['empty', 'periodic', 'interacting'])
@pytest.mark.parametrize('events', [False, True])
def test_geometry_bounds_preserve_noise_tape_and_every_pose(cuda, case, events):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    rng = cp.random.RandomState(184)
    noise = rng.standard_normal((12, 2, 6))
    keys, uniform = rng.random_sample((12, 2)), rng.random_sample((12, 2))
    results = []
    for enabled in [False, True]:
        w = _world(cp, case)
        engine = ResidentClusterMC(w, POSE_CUDA, geometry_bounds=enabled,
                                   displacement_bounds=enabled)
        out = engine.run_tape(noise, keys, uniform, fixed_h=1.e-5,
                              events=events, trace=True)
        results.append((w.c.get(), w.R.get(), w.xyz.get(), out))
    for k in range(3):
        np.testing.assert_array_equal(results[0][k], results[1][k])
    for key in ['reason', 'steps', 'time_ps', 'attempts', 'accepted',
                'gap', 'minimum_binding', 'protection_radius']:
        assert results[0][3][key] == results[1][3][key], key
    np.testing.assert_array_equal(results[0][3]['trace'].get(), results[1][3]['trace'].get())


@pytest.mark.parametrize('case', ['empty', 'interacting'])
def test_geometry_bounds_with_flexible_body_outside_mc_layout(cuda, case):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    rng = cp.random.RandomState(195)
    tape = (rng.standard_normal((8, 1, 6)), rng.random_sample((8, 1)), rng.random_sample((8, 1)))
    values = []
    for enabled in [False, True]:
        w = _world(cp, case)
        w.active = {0}
        active_xyz = w.xyz[0].get().copy()
        engine = ResidentClusterMC(w, POSE_CUDA, geometry_bounds=enabled,
                                   displacement_bounds=enabled)
        out = engine.run_tape(*tape, fixed_h=1.e-5, events=False, trace=True)
        np.testing.assert_array_equal(w.xyz[0].get(), active_xyz)
        values.append((w.c.get(), w.R.get(), w.xyz.get(), out['trace'].get(), out['accepted']))
    for first, second in zip(*values):
        np.testing.assert_array_equal(first, second)
