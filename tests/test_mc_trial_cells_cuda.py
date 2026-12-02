"""Exact in-flight trial neighbor discovery, including original lane order."""
import numpy as np
import pytest
import torch


@pytest.fixture
def cuda():
    cp = pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return cp


def _probe(cp):
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import CUDA
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    source = '#define HP 1\n#define BP 2\n#define USE_GEOMETRY_BOUNDS 1\n#define USE_VERLET_GUARD 1\n'+POSE_CUDA
    source += CUDA.split('extern "C" __global__ void cluster_packet')[0]
    source += r'''
    extern "C" __global__ void probe(const double* xa,const double* xb,const double* shift,
        int m,int capacity,int hash_size,int words,int* heads,int* ends,int* next,int* cells,
        unsigned int* bitmap,int* counts,int* list,double* refs,int* error,int* request,int* built){
      RC z={};z.m=m;z.L=capacity;z.hash_size=hash_size;z.bitmap_words=words;
      z.hash_heads=heads;z.hash_ends=ends;z.hash_next=next;z.hash_cells=cells;
      z.trial_bitmap=bitmap;z.counts=counts;z.error=error;z.request=request;
      if(threadIdx.x==0)*error=0;__syncthreads();
      bool ok=rbuild_cells(z,xa,xb,shift,0,list,refs);
      if(threadIdx.x==0)*built=ok;
    }'''
    return cp.RawKernel(source, 'probe', options=('--std=c++11', '--fmad=false'))


@pytest.mark.parametrize('case', ['random', 'periodic', 'boundary', 'collisions', 'dense', 'empty', 'overflow', 'unencodable'])
def test_trial_cell_builder_preserves_exact_membership_lane_order_and_references(cuda, case):
    cp = cuda
    rng = np.random.default_rng(6244)
    m = 129 if case in ['collisions', 'dense'] else 600
    xa, xb = rng.uniform(-45., 45., (2, m, 3))
    shift = np.zeros(3)
    if case == 'periodic':
        xb += np.array([2500., -2500., 0.])
        shift = np.array([-2500., 2500., 0.])
    elif case == 'boundary':
        xa[:12] = np.c_[np.arange(12)*10.5, np.zeros((12, 2))]
        xb[:12] = xa[:12]+[10.5, 0., 0.]
        xb[0, 0] = np.nextafter(10.5, 0.)
        xb[1, 0] = np.nextafter(21., np.inf)
        xa[12:15] = [[-10.5, 0., 0.], [0., -10.5, 0.], [0., 0., -10.5]]
        xb[12:15] = 0.
    elif case == 'dense':
        xa[:], xb[:] = 0., 0.
    elif case == 'empty':
        xb += 1000.
    elif case == 'unencodable':
        xa += 1.e15
        xb += 1.e15
    delta = (xb+shift)[None]-xa[:, None]
    square = (delta[..., 0]**2+delta[..., 1]**2)+delta[..., 2]**2
    pairs = np.flatnonzero(square.ravel() <= 110.25)
    expected = pairs[np.lexsort((pairs//256, pairs%256))]
    capacity = 1 if case == 'overflow' else len(expected)
    size = 1 if case == 'collisions' else 1 << (4*m-1).bit_length()
    words = ((m*m+255)//256+31)//32
    heads, ends = cp.empty(size, dtype=cp.int32), cp.empty(size, dtype=cp.int32)
    nxt, cells = cp.empty(m, dtype=cp.int32), cp.empty((m, 3), dtype=cp.int32)
    bitmap = cp.empty((words, 256), dtype=cp.uint32)
    counts, out = cp.full(1, -99, dtype=cp.int32), cp.full(max(1, capacity), -55, dtype=cp.int32)
    refs = cp.full(6*m, -123., dtype=cp.float64)
    error, request, built = cp.empty(1, dtype=cp.int32), cp.empty(3, dtype=cp.int32), cp.empty(1, dtype=cp.int32)
    _probe(cp)((1,), (256,), (cp.asarray(xa), cp.asarray(xb), cp.asarray(shift), np.int32(m),
        np.int32(capacity), np.int32(size), np.int32(words), heads, ends, nxt, cells,
        bitmap, counts, out, refs, error, request, built))
    if case == 'unencodable':
        assert int(built.get()[0]) == 0 and int(error.get()[0]) == 0
        np.testing.assert_array_equal(counts.get(), [-99])
        np.testing.assert_array_equal(refs.get(), np.full(6*m, -123.))
        return
    assert int(built.get()[0]) == 1
    if case == 'overflow':
        assert int(error.get()[0]) == 3 and int(request.get()[0]) == len(expected)
        # An overflow cannot publish a count for an unfilled replacement.
        np.testing.assert_array_equal(counts.get(), [-99])
        np.testing.assert_array_equal(out.get(), [-55])
        np.testing.assert_array_equal(refs.get(), np.full(6*m, -123.))
        return
    assert int(error.get()[0]) == 0 and int(counts.get()[0]) == len(expected)
    np.testing.assert_array_equal(out[:len(expected)].get(), expected)
    expected_refs = np.r_[xa.ravel(), (xb+shift).ravel()]
    np.testing.assert_array_equal(refs.get().view(np.uint64), expected_refs.view(np.uint64))


@pytest.mark.parametrize('overflow', [False, True])
@pytest.mark.parametrize('periodic', [False, True])
def test_trial_cells_and_overflow_preserve_full_noise_tape(cuda, overflow, periodic):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    from test_accelerated_ports_cuda import make_world
    values = []
    for enabled in [False, True]:
        w = make_world(cp)
        w.c[1] = cp.asarray([3.5, 0., 0.])
        if periodic:
            w.c[1] += cp.asarray([2500., -2500., 0.])
        w.xyz = w.y+w.c[:, None]
        w.clusters = {i: w.make_cluster((i,)) for i in range(w.n)}
        engine = ResidentClusterMC(w, POSE_CUDA, trial_cells=enabled)
        engine.layout()
        engine.slots[0, 1], engine.used[0] = 0, 1
        # A real past reference, not an inconsistent list/pose combination.
        past = -1.95 if overflow else 1.95
        w.c[0, 0] += past;w.xyz[0, :, 0] += past
        engine.neighbor_builder.rebuild(0, 1, 0)
        w.c[0, 0] -= past;w.xyz[0, :, 0] -= past
        old_count = int(engine.counts[0].get())
        if overflow:
            engine.lists = cp.ascontiguousarray(engine.lists[:, :old_count])
            engine.list_stride = old_count
        noise = cp.zeros((3, 2, 6))
        target = cp.asarray([.1 if overflow else -.1, 0., 0., 0., 0., 0.])
        noise[0, 0] = cp.linalg.solve(engine.engine.B[0], target)/np.sqrt(1.e-5)
        keys = cp.tile(cp.asarray([[.1, .9]]), (3, 1))
        uniform = cp.full((3, 2), .5)
        out = engine.run_tape(noise, keys, uniform, fixed_h=1.e-5, events=False, trace=True)
        assert out['steps'] == 3 and out['trial_list_rebuilds'] >= 1
        if enabled:
            assert out['trial_cell_rebuilds'] >= 1 and out['trial_dense_rebuilds'] == 0
        else:
            assert out['trial_dense_rebuilds'] >= 1
        if overflow:
            assert engine.counters.get('list_capacity_retries', 0) >= 1
        values.append((w.c.get(), w.R.get(), w.xyz.get(), out['trace'].get(),
                       out['reason'], out['time_ps'], out['attempts'], out['accepted']))
    for a, b in zip(*values):
        np.testing.assert_array_equal(a, b)
