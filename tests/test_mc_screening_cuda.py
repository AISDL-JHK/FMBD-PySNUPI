"""Exact ordered compaction and conservative FPT witness certificates."""
import numpy as np
import pytest
import torch


@pytest.fixture
def cuda():
    cp = pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return cp


def test_compaction_preserves_pair_order_for_all_workspaces(cuda):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import CUDA
    kernel = cp.RawKernel(POSE_CUDA+CUDA.split('struct RC')[0]+r'''
    extern "C" __global__ void compact_probe(const int* flags,int* out,int* count,int n){
      int value=rcompact(flags,out,n);if(threadIdx.x==0)*count=value;
    }''', 'compact_probe', options=('--std=c++11', '--fmad=false'))
    rng = np.random.default_rng(29)
    for size in [0, 1, 4, 63, 64, 255, 256, 257, 4096, 8836, 16384]:
        for density in [0., .001, .2, 1.]:
            flags = (rng.random(size) < density).astype(np.int32)
            expected = np.flatnonzero(flags)
            out, count = cp.empty(size, dtype=cp.int32), cp.empty(1, dtype=cp.int32)
            kernel((1,), (256,), (cp.asarray(flags), out, count, np.int32(size)))
            assert int(count.get()[0]) == len(expected)
            np.testing.assert_array_equal(out[:len(expected)].get(), expected)


def _world(cp, case):
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly, PairEnergy
    from test_accelerated_ports_cuda import make_world
    w = make_world(cp)
    n = 8
    w.n, w.box = n, 100_000.
    w.c = cp.asarray(np.arange(n)[:, None]*np.array([3000., 1000., 0.]))
    w.R = cp.repeat(cp.eye(3)[None], n, axis=0)
    if case == 'interacting':
        w.c[1] = cp.asarray([3.5, 0., 0.])
    elif case == 'periodic':
        w.c[1] = cp.asarray([3.5+w.box, -w.box, 0.])
    elif case == 'dimer':
        w.c[1] = cp.asarray([0., 0., 10.34])
        w.occupied = {(0, 'R'), (1, 'L')}
        w.bonds = {(0, 'R', 1, 'L')}
        # Eight MC clusters, including one heterogeneous rigid dimer.
        n += 1
        w.n = n
        w.c = cp.concatenate((w.c, cp.asarray([[24_000., 8000., 0.]])))
        w.R = cp.repeat(cp.eye(3)[None], n, axis=0)
    w.y = cp.repeat(cp.asarray(w.model.X)[None], n, axis=0)
    w.xyz = cp.einsum('nij,nkj->nki', w.R, w.y)+w.c[:, None]
    w.body_radii = cp.linalg.norm(w.y, axis=2).max(axis=1)
    w.energy = PairEnergy(w)
    groups = [(0, 1)]+[(i,) for i in range(2, n)] if case == 'dimer' else [(i,) for i in range(n)]
    w.clusters = {members[0]: Assembly.make_cluster(w, members) for members in groups}
    if case == 'threshold':
        # Start just inside the unchanged 110 nm gate; a supplied first
        # proposal expands the witness, so the next full scan must stop.
        separation = w.clusters[0].radius+w.clusters[1].radius+7.+2.*109.9
        w.c[1] = cp.asarray([separation, 0., 0.])
        w.xyz[1] = w.y[1]+w.c[1]
        w.clusters[1] = Assembly.make_cluster(w, (1,))
    return w


@pytest.mark.parametrize('case', ['interacting', 'periodic', 'dimer', 'threshold'])
@pytest.mark.parametrize('boundary', ['packet', 'output', 'end'])
def test_fpt_witness_preserves_all_poses_clocks_and_exit_diagnostics(cuda, case, boundary):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    nstep, g = 12, 8
    rng = cp.random.RandomState(3929)
    tape = [rng.standard_normal((nstep, g, 6)), rng.random_sample((nstep, g)),
            rng.random_sample((nstep, g))]
    if case == 'threshold':
        w = _world(cp, case)
        e = ResidentClusterMC(w, POSE_CUDA)
        e.layout()
        tape[0][:] = 0.
        # Specify one exactly known outward displacement in the monomer's
        # original full six-dimensional diffusion basis, no isotropization.
        tape[0][0, 1] = cp.linalg.solve(e.engine.B[1], cp.asarray([1., 0., 0., 0., 0., 0.]))/np.sqrt(.001)
    args = dict(trace=True)
    if boundary == 'output':
        args['output_at'] = 45.
    elif boundary == 'end':
        args['end_ps'] = 45.
    results = []
    for enabled in [False, True]:
        w = _world(cp, case)
        engine = ResidentClusterMC(w, POSE_CUDA, fpt_witness=enabled,
                                   displacement_bounds=enabled)
        out = engine.run_tape(*tape, **args)
        results.append((w.c.get(), w.R.get(), w.xyz.get(), out))
    for k in range(3):
        np.testing.assert_array_equal(results[0][k], results[1][k])
    for key in ['reason', 'steps', 'time_ps', 'attempts', 'accepted', 'gap',
                'minimum_binding', 'protection_radius']:
        assert results[0][3][key] == results[1][3][key], key
    np.testing.assert_array_equal(results[0][3]['trace'].get(), results[1][3]['trace'].get())
    if case == 'threshold' and boundary == 'packet':
        assert results[1][3]['reason'] == 2
        assert results[1][3]['steps'] == 1


@pytest.mark.parametrize('trial', [False, True])
@pytest.mark.parametrize('certificate',['proposal','verlet'])
def test_displacement_envelope_encloses_every_node_with_periodic_shifts(cuda, trial, certificate):
    cp = cuda
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import CUDA
    from scipy.spatial.transform import Rotation
    code = POSE_CUDA+'\n#define HP 1\n#define BP 2\n#define USE_GEOMETRY_BOUNDS 1\n#define USE_VERLET_GUARD 1\n'
    code += CUDA.split('extern "C" __global__ void cluster_packet')[0]
    code += r'''
    extern "C" __global__ void bound_probe(
        const int* group,const double* box,const double* C,const double* R,
        const double* nc,const double* nr,const double* x,const double* radius,
        const double* image,const double* oldimage,double* bound,double* actual,
        int n,int m,int trial,int guard){
      int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
      RC z={};z.group=group;z.local_boxes=box;z.C=(double*)C;z.R=(double*)R;
      z.c=(double*)C;z.bounds=(double*)radius;
      z.nextC=nc;z.nextR=nr;
      double saved[12];for(int q=0;q<3;++q)saved[q]=C[3*i+q];
      for(int q=0;q<9;++q)saved[3+q]=R[9*i+q];
      bound[i]=guard?rguard_motion(z,i,trial,saved,image+3*i,oldimage+3*i):
                     rmove_bound(z,i,trial,nc,nr,image+3*i,oldimage+3*i);
      double maximum=0.;
      for(int node=0;node<m;++node){const double* y=x+3*(i*m+node);double sq=0.;
        for(int q=0;q<3;++q){
          double old=R[9*i+3*q]*y[0]+R[9*i+3*q+1]*y[1]+R[9*i+3*q+2]*y[2]+C[3*i+q];
          double next=old;
          if(trial&&group[i]>=0)next=nr[9*i+3*q]*y[0]+nr[9*i+3*q+1]*y[1]+nr[9*i+3*q+2]*y[2]+nc[3*i+q];
          double d=next+image[3*i+q]-old-oldimage[3*i+q];sq+=d*d;
        }maximum=fmax(maximum,sqrt(sq));}
      actual[i]=maximum;
    }'''
    probe = cp.RawKernel(code, 'bound_probe', options=('--std=c++11', '--fmad=false'))
    rng = np.random.default_rng(3294)
    n, m = 2048, 64
    x = rng.uniform(-100., 100., (n, m, 3))*10.**rng.uniform(-6., 6., (n, 1, 1))
    lo, hi = x.min(axis=1), x.max(axis=1)
    boxes = np.c_[(lo+hi)*.5, (hi-lo)*.5]
    C = rng.uniform(-1., 1., (n, 3))*10.**rng.uniform(-6., 14., (n, 1))
    R = Rotation.random(n, random_state=rng).as_matrix()
    if certificate=='verlet':R[::8]+=rng.normal(size=R[::8].shape)*1.e-8
    nc = C+rng.normal(size=C.shape)*10.**rng.uniform(-10., 3., (n, 1))
    nr = R@Rotation.from_rotvec(rng.normal(size=(n, 3))*10.**rng.uniform(-12., 0., (n, 1))).as_matrix()
    oldimage = rng.integers(-10, 11, (n, 3))*2500.
    image = oldimage+rng.integers(-1, 2, (n, 3))*2500.
    group = np.arange(n, dtype=np.int32)
    if certificate=='proposal':group[::4] = -1
    radius = np.linalg.norm(x, axis=2).max(axis=1)
    inputs = [cp.asarray(a) for a in (group, boxes, C, R, nc, nr, x, radius, image, oldimage)]
    bound, actual = cp.empty(n), cp.empty(n)
    probe(((n+127)//128,), (128,), (*inputs, bound, actual, np.int32(n), np.int32(m), np.int32(trial),np.int32(certificate=='verlet')))
    bound, actual = bound.get(), actual.get()
    assert np.isfinite(bound).all() and np.isfinite(actual).all()
    assert (bound >= actual).all(), np.max(actual-bound)
