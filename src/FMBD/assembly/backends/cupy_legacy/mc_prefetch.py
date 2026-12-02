"""Experimental exact single-trajectory MC prefetching (not a default backend).

Each device evaluates a different, consecutive slice of ONE supplied tape.
The remote slice starts at a free-move prediction. Its result is committed
only if both that starting pose/clock and the entire incoming persistent MC
cache are identical to the authoritative preceding result. Otherwise the
unused slice is recomputed by the original engine, without drawing again.

This deliberately conservative prototype tests whether useful overlap pays
for cache synchronization on machines without GPU peer access. It does not
claim a speedup and never substitutes a different Markov transition kernel.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import math
import time
from types import SimpleNamespace

import cupy as cp
import numpy as np


PREDICT_CUDA = r'''
extern "C" __global__ void predict_free(
 const double* initialC,const double* initialR,const double* B,
 const double* noise,double* poses,double* clocks,int G,int K,
 double gap,double diffusion,double fixed_h,double begin,double end){
 int g=blockIdx.x*blockDim.x+threadIdx.x;if(g>=G)return;
 double C[3],R[9];for(int q=0;q<3;++q)C[q]=initialC[3*g+q];
 for(int q=0;q<9;++q)R[q]=initialR[9*g+q];
 double clock=begin;
 double h0=fixed_h>0.?fixed_h:(gap<=8.5?1.e-5:fmin(.001,fmax(1.e-5,pow(.1*fmax(.05,gap-6.),2.)/(4.*diffusion))));
 for(int step=0;step<=K;++step){
  for(int q=0;q<3;++q)poses[(long long)step*12*G+3*g+q]=C[q];
  for(int q=0;q<9;++q)poses[(long long)step*12*G+3*G+9*g+q]=R[q];
  if(g==0)clocks[step]=clock;if(step==K)break;
  double h=fmin(h0,fmax(0.,(end-clock)/1.e6)),ee[6],half[9],full[9],u[3],nextR[9];
  for(int q=0;q<6;++q){ee[q]=0.;for(int j=0;j<6;++j)ee[q]+=B[36*g+6*q+j]*noise[(step*G+g)*6+j];ee[q]*=sqrt(h);}
  exponential(.5*ee[3],.5*ee[4],.5*ee[5],half);exponential(ee[3],ee[4],ee[5],full);
  for(int q=0;q<3;++q)u[q]=half[3*q]*ee[0]+half[3*q+1]*ee[1]+half[3*q+2]*ee[2];
  for(int q=0;q<3;++q){
   C[q]=C[q]+R[3*q]*u[0]+R[3*q+1]*u[1]+R[3*q+2]*u[2];
   for(int b=0;b<3;++b)nextR[3*q+b]=R[3*q]*full[b]+R[3*q+1]*full[3+b]+R[3*q+2]*full[6+b];
  }
  for(int q=0;q<9;++q)R[q]=nextR[q];clock+=h*1.e6;
 }
}
extern "C" __global__ void prefetch_bodies(const double* C,const double* R,
 const int* groups,const double* offsets,const double* orientations,
 double* c,double* br,int N){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;int g=groups[i];
 const double* r=R+9*g;const double* o=offsets+3*i;const double* t=orientations+9*i;
 for(int q=0;q<3;++q){c[3*i+q]=C[3*g+q]+r[3*q]*o[0]+r[3*q+1]*o[1]+r[3*q+2]*o[2];
  for(int b=0;b<3;++b)br[9*i+3*q+b]=r[3*q]*t[b]+r[3*q+1]*t[3+b]+r[3*q+2]*t[6+b];}
}
'''


@dataclass
class _Cache:
    """Only initialized, persistent entries; never compare unused allocation."""
    used: int
    slots: object
    counts: object
    lists: tuple
    refs: object
    energies: object

    @classmethod
    def capture(cls, engine):
        used = int(engine.used.get()[0])
        counts = engine.counts[:used].copy()
        lengths = cp.asnumpy(counts)
        return cls(used, engine.slots.copy(), counts,
                   tuple(engine.lists[i, :int(n)].copy() for i, n in enumerate(lengths)),
                   engine.refs[:used].copy(), engine.energies.copy())

    def host(self):
        return _Cache(self.used, cp.asnumpy(self.slots), cp.asnumpy(self.counts),
                      tuple(cp.asnumpy(x) for x in self.lists),
                      cp.asnumpy(self.refs), cp.asnumpy(self.energies))

    def unchanged(self, engine):
        if int(engine.used.get()[0]) != self.used:
            return False
        pairs = [(engine.slots, self.slots), (engine.counts[:self.used], self.counts),
                 (engine.refs[:self.used], self.refs), (engine.energies, self.energies)]
        pairs.extend((engine.lists[i, :len(x)], x) for i, x in enumerate(self.lists))
        # Compare bits, including signed zero and NaN payloads. Cache contents
        # can change timestep selection and energy summation, not just speed.
        checks = [cp.all(a.view(cp.uint8) == b.view(cp.uint8)) for a, b in pairs]
        return bool(cp.all(cp.stack(checks)).get())

    def restore(self, engine):
        if self.used > engine.capacity:
            engine.allocate(self.used, preserve=False)
        maximum = max((len(x) for x in self.lists), default=0)
        if maximum > engine.list_stride:
            engine.resize_lists(maximum)
        engine.slots.set(self.slots)
        engine.used.set(np.asarray([self.used], dtype=np.int32))
        engine.counts[:self.used].set(self.counts)
        engine.refs[:self.used].set(self.refs)
        engine.energies.set(self.energies)
        for i, values in enumerate(self.lists):
            engine.lists[i, :len(values)].set(values)


class PrefetchedClusterMC:
    """Opt-in research wrapper around 1..4 existing ResidentClusterMC engines.

    All engines must describe the same pure-MC world on distinct devices.
    Only engine[0] is authoritative. Others contain uncommitted future work,
    not independent simulations. The caller still owns the physical clock
    update, exactly as with ResidentClusterMC.run_tape.
    """
    def __init__(self, engines, *, chunk_steps=16):
        self.engines = tuple(engines)
        if not 1 <= len(self.engines) <= 4:
            raise ValueError('Provide 1..4 MC engines')
        devices = [int(e.w.device) for e in self.engines]
        if len(set(devices)) != len(devices):
            raise ValueError('Prefetch workers require distinct devices')
        if not 1 <= int(chunk_steps) <= 128:
            raise ValueError('chunk_steps must be in [1,128]')
        self.chunk_steps = int(chunk_steps)
        self.devices = devices
        self.streams, self.body_kernels = [], []
        self.counters = dict(waves=0, predicted_slices=0, committed_slices=0,
                             discarded_slices=0, cache_mismatches=0,
                             pose_mismatches=0, speculative_steps=0,
                             committed_steps=0, fallback_steps=0,
                             cache_uploads=0, cache_downloads=0, cache_reuses=0)
        self.execution_records = []
        self._synced_cache = None
        self._worker_synced = [False]*len(engines)
        for at, e in enumerate(engines):
            with cp.cuda.Device(e.w.device):
                if e.w.active or not e.layout():
                    raise ValueError('Prefetch requires a nonempty pure-MC layout')
                module = cp.RawModule(code=e.pose_cuda+PREDICT_CUDA,
                                      options=('--std=c++11', '--fmad=false'))
                self.body_kernels.append(module.get_function('prefetch_bodies'))
                if at == 0:
                    self.predict_kernel = module.get_function('predict_free')
                    self.streams.append(cp.cuda.get_current_stream())
                else:
                    self.streams.append(cp.cuda.Stream(non_blocking=True))
        self._verify_static_worlds()
        self.layout_signatures = tuple(e.signature for e in self.engines)
        self.pool = ThreadPoolExecutor(max_workers=len(engines))

    def _verify_static_worlds(self):
        def static(e):
            with cp.cuda.Device(e.w.device):
                fields = [e.engine.B, e.engine.groups, e.engine.nodes,
                          e.engine.offsets, e.engine.orientations, e.w.body_radii,
                          e.cluster_radius, e.allowed, e.free, e.bp, e.bind, e.params]
                return [cp.asnumpy(x) for x in fields]
        root = self.engines[0]
        reference = static(root)
        for e in self.engines[1:]:
            scalars = (e.w.n, e.engine.g, e.w.model.n_node, e.w.box, e.w.cfg['handoff_nm'])
            expected = (root.w.n, root.engine.g, root.w.model.n_node,
                        root.w.box, root.w.cfg['handoff_nm'])
            if scalars != expected or any(not np.array_equal(a, b) for a, b in zip(reference, static(e))):
                raise ValueError('Prefetch workers must have bitwise-identical static physics/layouts')

    @classmethod
    def from_engine(cls, root, devices, *, chunk_steps=32):
        """Build rigid-only mirrors; never replicate an FMBD solve or its ROM.

        Mirrors contain frozen cluster geometry, mobility and MC interaction
        metadata only. Randomness belongs exclusively to the original world.
        Construction is a layout-level operation, not a per-packet transfer.
        """
        from .assembly import Assembly, Cluster, PairEnergy, host
        from .resident_cluster_mc import ResidentClusterMC
        devices = tuple(int(d) for d in devices)
        if not 1 <= len(devices) <= 4 or len(set(devices)) != len(devices):
            raise ValueError('MC prefetch needs 1..4 distinct devices')
        if devices[0] != int(root.w.device):
            raise ValueError('The first MC prefetch device must own the authoritative world')
        if any(d < 0 or d >= cp.cuda.runtime.getDeviceCount() for d in devices):
            raise ValueError('MC prefetch device is unavailable')
        w = root.w
        if w.active:
            raise ValueError('Rigid prefetch mirrors require a pure-MC world')
        with cp.cuda.Device(w.device):
            root.layout()
            payload = []
            for key, cluster in w.clusters.items():
                row = {name: cp.asnumpy(value) if isinstance(value, cp.ndarray) else deepcopy(value)
                       for name, value in vars(cluster).items()}
                payload.append((key, row))
            body_c, body_R, radii = cp.asnumpy(w.c), cp.asnumpy(w.R), cp.asnumpy(w.body_radii)
            model_X = np.array(host(w.model.X), copy=True)

        class Mirror(SimpleNamespace):
            cluster_of = Assembly.cluster_of
            eligible_ports = Assembly.eligible_ports
            mc_diffusion_bound = Assembly.mc_diffusion_bound

        engines = [root]
        for device in devices[1:]:
            with cp.cuda.Device(device):
                mirror = Mirror(n=w.n, box=w.box, device=device, port_size=w.port_size,
                    cfg={**deepcopy(w.cfg), 'device': device},
                    parameters=deepcopy(w.parameters), criteria=deepcopy(w.criteria),
                    all_pairs=np.array(w.all_pairs, copy=True), occupied=set(w.occupied),
                    bonds=set(w.bonds), active=set(), t_ps=w.t_ps,
                    model=SimpleNamespace(n_node=w.model.n_node, X=cp.asarray(model_X)),
                    c=cp.asarray(body_c), R=cp.asarray(body_R), body_radii=cp.asarray(radii),
                    xyz=cp.empty((w.n, w.model.n_node, 3), dtype=cp.float64), clusters={})
                for key, row in payload:
                    values = {name: cp.asarray(value) if isinstance(value, np.ndarray) else deepcopy(value)
                              for name, value in row.items()}
                    mirror.clusters[key] = Cluster(**values)
                mirror.energy = PairEnergy(mirror)
                engine = ResidentClusterMC(mirror, root.pose_cuda,
                    geometry_bounds=root.geometry_bounds, fpt_witness=root.fpt_witness,
                    displacement_bounds=root.displacement_bounds, trial_cells=root.trial_cells,
                    verlet_guard=root.verlet_guard,packet_domains=root.packet_domains,
                    domain_padding_nm=root.domain_padding_nm,free_packets=root.free_packets,
                    energy_packets=root.energy_packets,energy_node_cache=root.energy_node_cache,
                    energy_node_cache_max_bytes=root.energy_node_cache_max_bytes,free_prefix_packets=root.free_prefix_packets,
                    energy_endpoint_reuse=root.energy_endpoint_reuse)
                engine.layout()
                # Mirror construction uses its default stream. Finish these
                # static uploads before the worker's nonblocking stream reads.
                cp.cuda.get_current_stream().synchronize()
                engines.append(engine)
        with cp.cuda.Device(w.device):
            return cls(engines, chunk_steps=chunk_steps)

    def close(self):
        self.pool.shutdown(wait=True)

    def advance(self, *, steps=64, end_ps=math.inf, output_at=math.inf,
                fixed_h=0., events=True):
        """Preserve exactly the original world's three packet RNG draws."""
        if not 1 <= steps <= 256:
            raise ValueError('MC packet steps must be in [1,256]')
        e = self.engines[0]
        with cp.cuda.Device(e.w.device), self.streams[0]:
            if not e.layout() or e.signature != self.layout_signatures[0]:
                raise ValueError('Recreate prefetch workers after an MC layout/topology change')
            g = e.engine.g
            noise = e.w.rng.standard_normal((steps, g, 6), dtype=cp.float64)
            keys = e.w.rng.random_sample((steps, g), dtype=cp.float64)
            uniform = e.w.rng.random_sample((steps, g), dtype=cp.float64)
            return self.run_tape(noise, keys, uniform, end_ps=end_ps,
                                 output_at=output_at, fixed_h=fixed_h, events=events)

    def _materialize(self, index):
        e = self.engines[index]
        w, b = e.w, e.engine
        self.body_kernels[index](((w.n+127)//128,), (128,),
            (b.C, b.R, b.groups, b.offsets, b.orientations, w.c, w.R, np.int32(w.n)))
        b.trial_nodes(((w.n*w.model.n_node+127)//128,), (128,),
            (b.C, b.R, b.groups, b.nodes, w.xyz, w.xyz, np.int32(w.n), np.int32(w.model.n_node)))
        b.current_energy.clear()

    def _work(self, index, tape, options):
        e = self.engines[index]
        with cp.cuda.Device(e.w.device), self.streams[index]:
            begin = time.perf_counter()
            before = e.counters.copy()
            result = e.run_tape(*tape, **options)
            self.streams[index].synchronize()
            result['_prefetch_execution'] = dict(device=int(e.w.device),
                start_wall=begin, end_wall=time.perf_counter(), steps=result['steps'])
            result['_prefetch_counter_delta'] = {k: v-before.get(k, 0) for k, v in e.counters.items()}
            return result

    def run_tape(self, noise, keys, uniform, *, end_ps=math.inf, output_at=math.inf,
                 fixed_h=0., events=True, trace=False):
        root = self.engines[0]
        if root.w.active:
            raise ValueError('This prefetch prototype supports pure MC only')
        if len(self.engines) == 1 or len(noise) <= 1:
            return root.run_tape(noise, keys, uniform, end_ps=end_ps,
                                 output_at=output_at, fixed_h=fixed_h, events=events, trace=trace)
        device = cp.cuda.Device(root.w.device)
        options = dict(end_ps=end_ps, output_at=output_at,
                       fixed_h=fixed_h, events=events, trace=trace)
        initial_clock = root.w.t_ps
        totals = dict(steps=0, attempts=0, accepted=0, buffer=0,
                      trial_cell_rebuilds=0, trial_dense_rebuilds=0, trial_list_rebuilds=0,
                      verlet_guard_skips=0, verlet_full_checks=0,
                      domain_sparse_screens=0, domain_fallbacks=0)
        traces, cycles = [], np.zeros(4)
        count = len(noise)
        consumed = 0

        def accumulate(result):
            nonlocal consumed
            for key in totals:
                totals[key] += result.get(key, 0)
            cycles[:] += result.get('stage_cycles', [0]*4)
            consumed += result['steps']
            if trace:
                with cp.cuda.Device(result['trace'].device.id):
                    value = cp.asnumpy(result['trace'])
                traces.append(value if not traces else value[1:])
            root.w.t_ps = result['time_ps']

        try:
            with device, self.streams[0]:
                tape = tuple(cp.ascontiguousarray(x, dtype=cp.float64) for x in (noise, keys, uniform))
                if not root.layout():
                    return root.run_tape(*tape, **options)
                if root.signature != self.layout_signatures[0]:
                    raise ValueError('Recreate prefetch workers after an MC layout/topology change')
                if tape[0].shape != (count, root.engine.g, 6) or any(x.shape != (count, root.engine.g) for x in tape[1:]):
                    raise ValueError('Unexpected prefetch noise tape')
                while consumed < count:
                    # The original screen initializes exactly the canonical
                    # current lists; no prediction may create an early event.
                    screen = root.run_tape(*(x[:0] for x in tape), **{**options, 'trace': False})
                    if screen['reason'] != 0:
                        result = screen
                        break
                    remaining = count-consumed
                    sizes = [min(self.chunk_steps, max(0, remaining-i*self.chunk_steps))
                             for i in range(len(self.engines))]
                    sizes = [x for x in sizes if x]
                    if len(sizes) == 1:
                        result = root.run_tape(*(x[consumed:] for x in tape), **options)
                        self.counters['fallback_steps'] += result['steps']
                        accumulate(result)
                        break
                    starts = np.r_[0, np.cumsum(sizes)]
                    g = root.engine.g
                    prediction = cp.empty((int(starts[-1])+1, 12*g))
                    clocks = cp.empty(len(prediction))
                    self.predict_kernel(((g+127)//128,), (128,),
                        (root.engine.C, root.engine.R, root.engine.B, tape[0][consumed:], prediction,
                         clocks, np.int32(g), np.int32(len(prediction)-1), np.float64(screen['gap']),
                         np.float64(root.params[8].get()), np.float64(fixed_h),
                         np.float64(root.w.t_ps), np.float64(end_ps)))
                    predicted = cp.asnumpy(prediction[starts[:-1]])
                    predicted_clocks = cp.asnumpy(clocks[starts[:-1]])
                    if self._synced_cache is None or not self._synced_cache.unchanged(root):
                        self._worker_synced[:] = [False]*len(self.engines)
                    original_cache = _Cache.capture(root)
                    host_cache = None
                    prepared_tapes = []
                    prepared_geometry = [None]
                    worker_caches = [None]
                    offset = consumed
                    for index, size in enumerate(sizes):
                        begin, stop = offset+int(starts[index]), offset+int(starts[index+1])
                        if index == 0:
                            local_tape = tuple(x[begin:stop] for x in tape)
                        else:
                            host_tape = tuple(cp.asnumpy(x[begin:stop]) for x in tape)
                            e = self.engines[index]
                            reuse_cache = self._worker_synced[index]
                            if not reuse_cache and host_cache is None:
                                host_cache = original_cache.host()
                            with cp.cuda.Device(e.w.device), self.streams[index]:
                                if reuse_cache:
                                    self.counters['cache_reuses'] += 1
                                else:
                                    host_cache.restore(e)
                                    self.counters['cache_uploads'] += 1
                                worker_caches.append(_Cache.capture(e))
                                e.engine.C.set(predicted[index, :3*g].reshape(g, 3))
                                e.engine.R.set(predicted[index, 3*g:].reshape(g, 3, 3))
                                e.w.t_ps = float(predicted_clocks[index])
                                self._materialize(index)
                                prepared_geometry.append((cp.asnumpy(e.w.c), cp.asnumpy(e.w.R)))
                                local_tape = tuple(cp.asarray(x) for x in host_tape)
                                self.streams[index].synchronize()
                        prepared_tapes.append(local_tape)
                    # Prepare before either worker starts: a D2H tape copy on
                    # the root stream must not accidentally wait behind its
                    # entire MC slice and serialize the remote launch.
                    futures = [self.pool.submit(self._work, i, local_tape, options)
                               for i, local_tape in enumerate(prepared_tapes)]
                    results = [future.result() for future in futures]
                    self._worker_synced[:] = [False]*len(self.engines)
                    self._synced_cache = None
                    self.execution_records.append([r['_prefetch_execution'] for r in results])
                    self.counters['waves'] += 1
                    self.counters['predicted_slices'] += len(sizes)-1
                    self.counters['speculative_steps'] += sum(r['steps'] for r in results[1:])
                    result = results[0]
                    accumulate(result)
                    accepted_workers = 0
                    for index in range(1, len(sizes)):
                        if result['reason'] != 0 or result['steps'] != sizes[index-1]:
                            break
                        cache_ok = original_cache.unchanged(root)
                        actual = np.concatenate((cp.asnumpy(root.engine.C).ravel(), cp.asnumpy(root.engine.R).ravel()))
                        body_c, body_R = prepared_geometry[index]
                        pose_ok = (np.array_equal(actual.view(np.uint8), predicted[index].view(np.uint8))
                                   and root.w.t_ps == float(predicted_clocks[index])
                                   and np.array_equal(cp.asnumpy(root.w.c).view(np.uint8), body_c.view(np.uint8))
                                   and np.array_equal(cp.asnumpy(root.w.R).view(np.uint8), body_R.view(np.uint8)))
                        if not cache_ok or not pose_ok:
                            self.counters['cache_mismatches'] += not cache_ok
                            self.counters['pose_mismatches'] += not pose_ok
                            break
                        e = self.engines[index]
                        with cp.cuda.Device(e.w.device), self.streams[index]:
                            changed_cache = not worker_caches[index].unchanged(e)
                            next_cache = _Cache.capture(e).host() if changed_cache else None
                            next_c, next_R = cp.asnumpy(e.engine.C), cp.asnumpy(e.engine.R)
                            next_body_c, next_body_R = cp.asnumpy(e.w.c), cp.asnumpy(e.w.R)
                        with device, self.streams[0]:
                            if next_cache is not None:
                                next_cache.restore(root)
                                self.counters['cache_downloads'] += 1
                            root.engine.C.set(next_c)
                            root.engine.R.set(next_R)
                            self._materialize(0)
                            # Preserve the worker's exact body transform bits.
                            root.w.c.set(next_body_c)
                            root.w.R.set(next_body_R)
                            self._synced_cache = _Cache.capture(root) if changed_cache else original_cache
                            self._worker_synced[:] = [False]*len(self.engines)
                            self._worker_synced[index] = True
                        result = results[index]
                        for key, delta in result['_prefetch_counter_delta'].items():
                            root.counters[key] = root.counters.get(key, 0)+delta
                        self.counters['committed_steps'] += result['steps']
                        self.counters['committed_slices'] += 1
                        accepted_workers += 1
                        accumulate(result)
                    self.counters['discarded_slices'] += len(sizes)-1-accepted_workers
                    if result['reason'] != 0:
                        break
                    if accepted_workers != len(sizes)-1:
                        result = root.run_tape(*(x[consumed:] for x in tape), **options)
                        self.counters['fallback_steps'] += result['steps']
                        accumulate(result)
                        break
                result = dict(result, **totals, stage_cycles=cycles.tolist())
                if trace:
                    result['trace'] = cp.asarray(np.concatenate(traces)) if traces else cp.asarray(
                        np.concatenate((cp.asnumpy(root.engine.C).ravel(), cp.asnumpy(root.engine.R).ravel()))[None])
                return result
        finally:
            root.w.t_ps = initial_clock
