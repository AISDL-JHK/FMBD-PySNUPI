"""Real GPU routing/resident MC through the packaged run loop.

The toy body fixtures have no flexible contact; native handoff/output/error
priority is covered separately by the CPU scheduler tests. No second physical
trajectory is used as a multicard speedup claim.
"""
import io
import math
import time
from types import MethodType

import numpy as np
import pytest

from test_free_mc_cuda import cuda,make_engine,aggregate_engine
from test_mc_packet_domains_cuda import capture,assert_equal


@pytest.mark.parametrize('case',['near_free','near_periodic','permuted','aggregate'])
def test_real_routing_reuse_keeps_every_resident_pose_cache_and_rng(cuda,tmp_path,case):
    cp=cuda
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly,POSE_CUDA
    from FMBD.assembly.backends.cupy_legacy.compact_rng import CompactGPUGenerator
    values=[]
    for reuse in [False,True]:
        e=(aggregate_engine(cp,True,permuted=True) if case=='aggregate' else
            make_engine(cp,'near_free' if case=='permuted' else case,True))
        e.free_prefix_packets=True;e.energy_packets=True;e.energy_endpoint_reuse=True
        w=e.w
        if case=='permuted':w.clusters={i:w.clusters[i] for i in [3,0,5,1,7,2,6,4]}
        w.out=tmp_path/str(reuse);w.out.mkdir();w.started=time.perf_counter()
        w.cfg.update(end_us=.256 if case=='aggregate' else .005,wall_limit_s=None,
            mc_backend='gpu_resident_cluster_packets',mc_packet_steps=64,mc_output_us=1.,
            publish_wall_s=math.inf,checkpoint_wall_s=math.inf)
        w.active_groups=[];w.post_dock_relaxation={};w.membership=None
        w.epoch_steps=w.last_sample_steps=0;w.next_mc_output_ps=math.inf
        w.stats=dict(mc_sweeps=0,mc_attempts=0,mc_accepted=0,buffer_sweeps=0,fpt_events=0,
            fmbd_steps=0,max_fmbd_groups=0,mc_sweeps_while_fmbd=0,rigidifications=0,reactivations=0)
        w.frames,w.events,w.log=io.StringIO(),io.StringIO(),io.StringIO()
        w._resident_cluster=e;w._state_valid=True;w.reuse_mc_route=reuse
        w.rng=CompactGPUGenerator(11841)
        w._broad_lower=cp.empty((w.n,w.n),dtype=cp.float64)
        w._pair_i,w._pair_j=np.triu_indices(w.n,k=1)
        module=cp.RawModule(code=POSE_CUDA,options=('--std=c++11','--fmad=false'))
        w._broad_phase=module.get_function('broad_phase')
        for name in ['metrics','relaxation_pending','ready_to_freeze','_record_mc_packet']:
            setattr(w,name,MethodType(getattr(Assembly,name),w))
        route_calls=[];frames=[]
        def route():
            route_calls.append(w.t_ps)
            gap,details=Assembly.route(w)
            assert not w.active,'The routing-only fixture must not enter flexible integration'
            return gap,details
        def advance(end_ps):
            out=Assembly.advance_mc_packet(w,end_ps)
            # Inspect ALL committed packet endpoints and canonical MC caches,
            # not just the final body poses. Routing's disposable derived
            # sparse cache may differ; it is not the MC energy/list cache.
            frames.append(capture(e,dict(trace=cp.empty(0))))
            return out
        w.route=route;w.advance_mc_packet=advance
        w.advance_singleton_search=lambda end_ps:False
        w.event=lambda *a,**kw:None;w.snapshot=lambda phase:None
        w.write_structure=lambda path:None;w.save_checkpoint=lambda:None
        w.relaxation_status=lambda:[]
        assert Assembly.run(w)=='time_reached'
        assert w.stats['mc_sweeps']>64
        if reuse:assert w.route_reuse_counters['reused']>0
        values.append(dict(frames=frames,stats=w.stats,time=w.t_ps,rng=w.rng.standard_normal(256).get(),
            route_calls=route_calls))
    a,b=values
    assert a['time']==b['time'] and a['stats']==b['stats']
    assert len(a['frames'])==len(b['frames'])
    for left,right in zip(a['frames'],b['frames']):assert_equal(left,right)
    np.testing.assert_array_equal(a['rng'],b['rng'])
    assert len(b['route_calls'])<len(a['route_calls'])
