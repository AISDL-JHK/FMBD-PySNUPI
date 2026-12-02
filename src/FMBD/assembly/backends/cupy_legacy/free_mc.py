"""Certified, uncommitted full-6x6 free MC paths on one GPU.

This is not an FPT/isotropic propagator. Every original small midpoint step
is evaluated. No physical move, noise row, cache or clock changes on failure.
"""
import cupy as cp
import numpy as np


class CertifiedFreeMC:
    def __init__(self,engine):
        self.e=engine
        self.predict=engine.module.get_function('predict_free_packet')
        self.initial_screen=engine.module.get_function('free_initial_screen')
        self.verify=engine.module.get_function('verify_free_packet')
        self.pairs=engine.module.get_function('verify_free_pairs')
        self.summarize=engine.module.get_function('free_packet_summary')
        self.commit=engine.module.get_function('commit_free_packet')
        self.shape=None

    def try_run(self,noise,keys,uniform,*,end_ps,output_at,fixed_h,events,trace):
        e=self.e;w=e.w;b=e.engine;K=len(noise);g=b.g
        if self.shape!=(K,g):
            self.poses=cp.empty((K+1,12*g),dtype=cp.float64)
            self.clock_info=cp.empty(4,dtype=cp.float64)
            self.valid=cp.empty(K+1,dtype=cp.int32)
            self.summary=cp.empty(4,dtype=cp.float64)
            self.geometry=cp.empty((K+1,10*w.n),dtype=cp.float64)
            self.initial_ok=cp.empty(1,dtype=cp.int32)
            self.zero_energy=cp.empty(w.n*w.n,dtype=cp.int32)
            self.shape=(K,g)
        e.counters['free_predictions']=e.counters.get('free_predictions',0)+1
        self.initial_screen((1,),(256,),(
            b.C,b.R,e.group,b.offsets,b.orientations,w.body_radii,e.local_boxes,w.c,w.R,
            e.domain_pairs,e.domain_count,e.slots,e.counts,b.nodes,e.refs,e.lists,e.energies,e.bp,e.allowed,e.free,
            self.geometry,self.initial_ok,self.zero_energy,self.clock_info,
            np.int32(w.n),np.int32(g),np.int32(w.model.n_node),np.int32(e.list_stride),
            np.float64(w.box),np.float64(w.energy.cutoff),np.float64(w.cfg['handoff_nm']),np.float64(fixed_h),np.int32(events)))
        self.predict((g,),(32,),(
            b.C,b.R,b.B,noise,self.poses,self.clock_info,self.initial_ok,np.int32(g),np.int32(K),
            np.float64(fixed_h if fixed_h>0. else .001),np.float64(w.t_ps),
            np.float64(end_ps),np.float64(output_at)))
        self.verify((K+1,),(256,),(
            self.poses,self.clock_info,e.group,b.offsets,b.orientations,w.c,w.R,w.body_radii,
            e.cluster_radius,e.domain_anchors,e.domain_envelopes,e.local_boxes,self.initial_ok,self.geometry,self.valid,
            np.int32(w.n),np.int32(g),np.float64(w.box),np.int32(events)))
        self.pairs((K+1,),(256,),(
            self.geometry,self.clock_info,self.initial_ok,e.domain_pairs,e.domain_count,
            e.slots,e.counts,e.lists,e.refs,e.energies,self.poses,e.group,b.nodes,e.bp,e.allowed,e.free,
            self.zero_energy,self.valid,np.int32(w.n),np.int32(g),np.int32(w.model.n_node),np.int32(e.list_stride),
            np.float64(w.box),np.float64(w.energy.cutoff),np.float64(w.cfg['handoff_nm']),np.float64(fixed_h),np.int32(events)))
        self.summarize((1,),(32,),(self.valid,self.clock_info,self.summary,np.int32(K)))
        valid,steps,clock,buffer=cp.asnumpy(self.summary);steps=int(steps)
        if not valid or steps==0:
            e.counters['free_discarded_predictions']=e.counters.get('free_discarded_predictions',0)+1
            return None
        self.commit(((w.n+127)//128,),(128,),(
            self.poses,e.group,b.offsets,b.orientations,b.C,b.R,w.c,w.R,e.energies,self.zero_energy,
            np.int32(w.n),np.int32(g),np.int32(steps)))
        begin=w.t_ps
        try:
            w.t_ps=float(clock)
            # Reuse exact original event priority/diagnostic arithmetic at the
            # endpoint. K=0 cannot enter this free-packet optimization again.
            out=e.run_tape(noise[:0],keys[:0],uniform[:0],end_ps=end_ps,
                output_at=output_at,fixed_h=fixed_h,events=events,trace=False)
        finally:
            w.t_ps=begin
        out.update(steps=steps,attempts=steps*g,accepted=steps*g,buffer=int(buffer),
            free_packet=True,free_packet_steps=steps,
            stage_cycles_scope='sequential endpoint screen only; excludes free prediction/verification/commit kernels')
        if trace:out['trace']=self.poses[:steps+1].copy()
        e.counters['sweeps']+=steps
        e.counters['free_committed_packets']=e.counters.get('free_committed_packets',0)+1
        e.counters['free_committed_steps']=e.counters.get('free_committed_steps',0)+steps
        return out
