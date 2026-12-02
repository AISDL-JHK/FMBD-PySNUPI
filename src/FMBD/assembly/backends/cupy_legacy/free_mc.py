"""Certified, uncommitted full-6x6 MC paths on one GPU.

This is not an FPT/isotropic propagator. Every original small midpoint step
is evaluated. Only fully verified sweep prefixes may change poses/caches;
the unverified sweep reuses the original tape and the owner retains its clock.
"""
import cupy as cp
import numpy as np


class CertifiedFreeMC:
    def __init__(self,engine,*,energy=False):
        self.e=engine
        self.energy=bool(energy)
        self.prefix='energy' if self.energy else 'free'
        self.predict=engine.module.get_function('predict_free_packet')
        self.initial_screen=engine.module.get_function('free_initial_screen')
        self.verify=engine.module.get_function('verify_free_packet')
        self.pairs=engine.module.get_function('verify_free_pairs')
        self.summarize=engine.module.get_function('free_packet_summary')
        self.commit=engine.module.get_function('commit_free_packet')
        if self.energy:
            self.evaluate=engine.module.get_function('speculative_pair_energies')
            self.metropolis=engine.module.get_function('verify_speculative_mh')
            self.commit_energy=engine.module.get_function('commit_speculative_energies')
        self.shape=None

    def try_run(self,noise,keys,uniform,*,end_ps,output_at,fixed_h,events,trace,logu=None):
        e=self.e;w=e.w;b=e.engine;K=len(noise);g=b.g
        P=int(e.domain_count.get()[0]) if self.energy else 0
        # An experimental performance guard, not a physical restriction:
        # unsupported/dense packets use the unchanged sequential sampler.
        if self.energy and not 0<P<=16:return None
        if self.shape!=(K,g,P):
            self.poses=cp.empty((K+1,12*g),dtype=cp.float64)
            self.clock_info=cp.empty(4,dtype=cp.float64)
            self.valid=cp.empty(K+1,dtype=cp.int32)
            self.summary=cp.empty(4,dtype=cp.float64)
            self.geometry=cp.empty((K+1,10*w.n),dtype=cp.float64)
            self.initial_ok=cp.empty(1,dtype=cp.int32)
            self.zero_energy=cp.empty(w.n*w.n,dtype=cp.int32)
            self.hit_flags=cp.empty((K,w.n*w.n) if self.energy else (1,),dtype=cp.int32)
            self.mh_info=cp.empty(4,dtype=cp.int32)
            if self.energy:
                self.values=cp.empty((K,P,4),dtype=cp.float64)
                self.cache=cp.empty((K+1,P),dtype=cp.float64)
                self.dirty=cp.empty((K+1,P),dtype=cp.int32)
            self.shape=(K,g,P)
        counter=self.prefix+'_predictions'
        e.counters[counter]=e.counters.get(counter,0)+1
        self.initial_screen((1,),(256,),(
            b.C,b.R,e.group,b.offsets,b.orientations,w.body_radii,e.local_boxes,w.c,w.R,
            e.domain_pairs,e.domain_count,e.slots,e.counts,b.nodes,e.refs,e.lists,e.energies,e.bp,e.allowed,e.free,
            self.geometry,self.initial_ok,self.zero_energy,self.clock_info,
            np.int32(w.n),np.int32(g),np.int32(w.model.n_node),np.int32(e.list_stride),
            np.float64(w.box),np.float64(w.energy.cutoff),np.float64(w.cfg['handoff_nm']),np.float64(fixed_h),np.int32(events),np.int32(self.energy)))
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
            self.zero_energy,self.valid,self.hit_flags,np.int32(w.n),np.int32(g),np.int32(w.model.n_node),np.int32(e.list_stride),
            np.float64(w.box),np.float64(w.energy.cutoff),np.float64(w.cfg['handoff_nm']),np.float64(fixed_h),np.int32(events),np.int32(self.energy)))
        if self.energy:
            if logu is None:raise ValueError('Energy lookahead requires the original log-uniform tape')
            self.evaluate((K,4*P),(256,),(
                self.poses,self.geometry,self.clock_info,self.initial_ok,self.valid,self.hit_flags,
                e.domain_pairs,e.slots,e.counts,e.lists,e.group,b.nodes,e.port_index,e.bp,e.allowed,
                e.bind,e.params,self.values,np.int32(w.n),np.int32(g),np.int32(w.model.n_node),
                np.int32(e.list_stride),np.int32(P),np.float64(w.box)))
            self.metropolis((1,),(256,),(
                self.values,e.energies,self.hit_flags,e.domain_pairs,e.group,keys,logu,self.valid,
                self.clock_info,self.cache,self.dirty,self.mh_info,
                np.int32(w.n),np.int32(g),np.int32(K),np.int32(P)))
        self.summarize((1,),(32,),(self.valid,self.clock_info,self.summary,np.int32(K),self.mh_info,
            np.int32(self.energy),np.float64(w.t_ps),np.float64(end_ps)))
        valid,steps,clock,buffer=cp.asnumpy(self.summary);steps=int(steps)
        if not valid or steps==0:
            counter=self.prefix+'_discarded_predictions'
            e.counters[counter]=e.counters.get(counter,0)+1
            if self.energy:
                reason=int(self.mh_info.get()[3])
                counter='energy_discard_reason_'+str(reason)
                e.counters[counter]=e.counters.get(counter,0)+1
                return dict(reason=0,steps=0,time_ps=w.t_ps,attempts=0,accepted=0,buffer=0,
                    energy_prefix_stop=True,stage_cycles=[0.]*4)
            return None
        self.commit(((w.n+127)//128,),(128,),(
            self.poses,e.group,b.offsets,b.orientations,b.C,b.R,w.c,w.R,e.energies,self.zero_energy,
            np.int32(w.n),np.int32(g),np.int32(steps),np.int32(not self.energy)))
        if self.energy:
            self.commit_energy(((P+127)//128,),(128,),(
                e.domain_pairs,self.cache[steps],self.dirty[steps],e.energies,np.int32(P)))
        if self.energy and steps<K:
            # The outer runner immediately executes the original next-sweep
            # screen. Do not duplicate it or expose this intermediate state.
            out=dict(reason=0,time_ps=float(clock),stage_cycles=[0.]*4)
        else:
            begin=w.t_ps
            try:
                w.t_ps=float(clock)
                # Reuse exact original endpoint priority/diagnostics. K=0
                # cannot enter this optimization again.
                out=e.run_tape(noise[:0],keys[:0],uniform[:0],end_ps=end_ps,
                    output_at=output_at,fixed_h=fixed_h,events=events,trace=False)
            finally:
                w.t_ps=begin
        out.update(steps=steps,attempts=steps*g,accepted=steps*g,buffer=int(buffer),
            free_packet=not self.energy,speculative_energy_packet=self.energy,
            energy_prefix_stop=self.energy and steps<K,
            stage_cycles_scope='sequential endpoint screen only; excludes prediction/energy/verification/commit kernels')
        out[self.prefix+'_packet_steps']=steps
        if trace:out['trace']=self.poses[:steps+1].copy()
        e.counters['sweeps']+=steps
        for suffix,value in [('committed_packets',1),('committed_steps',steps)]:
            counter=self.prefix+'_'+suffix
            e.counters[counter]=e.counters.get(counter,0)+value
        return out
