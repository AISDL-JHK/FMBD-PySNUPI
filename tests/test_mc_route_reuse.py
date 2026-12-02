"""Run-loop certificate tests without importing or initializing CUDA.

These tests exercise the packaged run method itself, not a duplicate scheduler.
Real-GPU same-state/RNG comparisons remain required before default adoption.
"""
import io
import math
from types import SimpleNamespace

import pytest

from test_assembly_campaign import _packaged_legacy_method


class World:
    def __init__(self,out,reuse,*,rows=None):
        import time
        out.mkdir()
        self.out=out;self.started=time.perf_counter();self.t_ps=0.
        self.cfg=dict(end_us=60.e-6,wall_limit_s=None,mc_backend='gpu_resident_cluster_packets',
            mc_output_us=10.,publish_wall_s=math.inf,checkpoint_wall_s=math.inf,handoff_nm=3.)
        self.reuse_mc_route=reuse;self.active=set();self.active_groups=[]
        self.bonds=set();self.occupied=set();self.clusters={};self.post_dock_relaxation={}
        self.stats=dict(mc=0,fmbd=0);self.epoch_steps=self.last_sample_steps=0
        self.next_mc_output_ps=math.inf;self.pose=0;self.routes=[];self.trace=[];self.outputs=[]
        self.rows=rows or {};self.native_contact=False;self.release_step=None
        self.stable_docking=SimpleNamespace()
        self.reset_handles()

    def reset_handles(self):
        self.frames,self.events,self.log=io.StringIO(),io.StringIO(),io.StringIO()

    def route(self):
        self.routes.append(self.t_ps)
        active=self.native_contact and (self.release_step is None or self.pose<self.release_step)
        self.active={0,1} if active else set()
        self.active_groups=[(0,1)] if active else []
        return 9.,None

    def advance_singleton_search(self,end_ps):return False

    def advance_mc_packet(self,end_ps):
        self.pose+=1;self.t_ps=min(end_ps,self.t_ps+10.);self.stats['mc']+=1
        row=dict(reason=0,steps=1,time_ps=self.t_ps,gap=9.,minimum_binding=100.)
        row.update(self.rows.get(self.pose,{}))
        if row.pop('contact',False):
            self.native_contact=True;self.route()
        if row.pop('no_result',False):row=None
        self.trace.append(('MC',self.t_ps,self.pose))
        return row

    def advance_mc(self,dt):pass
    def advance_fmbd(self,dt):
        self.pose+=1;self.stats['fmbd']+=2;self.epoch_steps+=2
        self.trace.append(('FMBD',self.t_ps+dt,self.pose))
    def detect_docking(self):pass
    def event(self,*args,**kwargs):pass
    def snapshot(self,phase):self.outputs.append((phase,self.t_ps))
    def write_structure(self,path):pass
    def save_checkpoint(self):self._last_checkpoint_time_ps=self.t_ps
    def relaxation_status(self):return []


def compare(tmp_path,*,rows=None,setup=None):
    worlds=[]
    for enabled in [False,True]:
        w=World(tmp_path/str(enabled),enabled,rows=rows)
        if setup:setup(w)
        assert _packaged_legacy_method('run')(w)=='time_reached'
        worlds.append(w)
    a,b=worlds
    assert (a.t_ps,a.pose,a.stats,a.trace,a.active,a.active_groups)==(
        b.t_ps,b.pose,b.stats,b.trace,b.active,b.active_groups)
    assert a.outputs==b.outputs
    return a,b


def test_reason_zero_reuses_only_the_next_committed_endpoint(tmp_path):
    a,b=compare(tmp_path)
    assert a.routes==[0.,10.,20.,30.,40.,50.]
    assert b.routes==[0.]
    assert b.route_reuse_counters==dict(certified=6,reused=5)


@pytest.mark.parametrize('bodies',[8,15,16,94])
def test_default_routing_policy_preserves_explicit_false_override(tmp_path,bodies):
    def setup(w):
        w.n=bodies
        if w.reuse_mc_route:del w.reuse_mc_route
    a,b=compare(tmp_path,setup=setup)
    assert len(a.routes)==6
    assert len(b.routes)==(1 if bodies>=16 else 6)


@pytest.mark.parametrize('reason',[1,2,3,4,5,6,7,8])
def test_every_event_retry_or_nonzero_reason_requires_original_route(tmp_path,reason):
    _,w=compare(tmp_path,rows={2:dict(reason=reason)})
    assert w.routes==[0.,20.]


@pytest.mark.parametrize('updates',[
    dict(steps=0),dict(minimum_binding=3.-1.e-12),dict(minimum_binding=3.),
    dict(minimum_binding=3.+1.e-10),dict(minimum_binding=math.nan),dict(gap=math.nan),
    dict(no_result=True),
])
def test_uncertainty_or_missing_result_cannot_certify_routing(tmp_path,updates):
    _,w=compare(tmp_path,rows={2:updates})
    assert w.routes==[0.,20.]


def test_infinite_gap_and_no_binding_candidates_are_valid(tmp_path):
    _,w=compare(tmp_path,rows={2:dict(gap=math.inf,minimum_binding=math.inf)})
    assert w.routes==[0.]


def test_native_handoff_and_flexible_return_keep_routing_priority(tmp_path):
    def setup(w):w.release_step=4
    a,b=compare(tmp_path,rows={2:dict(reason=1,contact=True)},setup=setup)
    assert a.stats==b.stats==dict(mc=4,fmbd=4)
    assert 20. in b.routes and 30. in b.routes and 40. in b.routes


@pytest.mark.parametrize('kind',['physical_output','wall_output','checkpoint'])
def test_every_output_or_checkpoint_hook_discards_certificate(tmp_path,kind):
    def setup(w):
        if kind=='physical_output':
            w.next_mc_output_ps=0.;w.cfg['mc_output_us']=10.e-6
        elif kind=='wall_output':w.cfg['publish_wall_s']=-1.
        else:w.cfg['checkpoint_wall_s']=-1.
    a,b=compare(tmp_path,setup=setup)
    assert a.routes==b.routes


def test_snapshot_mutation_is_routed_before_any_later_move(tmp_path):
    def setup(w):
        w.next_mc_output_ps=20.
        original=w.snapshot
        def snapshot(phase):
            original(phase)
            if phase=='MC':w.native_contact=True
        w.snapshot=snapshot
    a,b=compare(tmp_path,setup=setup)
    assert a.stats==b.stats==dict(mc=2,fmbd=8)


def test_pending_relaxation_keeps_original_routing(tmp_path):
    def setup(w):w.post_dock_relaxation={'pending':object()}
    a,b=compare(tmp_path,setup=setup)
    assert a.routes==b.routes


def test_new_run_never_reuses_a_previous_run_certificate(tmp_path):
    w=World(tmp_path/'world',True)
    run=_packaged_legacy_method('run')
    assert run(w,max_intervals=3)=='requested_interval_limit'
    assert w.routes==[0.]
    w.native_contact=True;w.reset_handles()
    assert run(w)=='time_reached'
    assert w.routes[1]==30.
    assert w.stats==dict(mc=3,fmbd=6)
