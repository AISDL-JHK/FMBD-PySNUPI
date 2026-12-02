"""Graph-owned numerics with caller-owned, transactional CUDA output views."""
import pytest
import torch

from FMBD.cuda_graph import CUDAGraphRunner
from test_cuda_graph import make

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def external_views(sim):
    sim.initialize()
    bodies=sim.system.bodies
    first=next(iter(bodies.values())).model.X
    n=len(bodies);m=max(b.model.n_node for b in bodies.values());r=max(b.model.n_mode for b in bodies.values())
    packed={k:first.new_empty(shape) for k,shape in dict(q=(n,r),R=(n,3,3),c=(n,3),y=(n,m,3),x=(n,m,3)).items()}
    states={};outputs={}
    for i,(name,b) in enumerate(bodies.items()):
        states[name]=dict(q=packed['q'][i,:b.model.n_mode],R=packed['R'][i],c=packed['c'][i])
        for field,view in states[name].items():
            view.copy_(getattr(b.state,field));setattr(b.state,field,view)
        outputs[name]={field:packed[field][i,:b.model.n_node] for field in ('y','x')}
        for field,view in outputs[name].items():view.copy_(getattr(b.reconstruction,field))
    return states,outputs


def exact(left,right):
    assert left.shape==right.shape
    assert torch.equal(left.view(torch.int64),right.view(torch.int64))


def snapshot(sim,outputs):
    return ({name:{field:getattr(b.state,field).clone() for field in ('q','R','c')}
             for name,b in sim.system.bodies.items()},
            {name:{field:value.clone() for field,value in row.items()} for name,row in outputs.items()},
            sim.integrator.generator.get_state().clone(),sim.last_completed_step)


def assert_restored(sim,states,outputs,saved):
    for name,b in sim.system.bodies.items():
        for field,value in saved[0][name].items():
            exact(getattr(b.state,field),value)
            assert getattr(b.state,field).data_ptr()==states[name][field].data_ptr()
        for field,value in saved[1][name].items():exact(outputs[name][field],value)
    assert torch.equal(sim.integrator.generator.get_state(),saved[2])
    assert sim.last_completed_step==saved[3]


@pytest.mark.parametrize('scheme',['euler_brownian','midpoint_brownian'])
@pytest.mark.parametrize('interaction',[False,True])
def test_packed_state_and_output_views_keep_every_graph_bit_and_rng(scheme,interaction):
    a,b=make(scheme,interaction=interaction),make(scheme,interaction=interaction)
    a.initialize();states,outputs=external_views(b)
    left,right=CUDAGraphRunner(a),CUDAGraphRunner(b,geometry_outputs=outputs)
    for _ in range(4):
        left.advance(16);right.advance(16)
        for name,body in b.system.bodies.items():
            for field in ('q','R','c'):
                exact(getattr(a.system.bodies[name].state,field),getattr(body.state,field))
                assert getattr(body.state,field).data_ptr()==states[name][field].data_ptr()
            for field in ('y','x'):
                exact(getattr(a.system.bodies[name].reconstruction,field),outputs[name][field])
                assert getattr(body.reconstruction,field).data_ptr()==outputs[name][field].data_ptr()
        assert torch.equal(a.integrator.generator.get_state(),b.integrator.generator.get_state())
    assert right.captures==1
    # An external buffer replacement must recapture rather than write to an
    # obsolete caller allocation. This changes storage, not physical state.
    right.geometry_outputs['0']['x']=outputs['0']['x'].clone()
    left.advance(2);right.advance(2)
    assert right.captures==2
    exact(a.system.bodies['0'].reconstruction.x,right.geometry_outputs['0']['x'])


@pytest.mark.parametrize('kind',['missing_body','missing_field','shape','dtype','noncontiguous','model_overlap','output_overlap','strided_state_overlap'])
def test_invalid_external_geometry_fails_before_advancing(kind):
    sim=make('euler_brownian');_,outputs=external_views(sim)
    if kind=='missing_body':outputs.pop('0')
    elif kind=='missing_field':outputs['0'].pop('x')
    elif kind=='shape':outputs['0']['x']=outputs['0']['x'][:1]
    elif kind=='dtype':outputs['0']['x']=outputs['0']['x'].float()
    elif kind=='noncontiguous':outputs['0']['x']=outputs['0']['x'].new_empty((7,6))[:,::2]
    elif kind=='model_overlap':outputs['0']['x']=sim.system.bodies['0'].model.X
    elif kind=='output_overlap':outputs['0']['x']=outputs['0']['y']
    else:sim.system.bodies['0'].state.c=outputs['0']['x'][:3,0]
    saved=sim.integrator.generator.get_state().clone()
    with pytest.raises(ValueError):CUDAGraphRunner(sim,geometry_outputs=outputs).advance(1)
    assert sim.last_completed_step is None
    assert torch.equal(saved,sim.integrator.generator.get_state())


def test_failed_prepare_restores_aliases_outputs_and_rng_then_retries():
    sim=make('euler_brownian');states,outputs=external_views(sim)
    for row in outputs.values():
        for value in row.values():value.fill_(123.)
    sim.system.interactions[0].neighbor_capacity=0
    runner=CUDAGraphRunner(sim,geometry_outputs=outputs)
    saved=snapshot(sim,outputs)
    with pytest.raises(OverflowError,match='capacity'):runner.advance(8)
    assert_restored(sim,states,outputs,saved)
    sim.system.interactions[0].neighbor_capacity=10000
    runner.advance(8)
    for name,b in sim.system.bodies.items():
        for field in ('y','x'):exact(getattr(b.reconstruction,field),outputs[name][field])
    assert sim.last_completed_step==8


def test_failed_replay_restores_whole_shared_world_and_rng(monkeypatch):
    sim=make('euler_brownian');states,outputs=external_views(sim)
    runner=CUDAGraphRunner(sim,geometry_outputs=outputs);runner.advance(4)
    saved=snapshot(sim,outputs)
    check=runner.check_errors
    def fail():raise FloatingPointError('forced block failure')
    monkeypatch.setattr(runner,'check_errors',fail)
    with pytest.raises(FloatingPointError,match='forced block'):runner.advance(8)
    assert_restored(sim,states,outputs,saved)
    assert runner.graph is None
    monkeypatch.setattr(runner,'check_errors',check)
    runner.advance(8)
    assert sim.last_completed_step==12
