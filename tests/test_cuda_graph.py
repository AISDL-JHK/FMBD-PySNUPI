import pytest
import torch
from copy import deepcopy

from FMBD import (Body,BodyState,FMBDSystem,DynamicsOptions,Simulation,
                  IntegratorOptions,OverdampedFMBDIntegrator,PiecewiseProtocol)
from FMBD.cuda_graph import CUDAGraphRunner
from FMBD.interaction.gpu_pair import GPUCellPairInteraction
from test_body_batching import model
from test_shared_pair_force_cuda import PHYSICS

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def make(scheme,n=3,interaction=True):
    pytest.importorskip('cupy')
    first=model(7,4,0,1,'cuda:0')
    system=FMBDSystem()
    for i in range(n):
        m=first if i<2 else model(5,3,0,2,'cuda:0')
        state=BodyState.at_reference(m);state.c+=i*3.;state.q+=.03
        system.add_body(str(i),Body(m,state,dynamics=DynamicsOptions(
            pose_brownian=i!=2,modal_brownian=i!=1)))
    if interaction:
        physics=deepcopy(PHYSICS)
        physics['capture']['depth_kbt']=.001
        physics['docking']['depth_kbt']=.001
        physics['interbody_DH']['prefactor_pN_nm2']=.001
        system.add_interaction(GPUCellPairInteraction(tuple(system.bodies),[('0',0,'1',0)],physics))
    return Simulation(system,PiecewiseProtocol(key='unused',schedule=[(0.,1000)],dt=.1),
        OverdampedFMBDIntegrator(.1,IntegratorOptions(scheme=scheme,internal_scheme='nma'),
            generator=torch.Generator(device='cuda:0').manual_seed(331)))


@pytest.mark.parametrize('scheme',['euler_brownian','midpoint_brownian'])
@pytest.mark.parametrize('interaction',[False,True])
def test_full_trajectory_rng_lazy_frames_and_recapture(scheme,interaction):
    left,right=make(scheme,interaction=interaction),make(scheme,interaction=interaction)
    left.initialize();right.initialize()
    runner=CUDAGraphRunner(right)
    for _ in range(4):
        start=left.last_completed_step or 0
        for step in range(start,start+16):left.step(step)
        runner.advance(16)
        for name in left.system.bodies:
            a,b=left.system.bodies[name],right.system.bodies[name]
            for key in ('q','R','c'):
                torch.testing.assert_close(getattr(a.state,key),getattr(b.state,key),rtol=2.e-10,atol=2.e-10)
            for field in ('x','y','U','Qlocal','Qglobal'):
                torch.testing.assert_close(getattr(a.reconstruction,field),getattr(b.reconstruction,field),rtol=2.e-10,atol=2.e-10)
        assert torch.equal(left.integrator.generator.get_state(),right.integrator.generator.get_state())
    assert runner.captures==1
    # Replacing state/model tensors or changing a dynamic flag must not replay
    # a graph that silently keeps obsolete pointers/options.
    right.system.bodies['0'].state.q=right.system.bodies['0'].state.q.clone()
    runner.advance(1)
    assert runner.captures==2
    for k,v in left.system.bodies.items():
        v.model.K.mul_(1.0001)
        right.system.bodies[k].model.K.copy_(v.model.K)
    runner.advance(1)
    assert runner.captures==3


def test_step_diagnostics_fallback_and_save_restart(tmp_path):
    sim=make('euler_brownian');runner=CUDAGraphRunner(sim)
    runner.step(0)
    runner.step(1,diagnostics=True)
    runner.step(2)
    sim.save_restart(tmp_path/'restart.pt')
    restored=make('euler_brownian');restored.load_restart(tmp_path/'restart.pt')
    other=CUDAGraphRunner(restored)
    runner.advance(4);other.advance(4)
    for name,body in sim.system.bodies.items():
        for field in ('q','R','c'):
            torch.testing.assert_close(getattr(body.state,field),getattr(restored.system.bodies[name].state,field),rtol=0.,atol=0.)
    assert torch.equal(sim.integrator.generator.get_state(),restored.integrator.generator.get_state())


def test_unsupported_configuration_rejected():
    sim=make('euler_brownian');sim.internal_force_model={'0':object()}
    with pytest.raises(ValueError,match='linear NMA'):CUDAGraphRunner(sim).advance(1)


def test_neighbor_overflow_restores_whole_block_and_rng():
    sim=make('euler_brownian')
    sim.system.interactions[0].neighbor_capacity=0
    sim.initialize()
    saved={name:{key:getattr(b.state,key).clone() for key in ('q','R','c')} for name,b in sim.system.bodies.items()}
    rng=sim.integrator.generator.get_state().clone()
    runner=CUDAGraphRunner(sim)
    with pytest.raises(OverflowError,match='capacity'):runner.advance(8)
    for name,body in sim.system.bodies.items():
        for key,value in saved[name].items():
            torch.testing.assert_close(getattr(body.state,key),value,rtol=0.,atol=0.)
    assert torch.equal(rng,sim.integrator.generator.get_state())
    assert sim.last_completed_step is None
    sim.system.interactions[0].neighbor_capacity=10000
    runner.advance(8)
    assert sim.last_completed_step==8
