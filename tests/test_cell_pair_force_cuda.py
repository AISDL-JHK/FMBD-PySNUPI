"""Independent all-pair reference, PBC, collision, capture and error checks."""
from copy import deepcopy
import numpy as np
import pytest
import torch

from FMBD.interaction._cell_pair_force import CellPairForce,CachedCellPairForce
from FMBD.interaction._shared_pair_force import SharedPairForce
from test_shared_pair_force_cuda import PHYSICS

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def expected(x,counts,binding,box):
    ids=torch.repeat_interleave(torch.arange(len(counts),device=x.device),torch.tensor(counts,device=x.device))
    pairs=torch.triu_indices(len(x),len(x),1,device=x.device).T.contiguous()
    pairs=pairs[ids[pairs[:,0]]!=ids[pairs[:,1]]]
    if len(binding):
        encoded=pairs[:,0]*len(x)+pairs[:,1]
        native=torch.as_tensor(np.sort(binding,axis=1),device=x.device)
        pairs=pairs[~torch.isin(encoded,native[:,0]*len(x)+native[:,1])]
    return SharedPairForce(PHYSICS)(x,torch.as_tensor(binding,device=x.device,dtype=torch.long).reshape(-1,2).contiguous(),pairs.contiguous(),box)


@pytest.mark.parametrize('box',[None,50.,[8.,11.,20.],[2.,3.,4.]])
@pytest.mark.parametrize('counts',[(1,1),(31,17),(21,13,9,7)])
@pytest.mark.parametrize('cls',[CellPairForce,CachedCellPairForce])
def test_all_pair_force_and_dynamic_motion(counts,box,cls):
    pytest.importorskip('cupy')
    rng=np.random.default_rng(513)
    initial=rng.uniform(-10.,10.,size=(sum(counts),3))
    binding=np.array([[0,counts[0]]],dtype=np.int64)
    x=torch.tensor(initial,device='cuda',dtype=torch.float64)
    evaluator=cls(PHYSICS,counts,binding,device=x.device,box_nm=box)
    for shift in (0.,.17,.9,1.001,20.,-150.):
        changed=x.clone();changed[:counts[0],0]+=shift
        actual=evaluator(changed);reference=expected(changed,counts,binding,box)
        torch.testing.assert_close(actual,reference,rtol=5.e-12,atol=5.e-10)
        evaluator.check_errors()
    # Internal pair forces conserve total force to summation roundoff.
    torch.testing.assert_close(actual.sum(0),torch.zeros(3,device=x.device,dtype=x.dtype),rtol=0.,atol=1.e-9)


@pytest.mark.parametrize('binding',[False,True])
@pytest.mark.parametrize('cls',[CellPairForce,CachedCellPairForce])
def test_boundaries_and_coincident_points(binding,cls):
    pytest.importorskip('cupy')
    rc=PHYSICS['interbody_DH']['force_cutoff_nm']
    evaluator=cls(PHYSICS,(1,1),[[0,1]] if binding else [],device='cuda:0')
    for r in (0.,1.e-13,.1,.2,.34,1.,2.,4.,6.,np.nextafter(rc,0.),rc,np.nextafter(rc,np.inf)):
        x=torch.tensor([[-rc,0.,0.],[r-rc,0.,0.]],device='cuda',dtype=torch.float64)
        torch.testing.assert_close(evaluator(x),expected(x,(1,1),[[0,1]] if binding else [],None),rtol=3.e-12,atol=3.e-10)


@pytest.mark.parametrize('cls',[CellPairForce,CachedCellPairForce])
def test_cuda_graph_uses_changed_coordinates(cls):
    pytest.importorskip('cupy')
    x=torch.randn((30,3),device='cuda',dtype=torch.float64)
    evaluator=cls(PHYSICS,(15,15),[[0,15]],device=x.device)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluator(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        output=evaluator(x)
    for displacement in (0.,50.,.1,-.4):
        x[:15,0].add_(displacement)
        graph.replay()
        torch.testing.assert_close(output,expected(x,(15,15),[[0,15]],None),rtol=5.e-12,atol=5.e-10)
    evaluator.check_errors()


def test_invalid_coordinates_and_topology():
    pytest.importorskip('cupy')
    for pairs in ([[0,2]],[[0,1],[1,0]],[[0,0]]):
        with pytest.raises(ValueError):CellPairForce(PHYSICS,(1,1),pairs,device='cuda:0')
    evaluator=CellPairForce(PHYSICS,(1,1),[],device='cuda:0')
    x=torch.zeros((2,3),device='cuda',dtype=torch.float64);x[0,0]=torch.nan
    evaluator(x)
    with pytest.raises(FloatingPointError):evaluator.check_errors()


def test_cached_overflow_is_explicit_and_small_motion_is_not_stale():
    x=torch.tensor([[0.,0.,0.],[6.,0.,0.]],device='cuda',dtype=torch.float64)
    evaluator=CachedCellPairForce(PHYSICS,(1,1),[],device=x.device)
    evaluator(x);x[0,0]+=.6;x[1,0]-=.6
    # Neither endpoint moved half a skin, but a previously inactive pair has
    # entered the physical cutoff. It must be evaluated from the cached CSR.
    torch.testing.assert_close(evaluator(x),expected(x,(1,1),[],None),rtol=3.e-12,atol=3.e-10)
    evaluator.check_errors()
    tiny=CachedCellPairForce(PHYSICS,(1,1),[],device=x.device,capacity=0)
    tiny(x)
    with pytest.raises(OverflowError,match='capacity'):tiny.check_errors()


def test_diagnostic_energy_matches_force_gradient():
    from FMBD.interaction.gpu_pair import pair_energy
    gen=torch.Generator(device='cuda:0').manual_seed(3)
    x=torch.randn((12,3),device='cuda',dtype=torch.float64,generator=gen,requires_grad=True)
    binding=torch.tensor([[0,6],[1,7]],device=x.device)
    pairs=torch.cartesian_prod(torch.arange(6,device=x.device),torch.arange(6,12,device=x.device))
    dh=pairs[~torch.isin(pairs[:,0]*12+pairs[:,1],binding[:,0]*12+binding[:,1])]
    energy,_=pair_energy(x,binding,dh,PHYSICS)
    expected=-torch.autograd.grad(energy,x)[0]
    evaluator=CachedCellPairForce(PHYSICS,(6,6),binding.cpu().numpy(),device=x.device)
    torch.testing.assert_close(evaluator(x.detach()),expected,rtol=3.e-12,atol=3.e-10)
