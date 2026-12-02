import pytest
import torch
from FMBD.core.shared_basis import SharedBasisMap

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('batch',[2,4,12,16])
@pytest.mark.parametrize('rows,modes',[(7,1),(513,37),(21741,500)])
def test_forward_transpose_and_capture(batch,rows,modes):
    pytest.importorskip('cupy')
    gen=torch.Generator(device='cuda:0').manual_seed(5283)
    basis=torch.randn((rows,modes),device='cuda',dtype=torch.float64,generator=gen)
    q=torch.randn((batch,modes),device='cuda',dtype=torch.float64,generator=gen)
    f=torch.randn((batch,rows),device='cuda',dtype=torch.float64,generator=gen)
    plan=SharedBasisMap(basis,batch)
    actual=plan.forward(q);modal=plan.transpose(f)
    torch.testing.assert_close(actual,q@basis.T,rtol=3.e-11,atol=3.e-11)
    torch.testing.assert_close(modal,f@basis,rtol=3.e-11,atol=3.e-11)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        plan.forward(q);plan.transpose(f)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        y=plan.forward(q);z=plan.transpose(f)
    q.mul_(.7);f.add_(.2)
    graph.replay()
    torch.testing.assert_close(y,q@basis.T,rtol=3.e-11,atol=3.e-11)
    torch.testing.assert_close(z,f@basis,rtol=3.e-11,atol=3.e-11)
