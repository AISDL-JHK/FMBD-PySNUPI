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


@pytest.mark.skipif(torch.cuda.device_count()<2,reason='Two CUDA devices required')
def test_tuning_times_the_plan_device_not_the_calling_device(monkeypatch):
    pytest.importorskip('cupy')
    from FMBD.core.shared_basis import _TUNING
    basis=torch.ones((4099,67),device='cuda:1',dtype=torch.float64)
    plan=SharedBasisMap(basis,2)
    _TUNING.pop((basis.device,4099,67,2),None)
    recorded=[]
    original=torch.cuda.Event
    class RecordingEvent(original):
        def record(self,stream=None):
            recorded.append(torch.cuda.current_device() if stream is None else stream.device.index)
            return super().record(stream)
    monkeypatch.setattr(torch.cuda,'Event',RecordingEvent)
    rng=[torch.cuda.get_rng_state(d).clone() for d in (0,1)]
    with torch.cuda.device(0):
        plan.tune()
        assert torch.cuda.current_device()==0
    assert len(recorded)>=12 and set(recorded)=={1}
    for device in (0,1):
        assert torch.equal(rng[device],torch.cuda.get_rng_state(device))
