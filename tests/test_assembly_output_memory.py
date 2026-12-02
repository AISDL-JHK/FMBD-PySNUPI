"""Metadata-only output clones must not stack a large ROM basis N times."""
import pytest
import torch
from dataclasses import replace


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_94_body_export_retains_chain_ids_without_basis_stacking(monkeypatch):
    cp=pytest.importorskip('cupy')
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly
    from FMBD.core.batching import BodyBatch
    from test_body_batching import model
    world=Assembly.__new__(Assembly)
    world.n=94
    world.model=replace(model(3,2,0,1,'cuda:0'),metadata={'snupy_topology':{'chain_id':'old'}})
    world.q=cp.zeros((94,2));world.R=cp.repeat(cp.eye(3)[None],94,axis=0)
    world.c=cp.arange(94*3,dtype=cp.float64).reshape(94,3)
    original=BodyBatch.model_tensor
    def no_basis_stack(self,name):
        if name=='phi':pytest.fail('Output-only model labels must not stack a ROM basis')
        return original(self,name)
    monkeypatch.setattr(BodyBatch,'model_tensor',no_basis_stack)
    output=world.output_system()
    assert len(output.bodies)==94 and not output.batch_bodies
    for i,body in enumerate(output.bodies.values()):
        assert body.model.phi is world.model.phi
        assert body.model.metadata['snupy_topology']['chain_id']==chr(65+i%26)
        torch.testing.assert_close(body.reconstruction.x,world.model.X+torch.as_tensor(world.c[i],device='cuda:0'))
