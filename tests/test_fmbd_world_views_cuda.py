"""Shared global-world views must skip copies only while every alias holds."""
from types import SimpleNamespace

import pytest
import torch

from test_free_mc_cuda import cuda


@pytest.mark.parametrize('detached',[None,'q','R','c','y','x'])
def test_world_sync_preserves_cache_invalidation_radius_and_copy_fallback(cuda,monkeypatch,detached):
    cp=cuda
    from FMBD.assembly.backends.cupy_legacy import assembly
    n,m,r=2,7,4
    packed={field:torch.arange(int(torch.tensor(shape).prod()),device='cuda',dtype=torch.float64).reshape(shape)
        for field,shape in dict(q=(n,r),R=(n,3,3),c=(n,3),y=(n,m,3),x=(n,m,3)).items()}
    bodies={};bindings={}
    for i in range(n):
        row={field:value[i] for field,value in packed.items()}
        bindings[f'u{i}']=row
        bodies[f'u{i}']=SimpleNamespace(state=SimpleNamespace(**{k:row[k] for k in ('q','R','c')}),
            reconstruction=SimpleNamespace(**{k:row[k] for k in ('y','x')}))
    if detached:
        body=bodies['u0'];owner=body.state if detached in ('q','R','c') else body.reconstruction
        setattr(owner,detached,getattr(owner,detached).clone()+.125)
    invalidations=[];engine=SimpleNamespace(current_energy={'old':123.})
    w=SimpleNamespace(**{field:cp.from_dlpack(value) for field,value in packed.items() if field!='x'},
        xyz=cp.from_dlpack(packed['x']),sim=SimpleNamespace(system=SimpleNamespace(bodies=bodies)),
        _fmbd_bound_views=bindings,_fmbd_sync_indices=cp.asarray([0,1],dtype=cp.int32),
        body_radii=cp.empty(n),active={0,1},_batched_mc=engine,
        _resident_cluster=SimpleNamespace(invalidate=lambda:invalidations.append(True)))
    copies=[];convert=assembly.cupy_tensor
    def counted(value):copies.append(value);return convert(value)
    monkeypatch.setattr(assembly,'cupy_tensor',counted)
    assembly.Assembly.sync_fmbd(w)
    assert len(copies)==(0 if detached is None else 5*n)
    assert engine.current_energy=={} and invalidations==[True]
    for i,body in enumerate(bodies.values()):
        for field in ('q','R','c','y','x'):
            source=getattr(body.state if field in ('q','R','c') else body.reconstruction,field)
            target=getattr(w,'xyz' if field=='x' else field)[i]
            assert torch.equal(torch.from_dlpack(target).view(torch.int64),source.view(torch.int64))
    expected=cp.linalg.norm(w.y[w._fmbd_sync_indices],axis=2).max(axis=1)
    assert bool(cp.all(w.body_radii.view(cp.uint64)==expected.view(cp.uint64)).get())
