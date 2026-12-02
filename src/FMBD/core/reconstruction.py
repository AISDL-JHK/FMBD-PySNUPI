"""MOR geometry reconstruction shared by all interactions in a step."""

from __future__ import annotations

import torch
from FMBD.core.shared_basis import shared_map

from FMBD.core.body import Body
from FMBD.math.so3 import exp_so3_batch


class ReconstructedBody:
    """Geometry with transparent, per-state lazy displacement/material frames.

    Access to U/Qlocal/Qglobal preserves the public tensor interface. Position
    consumers need not construct thousands of unused rotation matrices.
    """

    def __init__(self,U,y,xrel,x,Qlocal=None,Qglobal=None,*,rotation=None,
                 reference_frames=None,displacement_factory=None):
        self._U,self.y,self.xrel,self.x=U,y,xrel,x
        self._Qlocal,self._Qglobal=Qlocal,Qglobal
        self._rotation,self._reference_frames=rotation,reference_frames
        self._displacement_factory=displacement_factory

    @property
    def U(self):
        if self._U is None:
            self._U=self._displacement_factory()
        return self._U

    @U.setter
    def U(self,value):
        self._U=value

    @property
    def Qlocal(self):
        if self._Qlocal is None:
            self._Qlocal=torch.bmm(exp_so3_batch(self.U[:,3:6]),self._reference_frames)
        return self._Qlocal

    @Qlocal.setter
    def Qlocal(self,value):
        self._Qlocal=value

    @property
    def Qglobal(self):
        if self._Qglobal is None:
            self._Qglobal=torch.einsum('ij,njk->nik',self._rotation,self.Qlocal)
        return self._Qglobal

    @Qglobal.setter
    def Qglobal(self,value):
        self._Qglobal=value


def _position_basis(model,field='phi'):
    source=getattr(model,field)
    def prepare():
        return source.reshape(model.n_node,6,-1)[:,:3].contiguous().reshape(3*model.n_node,-1)
    try:
        signature=(id(source),source._version,source.device,source.dtype,tuple(source.shape))
    except RuntimeError:
        return prepare()
    if source.requires_grad:
        return prepare()
    cache=getattr(model,'_position_bases',{})
    if field not in cache or cache[field][0]!=signature:
        cache=dict(cache)
        cache[field]=(signature,prepare())
        object.__setattr__(model,'_position_bases',cache)
    return cache[field][1]


def _displacement(model,q,a):
    U=(model.phi@q).reshape(model.n_node,6)
    if model.n_respod_mode:
        U=U+(model.respod_psi@a).reshape(model.n_node,6)
    return U


def reconstruct(body: Body, *, positions_only=False) -> ReconstructedBody:
    """Reconstruct one body once from its reduced state and cache the result."""
    model, state = body.model, body.state
    if state.q.shape != (model.n_mode,) or state.R.shape != (3, 3) or state.c.shape != (3,):
        raise ValueError("BodyState shapes must be (n_mode,), (3,3), and (3,)")
    if model.n_respod_mode:
        if state.a is None or state.a.shape != (model.n_respod_mode,):
            raise ValueError("BodyState.a must have shape (n_respod_mode,) for a resPOD body")
    elif state.a is not None:
        raise ValueError("BodyState.a is set but the BodyModel has no resPOD basis")
    if positions_only:
        U=None
        u=(_position_basis(model)@state.q).reshape(model.n_node,3)
        if model.n_respod_mode:
            u=u+(_position_basis(model,'respod_psi')@state.a).reshape(model.n_node,3)
        y=model.X+u
    else:
        U=_displacement(model,state.q,state.a)
        y=model.X+U[:,:3]
    xrel = y @ state.R.T
    x = xrel + state.c
    q,a=state.q,state.a
    result = ReconstructedBody(U=U,y=y,xrel=xrel,x=x,rotation=state.R,reference_frames=model.Q0,
        displacement_factory=lambda:_displacement(model,q,a))
    body.reconstruction = result
    return result


def reconstruct_batch(group, *, positions_only=False):
    """Reconstruct different equal-sized models without padding."""
    model=group.bodies[0].model
    for body in group.bodies:
        if body.state.q.shape!=(model.n_mode,) or body.state.R.shape!=(3,3) or body.state.c.shape!=(3,):
            raise ValueError('BodyState shapes must match the model and rigid pose')
        if model.n_respod_mode and (body.state.a is None or body.state.a.shape!=(model.n_respod_mode,)):
            raise ValueError('BodyState.a must match the residual POD mode count')
        if not model.n_respod_mode and body.state.a is not None:
            raise ValueError('BodyState.a is set for a model without POD modes')
    q=group.state('q')
    a=group.state('a') if model.n_respod_mode else None
    if positions_only:
        plan=shared_map(group,_position_basis(model)) if group.shared else None
        if plan is not None:
            u=plan.forward(q)
        else:
            basis=_position_basis(model).expand(len(group.bodies),-1,-1) if group.shared else torch.stack([_position_basis(b.model) for b in group.bodies])
            u=torch.bmm(basis,q[:,:,None]).squeeze(-1)
        if model.n_respod_mode:
            psi=_position_basis(model,'respod_psi').expand(len(group.bodies),-1,-1) if group.shared else torch.stack([_position_basis(b.model,'respod_psi') for b in group.bodies])
            u=u+torch.bmm(psi,a[:,:,None]).squeeze(-1)
        U=None
        y=group.model_vectors('X')+u.reshape(len(group.bodies),model.n_node,3)
    else:
        U=group.apply('phi',q)
        if model.n_respod_mode:
            U=U+group.apply('respod_psi',a)
        U=U.reshape(len(group.bodies),model.n_node,6)
        y=group.model_vectors('X')+U[:,:,:3]
    R=group.state('R')
    xrel=torch.bmm(y,R.transpose(-1,-2))
    x=xrel+group.state('c')[:,None]
    for index,body in enumerate(group.bodies):
        bmodel=body.model
        qi,ai=q[index],None if a is None else a[index]
        body.reconstruction=ReconstructedBody(None if U is None else U[index],y[index],xrel[index],x[index],
            rotation=R[index],reference_frames=bmodel.Q0,
            displacement_factory=lambda m=bmodel,v=qi,w=ai:_displacement(m,v,w))
