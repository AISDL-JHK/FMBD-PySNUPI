"""Projection from node-level wrenches to body generalized forces."""

from __future__ import annotations

import torch

from FMBD.core.body import Body
from FMBD.core.forces import GeneralizedForce, NodalWrench
from FMBD.core.reconstruction import _position_basis
from FMBD.core.shared_basis import shared_map


def project_nodal_wrench(body: Body, wrench: NodalWrench) -> GeneralizedForce:
    """Project a global nodal wrench to translation, rotation and modal force.

    ``body.reconstruction`` must be current.  This is deliberately a core
    mechanics operation rather than an interaction responsibility.
    """
    rec = body.reconstruction
    if rec is None:
        raise RuntimeError("body must be reconstructed before force projection")
    if wrench.force.shape != (body.model.n_node, 3) or wrench.moment.shape != (body.model.n_node, 3):
        raise ValueError("nodal force and moment must both have shape (n_node, 3)")
    translation = wrench.force.sum(dim=0)
    rotation = torch.linalg.cross(rec.xrel, wrench.force, dim=1).sum(dim=0) + wrench.moment.sum(dim=0)
    force_local = wrench.force @ body.state.R
    moment_local = wrench.moment @ body.state.R
    # phi_pos/phi_rot are interleaved, non-contiguous views. Einsum packs a
    # full transposed basis twice on every call. Concatenating the small
    # wrench instead lets GEMV consume the original contiguous 6N x m basis.
    local = torch.cat((force_local, moment_local), dim=-1).reshape(-1)
    modal = body.model.phi.T @ local
    return GeneralizedForce(translation=translation, rotation=rotation, modal=modal)


def project_nodal_wrenches_batch(group, wrenches):
    for name,body in zip(group.names,group.bodies):
        wrench=wrenches[name]
        if body.reconstruction is None:
            raise RuntimeError('body must be reconstructed before force projection')
        if wrench.force.shape!=(body.model.n_node,3) or wrench.moment.shape!=(body.model.n_node,3):
            raise ValueError('nodal wrench shape does not match body model')
    force=torch.stack([wrenches[name].force for name in group.names])
    moment=torch.stack([wrenches[name].moment for name in group.names])
    xrel=torch.stack([body.reconstruction.xrel for body in group.bodies])
    translation=force.sum(dim=1)
    rotation=(torch.linalg.cross(xrel,force,dim=-1)+moment).sum(dim=1)
    R=group.state('R')
    local_force=torch.bmm(force,R)
    local_moment=torch.bmm(moment,R)
    local=torch.cat((local_force,local_moment),dim=-1).reshape(len(group.bodies),-1)
    phi=group.model_tensor('phi')
    if group.shared:
        phi=phi.expand(len(group.bodies),*phi.shape)
    modal=torch.bmm(local[:,None],phi).squeeze(1)
    return {name:GeneralizedForce(translation[i],rotation[i],modal[i]) for i,name in enumerate(group.names)}


def project_position_forces(group, forces):
    """Project a declared position-only force (exactly zero nodal moments).

    This is a capability contract, never a GPU all-zero test or a truncation.
    The canonical basis is packed once per model/mutation, not per step.
    """
    f=torch.stack([forces[name] for name in group.names])
    xrel=torch.stack([body.reconstruction.xrel for body in group.bodies])
    translation=f.sum(dim=1)
    rotation=torch.linalg.cross(xrel,f,dim=-1).sum(dim=1)
    local=torch.bmm(f,group.state('R')).reshape(len(group.bodies),-1)
    plan=shared_map(group,_position_basis(group.bodies[0].model)) if group.shared else None
    if plan is not None:
        modal=plan.transpose(local)
    else:
        basis=_position_basis(group.bodies[0].model).expand(len(group.bodies),-1,-1) if group.shared else torch.stack([_position_basis(b.model) for b in group.bodies])
        modal=torch.bmm(local[:,None],basis).squeeze(1)
    return {name:GeneralizedForce(translation[i],rotation[i],modal[i]) for i,name in enumerate(group.names)}
