"""Topology and rigid-cluster hydrodynamics, independent of interaction physics."""
from dataclasses import dataclass
import torch
from FMBD.math.so3 import skew


def connected_components(names, edges):
    parent = {name: name for name in names}
    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name
    for a, b in edges:
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    groups = {}
    for name in names:
        groups.setdefault(find(name), []).append(name)
    return tuple(tuple(members) for members in groups.values())


def minimum_image(delta, box_nm):
    return delta - box_nm * torch.round(delta / box_nm)


@dataclass
class RigidCluster:
    members: tuple[str, ...]
    center: torch.Tensor
    rotation: torch.Tensor
    offsets: dict[str, torch.Tensor]
    orientations: dict[str, torch.Tensor]
    diffusion: torch.Tensor
    noise: torch.Tensor


def make_cluster(system, members, kBT):
    """Sum body 6x6 resistances and move to center of mobility.

    Internal hydrodynamic interactions between component bodies are omitted.
    D has nm/rad covariance per ps. Bodies must have coherent unwrapped poses.
    """
    bodies = [system.bodies[name] for name in members]
    first = bodies[0].state.c
    center = torch.stack([b.state.c for b in bodies]).mean(0)
    eye = torch.eye(6, device=first.device, dtype=first.dtype)
    resistance = torch.zeros_like(eye)
    for body in bodies:
        R = body.state.R
        rotation = torch.block_diag(R, R)
        shift = eye.clone()
        shift[:3, 3:] = -skew(body.state.c - center)
        resistance += shift.T @ rotation @ body.model.Z_rigid @ rotation.T @ shift
    diffusion = kBT * torch.linalg.inv(resistance)
    cross = diffusion[:3, 3:]
    drift = torch.stack((cross[2, 1]-cross[1, 2], cross[0, 2]-cross[2, 0], cross[1, 0]-cross[0, 1]))
    rr = diffusion[3:, 3:]
    offset = torch.linalg.solve(torch.trace(rr)*eye[:3, :3] - rr, drift)
    shift = eye.clone()
    shift[:3, 3:] = -skew(offset)
    diffusion = shift @ diffusion @ shift.T
    diffusion = (diffusion + diffusion.T) * 0.5
    center = center + offset
    return RigidCluster(tuple(members), center.detach().clone(), eye[:3, :3].clone(),
        {n: (system.bodies[n].state.c-center).detach().clone() for n in members},
        {n: system.bodies[n].state.R.detach().clone() for n in members},
        diffusion.detach(), torch.linalg.cholesky(2*diffusion).detach())
