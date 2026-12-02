"""Entirely GPU-resident capture/Morse/capped-DH interaction for many bodies."""
from copy import deepcopy
import json
import math
import numpy as np
import torch

from .base import InteractionResult
from ._cell_pair_force import CachedCellPairForce
from FMBD.core.batching import BodyBatch,grouped_bodies
from FMBD.core.projection import project_position_forces


def pair_energy(x,binding,dh_pairs,physics,box=None):
    """Independent FP64 reference energies, only on requested diagnostics."""
    bt=None if box is None else x.new_tensor(box)
    def distance(pairs):
        d=x[pairs[:,1]]-x[pairs[:,0]]
        if bt is not None:d=d-torch.round(d/bt)*bt
        return torch.linalg.vector_norm(d,dim=1)
    def switch(r,a,b):
        z=((r-a)/(b-a)).clamp(0.,1.)
        return (1.-z).pow(4)*(1.+z*(4.+z*(10.+20.*z)))
    cap,dock,dh=(physics[k] for k in ('capture','docking','interbody_DH'))
    kbt=.013806504*cap['temperature']
    r=distance(binding)
    w=math.expm1(cap['depth_kbt'])*torch.exp(-.5*((r-cap['rest_distance_nm'])/cap['width_nm']).square())
    capture=(-kbt*torch.log1p(w*switch(r,cap['switch_on_nm'],cap['cutoff_nm']))).sum()
    e=torch.exp(-dock['inverse_range_nm']*(r-dock['rest_distance_nm']))
    morse=(kbt*dock['depth_kbt']*(e.square()-2.*e)*switch(r,dock['switch_on_nm'],dock['cutoff_nm'])).sum()
    raw=distance(dh_pairs)
    rm,rc,k,pref=(dh[key] for key in ('min_distance_nm','force_cutoff_nm','kappa_per_nm','prefactor_pN_nm2'))
    capforce=pref*math.exp(-k*rm)*(k/rm+1./rm**2)
    umin=pref*math.exp(-k*rm)/rm
    eps=1.e-12
    low=torch.where(raw<eps,umin+capforce*(rm-eps)+.5*capforce/eps*(eps**2-raw.square()),umin+capforce*(rm-raw))
    base=pref*torch.exp(-k*raw.clamp_min(rm))/raw.clamp_min(rm)
    yukawa=torch.where(raw<=rc,torch.where(raw<rm,low,base)-pref*math.exp(-k*rc)/rc,0.).sum()
    return capture+morse+yukawa,dict(capture=capture,docking=morse,DH=yukawa)


class GPUCellPairInteraction:
    """Exact finite-support assembly law with graph-safe spatial hashing.

    bindings is a sequence of (body_a,node_a,body_b,node_b). Native pairs are
    excluded from interbody DH, and every other cross-body pair within the
    physical cutoff is evaluated. No time/field-dependent physics is inferred
    from protocol context. Parameters/topology are frozen until initialize().
    Requested diagnostic energies use an independent Torch formula and one
    boundary readback of the CSR length; the force hot path has no readback.
    """
    position_only=True

    def __init__(self,body_names,bindings,physics,*,box_nm=None,name='gpu_cell_pairs',skin_nm=2.,neighbor_capacity=None):
        self.body_names=tuple(body_names)
        self.bindings=tuple(tuple(row) for row in bindings)
        self.physics=deepcopy(physics)
        self.box_nm=None if box_nm is None else tuple(np.broadcast_to(np.asarray(box_nm,dtype=float),(3,)))
        self.name=name
        self.skin_nm=skin_nm
        self.neighbor_capacity=neighbor_capacity
        self._evaluator=None

    def graph_signature(self):
        return (type(self),self.body_names,self.bindings,self.box_nm,self.skin_nm,self.neighbor_capacity,
                json.dumps(self.physics,sort_keys=True))

    def initialize(self,system,context):
        if len(set(self.body_names))!=len(self.body_names) or not self.body_names:
            raise ValueError('Distinct nonempty body names required')
        counts=[system.bodies[name].model.n_node for name in self.body_names]
        offsets=dict(zip(self.body_names,np.r_[0,np.cumsum(counts)]))
        pairs=[]
        for a,i,b,j in self.bindings:
            if (not isinstance(i,(int,np.integer)) or not isinstance(j,(int,np.integer)) or isinstance(i,bool) or isinstance(j,bool)
                    or a not in offsets or b not in offsets or not 0<=int(i)<system.bodies[a].model.n_node or not 0<=int(j)<system.bodies[b].model.n_node):
                raise ValueError('Invalid named binding pair')
            pairs.append([offsets[a]+int(i),offsets[b]+int(j)])
        first=system.bodies[self.body_names[0]].model.X
        if any(system.bodies[name].model.X.device!=first.device for name in self.body_names):
            raise ValueError('One CUDA device per GPU cell interaction required')
        self._evaluator=CachedCellPairForce(self.physics,counts,pairs,device=first.device,box_nm=self.box_nm,
            skin_nm=self.skin_nm,capacity=self.neighbor_capacity)
        self._binding_tensor=torch.as_tensor(np.asarray(pairs,dtype=np.int64).reshape(-1,2),device=first.device,dtype=torch.int64)
        self._prepared_physics=deepcopy(self.physics)
        self._prepared_signature=self.graph_signature()

    def compute(self,system,context,diagnostics=False):
        if self._evaluator is None:
            raise RuntimeError('Initialize GPU cell interaction before evaluation')
        x=torch.cat([system.bodies[n].reconstruction.x for n in self.body_names])
        force=self._evaluator(x)
        blocks=dict(zip(self.body_names,torch.split(force,self._evaluator.counts)))
        generalized={}
        for group in grouped_bodies(system):
            entries=[(name,body) for name,body in zip(group.names,group.bodies) if name in blocks]
            if entries:
                loaded=group if len(entries)==len(group.bodies) else BodyBatch(entries)
                generalized.update(project_position_forces(loaded,blocks))
        energy=None;details={}
        if diagnostics:
            self.check_errors()
            e=self._evaluator
            total=int(e.ptr[-1].item())
            i=torch.repeat_interleave(torch.arange(e.n,device=x.device),e.degrees,output_size=total)
            j=e.nodes[:total]
            pairs=torch.stack((i,j),dim=1)
            pairs=pairs[i<j]
            energy,details=pair_energy(x,self._binding_tensor,pairs,self._prepared_physics,self.box_nm)
            details.update(force_backend='gpu_cell_exact',energy_available=True)
        return InteractionResult(generalized_forces=generalized,energy=energy,diagnostics=details)

    def check_errors(self):
        self._evaluator.check_errors()
