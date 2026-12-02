"""Private packaged compatibility implementation of the MC/FMBD assembly preset.

All lengths are nm, framework times ps, far-field times us.  This draft uses
GPU-resident CuPy rigid MC, the installed Torch FMBD, and one common clock.
Cluster rigidification/occupied-port locking is an explicit coarse model.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import cupy as cp
import torch

from .resident_search import ResidentSearch
from .compact_rng import CompactGPUGenerator as ReplayableGPUGenerator
from .resident_fpt import ResidentFPT
from .custom_potential import CalibratedCaptureInteraction, DockingMorseParameters
from .batched_mc import BatchedRigidMC
from .gpu_pair_energy import FusedPairEnergy
from .fpt_screen import FPTScreen
from .resident_cluster_mc import ResidentClusterMC
from FMBD import (Body, BodyModel, BodyState, DynamicsOptions, FMBDSystem,
                  IntegratorOptions, OverdampedFMBDIntegrator, Simulation)
from FMBD.interaction import DebyeHuckelInteraction
from FMBD.protocol.base import SimulationContext
from FMBD.observer.trajectory import InterBodyBond
from FMBD.observer.structure import MMCIFTopologyWriter
from FMBD.observer._live_dcd import LiveDCDFile, LiveDCDPublisher

LEFT = np.array([0, 147, 294, 441, 588, 730])
RIGHT = np.array([146, 293, 440, 587, 729, 871])
NATIVE = np.column_stack((RIGHT, LEFT))
ALL_PAIRS = np.vstack((NATIVE, NATIVE[:, ::-1]))
KBT = .013806504 * 300.


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(.02)


def host(a):
    return cp.asnumpy(a) if isinstance(a, cp.ndarray) else a.detach().cpu().numpy()


def cupy_tensor(tensor):
    return cp.from_dlpack(tensor.detach())


def torch_tensor(array):
    return torch.from_dlpack(array)


def skew(r):
    x, y, z = r
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def components(ids, edges):
    parent = {i: i for i in ids}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in edges:
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    result = {}
    for i in ids:
        result.setdefault(find(i), []).append(i)
    return [tuple(v) for v in result.values()]


POSE_CUDA = r'''
__device__ void exponential(double x,double y,double z,double* r) {
 double a=sqrt(x*x+y*y+z*z),s=a<1.e-10?1.-a*a/6.:sin(a)/a;
 double c=a<1.e-10?.5-a*a/24.:(1.-cos(a))/(a*a);
 r[0]=1.-c*(y*y+z*z);r[1]=-s*z+c*x*y;r[2]=s*y+c*x*z;
 r[3]=s*z+c*x*y;r[4]=1.-c*(x*x+z*z);r[5]=-s*x+c*y*z;
 r[6]=-s*y+c*x*z;r[7]=s*x+c*y*z;r[8]=1.-c*(x*x+y*y);
}
extern "C" __global__ void proposal(const double* c,const double* R,const double* e,double* oc,double* oR,int n) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 c+=3*i;R+=9*i;e+=6*i;oc+=3*i;oR+=9*i;
 double half[9],full[9],u[3];exponential(.5*e[3],.5*e[4],.5*e[5],half);
 exponential(e[3],e[4],e[5],full);
 for(int a=0;a<3;++a)u[a]=half[3*a]*e[0]+half[3*a+1]*e[1]+half[3*a+2]*e[2];
 for(int a=0;a<3;++a){oc[a]=c[a]+R[3*a]*u[0]+R[3*a+1]*u[1]+R[3*a+2]*u[2];
  for(int b=0;b<3;++b)oR[3*a+b]=R[3*a]*full[b]+R[3*a+1]*full[3+b]+R[3*a+2]*full[6+b];}
}
extern "C" __global__ void rotate_walk(double* R,const double* noise,const double* B,int K,int n,double sh) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 double r[9];for(int a=0;a<9;++a)r[a]=R[9*i+a];
 for(int k=0;k<K;++k){const double* z=noise+(k*n+i)*3;const double* b=B+9*i;
  double v[3],d[9],out[9];for(int a=0;a<3;++a)v[a]=sh*(b[3*a]*z[0]+b[3*a+1]*z[1]+b[3*a+2]*z[2]);
  exponential(v[0],v[1],v[2],d);
  for(int a=0;a<3;++a)for(int j=0;j<3;++j)out[3*a+j]=r[3*a]*d[j]+r[3*a+1]*d[3+j]+r[3*a+2]*d[6+j];
  for(int a=0;a<9;++a)r[a]=out[a];}
 for(int a=0;a<9;++a)R[9*i+a]=r[a];
}
__device__ double radius_bound(const double* R,double radius) {
 // Gershgorin bound on ||R||_2 also covers accumulated roundoff in rotations.
 double a=R[0]*R[0]+R[3]*R[3]+R[6]*R[6];
 double b=R[1]*R[1]+R[4]*R[4]+R[7]*R[7];
 double c=R[2]*R[2]+R[5]*R[5]+R[8]*R[8];
 double ab=fabs(R[0]*R[1]+R[3]*R[4]+R[6]*R[7]);
 double ac=fabs(R[0]*R[2]+R[3]*R[5]+R[6]*R[8]);
 double bc=fabs(R[1]*R[2]+R[4]*R[5]+R[7]*R[8]);
 return radius*sqrt(fmax(a+ab+ac,fmax(b+ab+bc,c+ac+bc)))*(1.+1.e-14)+1.e-12;
}
extern "C" __global__ void broad_phase(const double* C,const double* R,
                                      const double* radii,double* lower,int n,double box) {
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n*n)return;
 int i=k/n,j=k%n;
 double x=C[3*j]-C[3*i],y=C[3*j+1]-C[3*i+1],z=C[3*j+2]-C[3*i+2];
 x-=box*nearbyint(x/box);y-=box*nearbyint(y/box);z-=box*nearbyint(z/box);
 lower[k]=sqrt(x*x+y*y+z*z)-radius_bound(R+9*i,radii[i])-radius_bound(R+9*j,radii[j]);
}
'''


def switch(r, a, b):
    z = cp.clip((r-a)/(b-a), 0., 1.)
    return (1.-z)**4 * (1.+z*(4.+z*(10.+20.*z)))


class PairEnergy:
    """Sparse GPU Verlet energies with the archived force-consistent DH core."""
    def __init__(self, world):
        self.w = world
        self.cache = {}
        from .energy_kernel import EnergyKernel
        ref = EnergyKernel(host(world.model.X), world.parameters['binding'],
                           world.parameters['DH'], world.box)
        self.cutoff = ref.dh_cutoff_nm
        self.kappa = ref.kappa_per_nm
        self.prefactor = ref.dh_prefactor_pN_nm2
        self.rmin = ref.dh_minimum_distance_nm
        self.cap = ref.dh_force_cap_pN
        self.shift = ref._dh_cutoff_energy_pN_nm
        self.radius = 10.5  # 8.5 nm exit plus 2 nm Verlet skin
        self.skin = 2.
        self.rest = cp.asarray(world.parameters['binding']['rest_distance_nm'][:world.port_size])
        dock = world.parameters['binding']['docking']
        self.dock_rest = cp.asarray(dock['rest_distance_nm'][:world.port_size])
        self.depth = cp.asarray(dock['depth_kbt'][:world.port_size])
        self.alpha = cp.asarray(dock['inverse_range_nm'][:world.port_size])
        self.pairs = cp.asarray(world.all_pairs)

    def binding(self, d, helix=None):
        h = cp.arange(self.w.port_size) if helix is None else helix
        value = -cp.log1p(math.expm1(8.) * cp.exp(-.5*(d-self.rest[h])**2)*switch(d,4.,6.))
        e = cp.exp(-self.alpha[h]*(d-self.dock_rest[h]))
        return value + self.depth[h]*(e*e-2.*e)*switch(d,1.,2.)

    def allowed(self, i, j):
        result = []
        for port, (a, b) in enumerate((('R','L'), ('L','R'))):
            edge = (i, a, j, b)
            if edge in self.w.bonds or ((i,a) not in self.w.occupied and (j,b) not in self.w.occupied):
                result.extend(range(port*self.w.port_size,(port+1)*self.w.port_size))
        return np.asarray(result, dtype=int)

    def geometry(self, i, j, override=None):
        override = {} if override is None else override
        ca, xa = override.get(i, (self.w.c[i],self.w.xyz[i]))
        cb, xb = override.get(j, (self.w.c[j],self.w.xyz[j]))
        shift = -self.w.box*cp.rint((cb-ca)/self.w.box)
        return xa, xb+shift

    def distances(self, i, j):
        xa, xb = self.geometry(i,j)
        return cp.linalg.norm(xb[self.pairs[:,1]]-xa[self.pairs[:,0]],axis=1)

    def sparse_distances(self, i, j, override=None):
        xa, xb = self.geometry(i,j,override)
        key = (i,j)
        cached = self.cache.get(key)
        rebuild = cached is None
        if cached is not None:
            da = cp.linalg.norm(xa-cached[2],axis=1).max()
            db = cp.linalg.norm(xb-cached[3],axis=1).max()
            rebuild = bool((da+db>self.skin).get())
        if rebuild:
            # Dense search only on list rebuild; force/energy uses sparse pairs.
            square = cp.sum((xa[:,None,:]-xb[None,:,:])**2,axis=2)
            ia,ib = cp.nonzero(square <= self.radius**2)
            cached = (ia,ib,xa.copy(),xb.copy())
            self.cache[key] = cached
        ia,ib = cached[:2]
        return ia,ib,cp.linalg.norm(xb[ib]-xa[ia],axis=1),xa,xb

    def value(self, i, j, override=None):
        if not hasattr(self,'_fused'):self._fused=FusedPairEnergy(self)
        return self._fused.value(i,j,override)

    def minimum_nodes(self, i, j):
        if not hasattr(self,'_fused'):self._fused=FusedPairEnergy(self)
        return self._fused.minimum_nodes(i,j)


@dataclass
class Cluster:
    members: tuple
    C: object
    R: object
    offsets: object
    orientations: object
    nodes: object
    B: object  # noise factor in nm/rad per sqrt(us)
    D: object
    radius: float
    diffusion: float
    mixing: float


class ClockProtocol:
    def __init__(self, world): self.w=world
    def context(self, step):
        dt=getattr(self.w,'fine_dt_ps',5.)
        return SimulationContext(step=step,time=self.w.t_ps+dt*(step%2),dt=dt,temperature=300.,
                                 environment={'Mg_mM':20.})


class Assembly:
    def __init__(self, cfg, out, initial=None, checkpoint=None, *, parameters, criteria, flexible_setup=None):
        cfg={**cfg,'post_dock_relax_ns':float(cfg.get('post_dock_relax_ns',200.))}
        if not math.isfinite(cfg['post_dock_relax_ns']) or cfg['post_dock_relax_ns']<0.:
            raise ValueError('post_dock_relax_ns must be finite and nonnegative')
        self.cfg,self.out = cfg,Path(out)
        self._state_valid=True
        self._advancing=False
        self._last_checkpoint_time_ps=None
        self.out.mkdir(parents=True,exist_ok=True)
        self.started = time.perf_counter()
        self.box = float(cfg['box_nm'])
        self.n = int(cfg['n_units'])
        self.parameters=parameters
        self.criteria=criteria
        self.flexible_setup=flexible_setup
        ports=cfg.get("ports", dict(left=LEFT.tolist(),right=RIGHT.tolist()))
        self.left=np.asarray(ports["left"],dtype=np.int64)
        self.right=np.asarray(ports["right"],dtype=np.int64)
        self.port_size=len(self.left)
        self.all_pairs=np.vstack((np.column_stack((self.right,self.left)),np.column_stack((self.left,self.right))))
        self.device = int(cfg.get('device',0))
        cp.cuda.Device(self.device).use()
        torch.cuda.set_device(self.device)
        torch.set_num_threads(4)
        self.stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        self.stream.use()
        base=BodyModel.from_fmbd_data(cfg['model'],device=f'cuda:{self.device}',dtype=torch.float64)
        if 'ports' not in cfg and base.n_node != 882:
            raise ValueError('The accelerated six-helix preset requires the 882-node body model')
        if self.all_pairs.min()<0 or self.all_pairs.max()>=base.n_node:
            raise ValueError("Port index outside the supplied body model")
        self.model=replace(base,respod_psi=None,respod_ou_rho=None,respod_ou_sigma=None,closure_dt_ps=None)
        self.X=cupy_tensor(self.model.X)
        self.phi=cupy_tensor(self.model.phi_pos).reshape(self.model.n_node*3,self.model.n_mode)
        self.t_ps=0.
        self.bonds=set();self.occupied=set();self.full_since={};self.release_since={}
        self.post_dock_relaxation={}
        self.stable_docking=None
        if 'stable_binding' in self.criteria:
            from FMBD.assembly.stable_binding import StableBindingController
            self.stable_docking=StableBindingController(self,self.criteria['stable_binding'])
        self.active=set();self.active_groups=[];self.clusters={}
        self.stats=dict(mc_sweeps=0,mc_attempts=0,mc_accepted=0,buffer_sweeps=0,
                        fpt_events=0,fmbd_steps=0,max_fmbd_groups=0,
                        mc_sweeps_while_fmbd=0,rigidifications=0,reactivations=0)
        self.epoch_steps=0;self.last_sample_steps=0;self.next_mc_output_ps=0.
        self.sim=None;self.membership=None;self.trial_step=0
        self.resident=None;self.resident_enabled=('ports' not in cfg);self.resident_phase=0
        self.resident_buffer_steps=0
        self.rng=ReplayableGPUGenerator(int(cfg['seed']))
        self.torch_rng=torch.Generator(device=f'cuda:{self.device}').manual_seed(int(cfg['seed'])+1)
        if initial is None and 'ports' in cfg:
            raise ValueError('Explicit topology requires a validated initial q/R/c state')
        if initial is None:
            from scipy.spatial.transform import Rotation
            r=np.random.default_rng(int(cfg['seed']))
            centers=[]
            while len(centers)<self.n:
                c=r.uniform(0.,self.box,3)
                if all(np.linalg.norm((c-v)-self.box*np.rint((c-v)/self.box))>65. for v in centers):centers.append(c)
            initial=dict(c=np.array(centers),R=Rotation.random(self.n,random_state=r).as_matrix(),
                         q=np.zeros((self.n,self.model.n_mode)))
        self.c=cp.asarray(initial['c'],dtype=cp.float64).copy()
        self.R=cp.asarray(initial['R'],dtype=cp.float64).copy()
        self.q=cp.asarray(initial['q'],dtype=cp.float64).copy()
        if self.c.shape!=(self.n,3) or self.R.shape!=(self.n,3,3) or self.q.shape!=(self.n,self.model.n_mode):
            raise ValueError('Initial q/R/c dimensions differ from the body model/count')
        if not all(bool(cp.isfinite(x).all().get()) for x in (self.c,self.R,self.q)):
            raise ValueError('Initial state must be finite')
        if (float(cp.abs(self.R@self.R.transpose(0,2,1)-cp.eye(3)).max().get())>1.e-8 or
                bool(cp.any(cp.linalg.det(self.R)<=0.).get())):
            raise ValueError('Initial rotations must belong to SO(3)')
        self.y=self.X[None]+(self.q@self.phi.T).reshape(self.n,self.model.n_node,3)
        self.xyz=cp.einsum('nij,nkj->nki',self.R,self.y)+self.c[:,None]
        self.body_radii=cp.linalg.norm(self.y,axis=2).max(axis=1)
        self._broad_lower=cp.empty((self.n,self.n),dtype=cp.float64)
        self._pair_i,self._pair_j=np.triu_indices(self.n,k=1)
        self.energy=PairEnergy(self)
        self.fpt=ResidentFPT(device=self.device)
        mod=cp.RawModule(code=POSE_CUDA,options=('--std=c++11','--fmad=false'))
        self.propose=mod.get_function('proposal');self.rotate_walk=mod.get_function('rotate_walk')
        self._broad_phase=mod.get_function('broad_phase')
        for i in range(self.n):self.clusters[i]=self.make_cluster((i,))
        if checkpoint is not None:self.restore(checkpoint)
        self.log=(self.out/'process.log').open('a',encoding='utf-8',buffering=1)
        self.events=(self.out/'events.jsonl').open('a',encoding='utf-8',buffering=1)
        self.frames=(self.out/'frame_times.csv').open('w',encoding='utf-8',newline='',buffering=1)
        self.frame_csv=csv.writer(self.frames)
        self.frame_csv.writerow(['frame','time_ps','time_us','phase','active_groups','n_clusters','wall_time'])
        self.dcd=LiveDCDFile(self.out/'trajectory.dcd',self.n*self.model.n_node,self.box)
        self._dcd_publisher=LiveDCDPublisher(self.dcd,
            min_interval_s=self.cfg.get('dcd_publish_min_interval_s',60.),
            copy_budget_fraction=self.cfg.get('dcd_copy_budget_fraction',.05))
        self.last_publish_wall=0.
        self.event('start',config=cfg,restart=checkpoint is not None)
        self.snapshot('initial')
        self.write_structure(self.out/'system.cif')
        self.save_checkpoint()

    def event(self,kind,**details):
        value=dict(event=kind,time_ps=self.t_ps,time_us=self.t_ps/1.e6,wall_time=now(),
                   wall_elapsed_s=time.perf_counter()-self.started,**details)
        self.events.write(json.dumps(value,allow_nan=False)+'\n')
        self.log.write(f"{now()} t={self.t_ps/1.e6:.9f}us {kind} {json.dumps(details)} wall={value['wall_elapsed_s']:.2f}s\n")

    def make_cluster(self,members):
        members=tuple(sorted(members));idx=cp.asarray(members)
        centers=host(self.c[idx]);rot=host(self.R[idx])
        origin=centers.mean(axis=0)
        zlocal=host(self.model.Z_rigid)
        Z=np.zeros((6,6))
        for c,R in zip(centers,rot):
            T=np.zeros((6,6));T[:3,:3]=R;T[3:,3:]=R
            G=np.eye(6);G[:3,3:]=-skew(c-origin)
            Z+=G.T@T@zlocal@T.T@G
        mu=np.linalg.inv(Z);D=KBT*mu*1.e6
        cross=D[:3,3:]
        drift=np.array([cross[2,1]-cross[1,2],cross[0,2]-cross[2,0],cross[1,0]-cross[0,1]])
        center=np.linalg.solve(np.trace(D[3:,3:])*np.eye(3)-D[3:,3:],drift)
        T=np.eye(6);T[:3,3:]=-skew(center)
        D=T@D@T.T;D=.5*(D+D.T);origin+=center
        C=cp.asarray(origin);offsets=self.c[idx]-C
        nodes=self.xyz[idx]-C
        radius=float(cp.linalg.norm(nodes,axis=2).max().get())
        eig=np.linalg.eigvalsh(D[3:,3:])
        return Cluster(members,C,cp.eye(3),offsets,self.R[idx].copy(),nodes,
                       cp.asarray(np.linalg.cholesky(2.*D)),cp.asarray(D),radius,
                       float(np.trace(D[:3,:3])/3.),float(-math.log(.001)/eig[:2].sum()))

    def put_cluster(self,cl,C,R,*,preserve_energy_cache=False):
        engine=getattr(self,'_batched_mc',None)
        if not preserve_energy_cache and hasattr(engine,'current_energy'):engine.current_energy.clear()
        if hasattr(self,'_resident_cluster'):self._resident_cluster.invalidate()
        # Preserve views into the packed MC layout when one is attached.
        cl.C[...]=C;cl.R[...]=R
        idx=cp.asarray(cl.members)
        self.c[idx]=cl.offsets@R.T+C
        self.R[idx]=cp.einsum('ij,njk->nik',R,cl.orientations)
        self.xyz[idx]=cp.einsum('ij,nkj->nki',R,cl.nodes)+C

    def cluster_of(self):
        return {i:k for k,cl in self.clusters.items() for i in cl.members}

    def eligible_ports(self,i,j):
        for port,(a,b) in enumerate((('R','L'),('L','R'))):
            if (i,a) not in self.occupied and (j,b) not in self.occupied:
                yield port,a,b

    def metrics(self):
        owner=self.cluster_of();edges=[];triggers=[];gap=math.inf;details=[]
        signature=tuple((k,id(cl)) for k,cl in self.clusters.items())
        if getattr(self,'_internal_screen_signature',None)!=signature:
            self._internal_screen_signature=signature;self._internal_screen=set()
            # Include reference origins as well as physical nodes: periodic
            # images in PairEnergy.geometry are selected by body origins.
            self._internal_cacheable={k for k,cl in self.clusters.items()
                if len(cl.members)>1 and cl.radius<self.box*.24 and
                float(cp.linalg.norm(cl.offsets,axis=1).max().get())<self.box*.24}
        # Radii are local-frame shape data: rigid MC does not invalidate them.
        # A single GPU launch and download replace per-pair norm/get calls.
        self._broad_phase(((self.n*self.n+127)//128,),(128,),
            (self.c,self.R,self.body_radii,self._broad_lower,np.int32(self.n),np.float64(self.box)))
        lower=cp.asnumpy(self._broad_lower)[self._pair_i,self._pair_j]
        owners=np.fromiter((owner[i] for i in range(self.n)),dtype=np.int64,count=self.n)
        far=lower>8.5
        between=owners[self._pair_i]!=owners[self._pair_j]
        gap=float(np.min(lower[far & between],initial=np.inf))
        for k in np.flatnonzero(~far):
            i,j=int(self._pair_i[k]),int(self._pair_j[k])
            # A compact rigid MC cluster cannot change its internal port
            # distances. Recheck on topology/port changes or in flexible FMBD.
            internal=owner[i]==owner[j] and i not in self.active and j not in self.active
            cl=self.clusters[owner[i]]
            cacheable=internal and owner[i] in self._internal_cacheable
            key=(i,j,tuple(self.eligible_ports(i,j)))
            if cacheable and key in self._internal_screen:continue
            if owner[i]!=owner[j]:
                dnode=self.energy.minimum_nodes(i,j)
                gap=min(gap,dnode)
                guard=8.5 if (i in self.active or j in self.active) else 7.
                if dnode<=guard:edges.append((owner[i],owner[j]))
            lengths=host(self.energy.distances(i,j))
            for port,a,b in self.eligible_ports(i,j):
                d=lengths[port*self.port_size:(port+1)*self.port_size]
                details.append((i,j,port,a,b,d))
                if float(d.min())<=self.cfg['handoff_nm']:
                    triggers.append((owner[i],owner[j]))
            if cacheable and not any(float(x[5].min())<=self.cfg['handoff_nm']+1.e-8
                                     for x in details if x[0]==i and x[1]==j):
                self._internal_screen.add(key)
        return edges,triggers,gap,details

    def route(self):
        edges,triggers,gap,details=self.metrics()
        owner=self.cluster_of()
        # New-contact links are always included even for an enclosing-sphere edge case.
        cc=components(list(self.clusters),edges+triggers)
        trigger_ids={i for e in triggers for i in e}
        groups=[]
        for part in cc:
            members=tuple(sorted(i for k in part for i in self.clusters[k].members))
            was_active=any(i in self.active for i in members)
            internal_not_docked=was_active and len(part)==1 and not self.ready_to_freeze(members)
            if (any(k in trigger_ids for k in part) or (len(part)>1 and was_active) or
                    internal_not_docked or self.relaxation_pending(members)):
                groups.append(members)
        active={i for g in groups for i in g}
        if active!=self.active or groups!=self.active_groups:
            # Rebase a component coherently across the periodic boundary before FMBD.
            for group in groups:
                anchor=self.c[group[0]].copy()
                group_keys=sorted({owner[i] for i in group})
                for k in group_keys:
                    cl=self.clusters[k]
                    shift=-self.box*cp.rint((self.c[cl.members[0]]-anchor)/self.box)
                    if bool(cp.any(shift).get()):
                        ids=cp.asarray(cl.members)
                        self.c[ids]+=shift;self.xyz[ids]+=shift;cl.C+=shift
            released=self.active-active
            for k,cl in list(self.clusters.items()):
                if any(i in released for i in cl.members):
                    self.clusters[k]=self.make_cluster(cl.members)
                    self.stats['rigidifications']+=1
                    completed=[]
                    for key,row in list(self.post_dock_relaxation.items()):
                        i,_,j,_=row['bond']
                        if i in cl.members and j in cl.members:
                            completed.append(dict(bond=row['bond'],
                                elapsed_ns=(self.t_ps-row['started_ps'])/1000.,
                                required_ns=(row['until_ps']-row['started_ps'])/1000.))
                            del self.post_dock_relaxation[key]
                    if completed:
                        self.event('post_dock_relaxation_completed',members=list(cl.members),
                                   relaxations=completed)
            self.event('routing',previous_groups=self.active_groups,groups=groups,
                       mc_clusters=[list(c.members) for c in self.clusters.values() if not any(i in active for i in c.members)])
            self.stats['reactivations']+=len(active-self.active)
            self.active,self.active_groups=active,groups
            self.membership=None
            self.stats['max_fmbd_groups']=max(self.stats['max_fmbd_groups'],len(groups))
        return gap,details

    def relaxation_pending(self,members):
        selected=set(members)
        return any(row['bond'][0] in selected and row['bond'][2] in selected and
                   self.t_ps<row['until_ps']-1.e-6
                   for row in self.post_dock_relaxation.values())

    def relaxation_status(self):
        return [dict(bond=row['bond'],started_time_us=row['started_ps']/1.e6,
                     until_time_us=row['until_ps']/1.e6,
                     remaining_ns=max(0.,(row['until_ps']-self.t_ps)/1000.))
                for _,row in sorted(self.post_dock_relaxation.items())]

    def ready_to_freeze(self,members):
        if getattr(self,'stable_docking',None) is not None:
            return self.stable_docking.ready_to_freeze(members)
        if self.relaxation_pending(members):return False
        bounds=cp.asarray(self.criteria['per_pair_upper_nm'])
        selected=set(members)
        for i,a,j,b in self.bonds:
            if i not in selected or j not in selected:continue
            port=0 if a=='R' else 1
            d=self.energy.distances(i,j)[port*self.port_size:(port+1)*self.port_size]
            good=cp.all(d<=bounds)
            if self.criteria['binding_energy_upper_kBT'] is not None:
                good=good & (self.energy.binding(d).sum()<=self.criteria['binding_energy_upper_kBT'])
            if not bool(good.get()):return False
        return True

    def build_fmbd(self):
        signature=(tuple(self.active_groups),tuple(sorted(self.bonds)))
        if signature==self.membership:return
        system=FMBDSystem()
        use_views=bool(self.cfg.get('fmbd_execution','eager')=='cuda_graph' and
                       getattr(self,'fmbd_world_views',True))
        self._fmbd_bound_views={}
        for i in sorted(self.active):
            state={field:torch_tensor(getattr(self,field)[i] if use_views else getattr(self,field)[i].copy())
                   for field in ('q','R','c')}
            body=Body(self.model,BodyState(**state),
                     dynamics=DynamicsOptions(pose_brownian=True,modal_brownian=True))
            system.add_body(f'u{i}',body)
            if use_views:self._fmbd_bound_views[f'u{i}']={**state,
                'y':torch_tensor(self.y[i]),'x':torch_tensor(self.xyz[i])}
        internal_force=None
        if self.flexible_setup is not None:
            internal_force=self.flexible_setup(self,system)
        else:
            rows=[];rest=[];dockrest=[];depth=[];alpha=[]
            for group in self.active_groups:
                for ii,i in enumerate(group):
                    for j in group[ii+1:]:
                        allowed=self.energy.allowed(i,j)
                        for p in allowed:
                            a,b=self.all_pairs[p];h=p%self.port_size
                            rows.append((f'u{i}',int(a),f'u{j}',int(b)))
                            rest.append(self.parameters['binding']['rest_distance_nm'][h])
                            dock=self.parameters['binding']['docking']
                            dockrest.append(dock['rest_distance_nm'][h]);depth.append(dock['depth_kbt'][h]);alpha.append(dock['inverse_range_nm'][h])
                        excluded=self.all_pairs[allowed].tolist()
                        system.add_interaction(DebyeHuckelInteraction(f'u{i}',f'u{j}',charge=.7,
                            temperature=300.,rebuild_check_every=1,excluded_pairs=excluded,name=f'DH_{i}_{j}'))
            if rows:
                system.add_interaction(CalibratedCaptureInteraction(rows,rest_distance_nm=rest,
                    depth_kbt=8.,width_nm=1.,temperature=300.,switch_on_nm=4.,cutoff_nm=6.,
                    docking=DockingMorseParameters(dockrest,depth,alpha,1.,2.)))
        integrator=OverdampedFMBDIntegrator(5.,IntegratorOptions(scheme='euler_brownian',internal_scheme='nma'),generator=self.torch_rng)
        self.sim=Simulation(system,ClockProtocol(self),integrator,internal_force_model=internal_force)
        self.sim.initialize();self.trial_step=0;self.membership=signature
        self._fmbd_graph=None
        if self.cfg.get('fmbd_execution','eager')=='cuda_graph':
            from FMBD.cuda_graph import CUDAGraphRunner
            outputs=({name:{field:row[field] for field in ('y','x')}
                      for name,row in self._fmbd_bound_views.items()} if use_views else None)
            self._fmbd_graph=CUDAGraphRunner(self.sim,geometry_outputs=outputs)
        self._fmbd_sync_indices=cp.asarray(sorted(self.active),dtype=cp.int32)
        self.event('fmbd_system_built',groups=self.active_groups,n_bodies=len(self.active),n_modes=self.model.n_mode,
                   pose_brownian=True,modal_brownian=True,OU=False)

    def sync_fmbd(self):
        engine=getattr(self,'_batched_mc',None)
        if hasattr(engine,'current_energy'):engine.current_energy.clear()
        if hasattr(self,'_resident_cluster'):self._resident_cluster.invalidate()
        bindings=getattr(self,'_fmbd_bound_views',{})
        shared=bool(bindings) and bindings.keys()==self.sim.system.bodies.keys() and all(
            getattr(body.state if field in ('q','R','c') else body.reconstruction,field).data_ptr()==target.data_ptr()
            for name,body in self.sim.system.bodies.items() for field,target in bindings[name].items())
        # Observers/diagnostic eager steps may replace state or geometry.
        # Fall back to the original copies if ANY registered view detached.
        if not shared:
            for name,body in self.sim.system.bodies.items():
                i=int(name[1:]);self.c[i]=cupy_tensor(body.state.c);self.R[i]=cupy_tensor(body.state.R)
                self.q[i]=cupy_tensor(body.state.q);self.y[i]=cupy_tensor(body.reconstruction.y)
                self.xyz[i]=cupy_tensor(body.reconstruction.x)
        # Flexible shape changes invalidate the corresponding radius cache.
        idx=getattr(self,'_fmbd_sync_indices',None)
        if idx is None:idx=cp.asarray(sorted(self.active),dtype=cp.int32)
        if idx.size:self.body_radii[idx]=cp.linalg.norm(self.y[idx],axis=2).max(axis=1)

    def advance_fmbd(self,common_dt_ps=10.):
        self.resident=None;self.resident_enabled=False
        self.build_fmbd()
        self.fine_dt_ps=common_dt_ps/2.
        self.sim.integrator.dt=self.fine_dt_ps
        graph=getattr(self,'_fmbd_graph',None)
        if graph is not None:
            graph.advance(2)
            self.trial_step+=2
            self.stats['fmbd_steps']+=2;self.epoch_steps+=2
        else:
            for _ in range(2):
                self.sim.step(self.trial_step);self.trial_step+=1
                self.stats['fmbd_steps']+=1;self.epoch_steps+=1
        self.sync_fmbd()

    def advance_singleton_search(self,end_ps):
        """Reuse the measured GPU packet kernels for the initial dilute search.

        The archived BUFFER gate remains 5nm (an internal early pause). Its
        DMC is then continued on-device to the configured handoff. No pose is
        selected or rotated to encourage binding. Only the original q=0,
        identical-singleton problem is dispatched here, never a rigid aggregate.
        """
        # The legacy singleton BUFFER stores all pair bounds in 48 KiB shared
        # memory and is limited to 48 bodies. Larger cohorts use the general
        # resident cluster MC/FPT path from the initial all-monomer state.
        if self.model.n_node!=882 or 'ports' in self.cfg or self.n>48 or not self.resident_enabled or self.bonds or bool(cp.any(self.q!=0.).get()):return False
        engine=getattr(self,'_batched_mc',None)
        if hasattr(engine,'current_energy'):engine.current_energy.clear()
        if self.resident is None:
            from .energy_kernel import EnergyKernel
            energy=EnergyKernel(host(self.model.X),self.parameters['binding'],self.parameters['DH'],self.box)
            B=host(self.model.mu_rigid@self.model.S_rigid)*1000.
            e=ResidentSearch(host(self.c),host(self.R),energy,B,seed=self.cfg['seed'],
                clocks=np.array([self.t_ps/1.e6]),phases=np.array([self.resident_phase],np.int32),
                device=self.device,buffer_packets=64,dmc_sweeps=500,end_time_us=end_ps/1.e6)
            e.rng=self.rng
            e.dmc.params[15]=self.cfg['handoff_nm']
            e.buffer_steps[:]=self.resident_buffer_steps
            self.resident=e
        e=self.resident
        before={k:int(getattr(e,k)[0].get()) for k in ('dmc_steps','attempts','accepted','buffer_steps')}
        fpt_before=int(e.far.fpt_events[0].get())
        e.cycle()
        while int(e.phases[0].get())==7:
            e.far.advance_rotations(e.c,e.R,e.clocks,e.phases,e.rng,bursts=1)
        self.c[:]=e.c[0];self.R[:]=e.R[0]
        self.xyz=cp.einsum('nij,nkj->nki',self.R,self.y)+self.c[:,None]
        if int(e.phases[0].get())==3:
            minimum=math.inf
            for i in range(self.n):
                for j in range(i+1,self.n):
                    minimum=min(minimum,float(self.energy.distances(i,j).min().get()))
            if minimum>self.cfg['handoff_nm']:
                e.phases[:]=2
                remaining=max(0.,end_ps/1.e6-float(e.clocks[0].get()))
                K=min(500,int(min(.005,remaining)/1.e-5+1.e-8))
                if K:
                    eta=cp.ascontiguousarray(e.rng.standard_normal((K,1,self.n,6))@e.B.T*math.sqrt(1.e-5))
                    keys=e.rng.random_sample((K,1,self.n))
                    order=cp.ascontiguousarray(cp.argsort(keys,axis=-1).astype(cp.int32))
                    logu=cp.log(cp.maximum(e.rng.random_sample(keys.shape),np.finfo(float).tiny))
                    result=e.dmc.run(e.c,e.R,eta,order,logu,phase=e.phases)
                    if bool(cp.any(result['status']).get()):raise RuntimeError('Incomplete resident DMC packet')
                    count=result['completed_sweeps'].astype(cp.int64)
                    e.dmc_steps+=count;e.clocks+=count*1.e-5
                    e.attempts+=result['stats'][:,0];e.accepted+=result['stats'][:,1]
                else:
                    # Less than one 10ps sweep remains. The generic MC path
                    # performs the last partial interval without a fresh stream.
                    self.resident_enabled=False
        self.c[:]=e.c[0];self.R[:]=e.R[0]
        self.xyz=cp.einsum('nij,nkj->nki',self.R,self.y)+self.c[:,None]
        self.t_ps=float(e.clocks[0].get())*1.e6
        self.resident_phase=int(e.phases[0].get())
        self.resident_buffer_steps=int(e.buffer_steps[0].get())
        for source,target in [('dmc_steps','mc_sweeps'),('attempts','mc_attempts'),
                              ('accepted','mc_accepted'),('buffer_steps','buffer_sweeps')]:
            self.stats[target]+=int(getattr(e,source)[0].get())-before[source]
        self.stats['fpt_events']+=int(e.far.fpt_events[0].get())-fpt_before
        for cl in self.clusters.values():
            i=cl.members[0]
            rotation=self.R[i]@cl.orientations[0].T
            cl.C[...]=self.c[i]-cl.offsets[0]@rotation.T;cl.R[...]=rotation
        return True

    def mc_diffusion_bound(self):
        if 'ports' not in self.cfg:return 154.4038628574113
        return max(float(cp.linalg.eigvalsh(cl.D[:3,:3])[-1].get()) for cl in self.clusters.values())

    def advance_mc(self,h_us):
        if self.cfg.get('mc_backend')=='gpu_resident_cluster_packets':
            if not hasattr(self,'_resident_cluster'):self._resident_cluster=ResidentClusterMC(self,POSE_CUDA)
            out=self._resident_cluster.advance(steps=1,fixed_h=h_us,events=False)
            self._record_mc_packet(out)
            return
        # Remote moves and all old/new pair bounds are handled in GPU batches.
        # Potentially interacting moves retain the original sequential MH.
        if not hasattr(self,'_batched_mc'):
            self._batched_mc=BatchedRigidMC(self,POSE_CUDA)
        self._batched_mc.advance(h_us)

    def _record_mc_packet(self,out):
        for source,target in (('steps','mc_sweeps'),('attempts','mc_attempts'),('accepted','mc_accepted')):
            self.stats[target]+=out[source]
        if self.active:self.stats['mc_sweeps_while_fmbd']+=out['steps']

    def advance_mc_packet(self,end_ps):
        """Stop at the first endpoint handoff, FPT opportunity or output time."""
        if not hasattr(self,'_resident_cluster'):self._resident_cluster=ResidentClusterMC(self,POSE_CUDA)
        runner=self._resident_cluster
        devices=self.cfg.get('mc_prefetch_devices')
        if devices is not None:
            from .mc_prefetch import PrefetchedClusterMC
            devices=tuple(int(d) for d in devices)
            if not devices or devices[0]!=self.device:
                raise ValueError('mc_prefetch_devices must start with the authoritative device')
            runner.layout()
            cached=getattr(self,'_prefetched_cluster',None)
            if (cached is None or cached.engines[0] is not runner or
                    cached.layout_signatures[0]!=runner.signature or
                    tuple(cached.devices)!=devices or
                    cached.chunk_steps!=int(self.cfg.get('mc_prefetch_chunk_steps',32))):
                if cached is not None:cached.close()
                cached=PrefetchedClusterMC.from_engine(runner,devices,
                    chunk_steps=int(self.cfg.get('mc_prefetch_chunk_steps',32)))
                self._prefetched_cluster=cached
                self.event('mc_prefetch_initialized',devices=list(devices),
                    chunk_steps=cached.chunk_steps,replicas=1,
                    commit_gate='bitwise incoming pose/clock/persistent-cache match')
            runner=cached
        out=runner.advance(steps=int(self.cfg.get('mc_packet_steps',64)),
            end_ps=end_ps,output_at=self.next_mc_output_ps)
        self._record_mc_packet(out)
        self.stats['buffer_sweeps']+=out['buffer']
        self.t_ps=out['time_ps']
        if out['reason'] in (1,7):self.route()
        if out['reason']==2 or (out['reason']==7 and not self.active):
            # The original reduction confirms the 110 nm decision boundary.
            if not self.advance_far(end_ps):
                gap=out['gap']
                h=1.e-5 if gap<=8.5 else min(.001,max(1.e-5,(.1*max(.05,gap-6.))**2/(4.*self.mc_diffusion_bound())))
                h=min(h,(end_ps-self.t_ps)/1.e6)
                if h>0.:
                    self.advance_mc(h);self.t_ps+=h*1.e6
                    self.stats['buffer_sweeps']+=int(h>1.e-5)
        return out

    def advance_far(self,end_ps):
        cls=list(self.clusters.values());g=len(cls)
        if not self.active:
            if not hasattr(self,'_batched_mc'):self._batched_mc=BatchedRigidMC(self,POSE_CUDA)
            self._batched_mc.layout(cls)
            C=self._batched_mc.C
        else:
            # Production FPT is called only outside FMBD. Keep the original
            # all-cluster behavior for direct calls with active groups.
            C=cp.stack([c.C for c in cls])
        if not hasattr(self,'_fpt_screen'):self._fpt_screen=FPTScreen(self.box)
        radii,minimum=self._fpt_screen.evaluate(C,cls)
        if minimum<110.:return False
        diffusion=self._fpt_screen.diffusion
        # Copies are needed only for actual FPT moves, never rejected screens.
        C=C.copy()
        R=self._batched_mc.R.copy() if not self.active else cp.stack([c.R for c in cls])
        # Every body has its own diffusion coefficient after aggregation.
        unit=self.fpt.inverse_cdf(self.rng.random_sample((1,g),dtype=cp.float64))
        times=unit*radii[None]**2/diffusion[None]
        winner=cp.argmin(times,axis=1).astype(cp.int32)
        elapsed=float(times.min().get())
        cap=max(0.,(end_ps-self.t_ps)/1.e6)
        if elapsed>cap:elapsed=cap;winner[:]=-1
        u=diffusion[None]*elapsed/radii[None]**2
        moves,_=self.fpt.conditional_positions(radii[None],u,winner,self.rng)
        # Keep archived isotropic center-of-mobility far translation approximation.
        for k,cl in enumerate(cls):
            if elapsed>=cl.mixing:
                quat=self.rng.standard_normal((4,),dtype=cp.float64)
                quat/=cp.linalg.norm(quat)
                x,y,z,w=quat
                R[k]=cp.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                               2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                               2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y))).reshape(3,3)
            elif elapsed>0.:
                remaining=elapsed
                L=cp.linalg.cholesky(2.*cl.D[3:,3:])[None]
                while remaining>1.e-14:
                    h=min(.001,remaining);K=min(512,max(1,int(remaining/h+1.e-9)))
                    noise=self.rng.standard_normal((K,1,3),dtype=cp.float64)
                    rr=cp.ascontiguousarray(R[k:k+1])
                    self.rotate_walk((1,),(32,),(rr,noise,L,np.int32(K),np.int32(1),np.float64(math.sqrt(h))))
                    R[k]=rr[0];remaining-=K*h
            self.put_cluster(cl,cp.mod(C[k]+moves[0,k],self.box),R[k].copy())
        self.t_ps+=elapsed*1.e6;self.stats['fpt_events']+=1
        return True

    def detect_docking(self):
        if getattr(self,'stable_docking',None) is not None:
            return self.stable_docking.detect()
        # FMBD may physically separate a previously registered interface.
        # Its bookkeeping bond is released only after every matching distance
        # exceeds the zero-attraction range plus 2nm for a 10ns dwell.
        for edge in sorted(self.bonds):
            i,a,j,b=edge
            if i not in self.active or j not in self.active:continue
            port=0 if a=='R' else 1
            d=self.energy.distances(i,j)[port*self.port_size:(port+1)*self.port_size]
            key=f'{i}:{a}:{j}:{b}'
            if bool(cp.all(d>8.).get()):
                since=self.release_since.setdefault(key,self.t_ps)
                if self.t_ps-since>=10000.-1.e-6:
                    self.bonds.remove(edge);self.occupied.difference_update(((i,a),(j,b)))
                    self.full_since.pop(key,None);self.release_since.pop(key,None)
                    if self.post_dock_relaxation.pop(key,None) is not None:
                        self.event('post_dock_relaxation_cancelled',bond=list(edge),reason='bond_released')
                    self.event('bond_released',bond=list(edge),distances_nm=host(d).tolist())
                    self.merge_bond_clusters();self.membership=None
            else:self.release_since.pop(key,None)
        bounds=np.asarray(self.criteria['per_pair_upper_nm'])
        for i in range(self.n):
            for j in range(i+1,self.n):
                if i not in self.active or j not in self.active:continue
                lengths=self.energy.distances(i,j)
                for port,a,b in list(self.eligible_ports(i,j)):
                    d=lengths[port*self.port_size:(port+1)*self.port_size]
                    good=bool(cp.all(d<=cp.asarray(bounds)).get())
                    if good and self.criteria['binding_energy_upper_kBT'] is not None:
                        good=float(self.energy.binding(d).sum().get())<=self.criteria['binding_energy_upper_kBT']
                    key=f'{i}:{a}:{j}:{b}'
                    if not good:self.full_since.pop(key,None);continue
                    since=self.full_since.setdefault(key,self.t_ps)
                    if self.t_ps-since < self.criteria['main_dwell_ns']*1000.-1.e-6:continue
                    edge=(i,a,j,b);self.bonds.add(edge);self.occupied.update(((i,a),(j,b)))
                    for timer in list(self.full_since):
                        ti,ta,tj,tb=timer.split(':')
                        if (int(ti),ta) in ((i,a),(j,b)) or (int(tj),tb) in ((i,a),(j,b)):
                            self.full_since.pop(timer,None)
                    self.event('docked',bond=list(edge),distances_nm=host(d).tolist(),dwell_ns=(self.t_ps-since)/1000.)
                    self.merge_bond_clusters()
                    duration_ps=self.cfg['post_dock_relax_ns']*1000.
                    if duration_ps>0.:
                        self.post_dock_relaxation[key]=dict(bond=list(edge),started_ps=self.t_ps,
                                                           until_ps=self.t_ps+duration_ps)
                        members=self.clusters[self.cluster_of()[i]].members
                        self.event('post_dock_relaxation_started',bond=list(edge),members=list(members),
                                   duration_ns=self.cfg['post_dock_relax_ns'],
                                   until_time_us=(self.t_ps+duration_ps)/1.e6)
                    self.membership=None

    def merge_bond_clusters(self):
        parts=components(range(self.n),[(a,b) for a,_,b,_ in self.bonds])
        old={c.members:c for c in self.clusters.values()}
        self.clusters={p[0]:old[p] if p in old else self.make_cluster(p) for p in parts}

    def output_system(self):
        # Output-only clones differ in chain metadata, not mechanics. A batch
        # would stack 94 copies of the same 174 MB basis just to write a CIF.
        # Scalar reconstruction shares the original basis and preserves every
        # body's chain metadata without a multi-gigabyte temporary allocation.
        system=FMBDSystem(batch_bodies=False)
        for i in range(self.n):
            metadata=dict(self.model.metadata)
            if metadata.get('snupy_topology') is not None:
                metadata['snupy_topology']={**metadata['snupy_topology'],'chain_id':chr(65+i%26)}
            model=replace(self.model,metadata=metadata)
            system.add_body(f'u{i}',Body(model,BodyState(torch_tensor(self.q[i]),torch_tensor(self.R[i]),torch_tensor(self.c[i]))))
        system.reconstruct_all();return system

    def write_structure(self,path):
        bonds=[]
        for i,a,j,b in self.bonds:
            aa=self.right if a=='R' else self.left;bb=self.right if b=='R' else self.left
            bonds += [InterBodyBond(f'u{i}',int(na),f'u{j}',int(nb)) for na,nb in zip(aa,bb)]
        sim=type('Output',(),{'system':self.output_system()})()
        context=type('Context',(),{'environment':{'box_nm':self.cfg['box_nm']}})()
        MMCIFTopologyWriter(path,inter_body_bonds=bonds).on_start(sim,context)

    def snapshot(self,phase):
        self.dcd.append(host(self.xyz).reshape(-1,3))
        if phase=='initial':
            self.dcd.publish();self.last_publish_wall=time.perf_counter()
        elif phase!='final':
            self._dcd_publisher.request()
        self.frame_csv.writerow([self.dcd.frame_count-1,self.t_ps,self.t_ps/1.e6,phase,
                                len(self.active_groups),len(self.clusters),now()])
        value=dict(dcd_publication=self._dcd_publisher.status,
            status='stopped' if phase=='final' else 'running',updated_at=now(),time_us=self.t_ps/1.e6,phase=phase,
            active_groups=[list(g) for g in self.active_groups],
            post_dock_relaxation=self.relaxation_status(),
            clusters=[dict(members=list(c.members),free_ports=sum((i,p) not in self.occupied for i in c.members for p in ('L','R')),
                           diffusion_nm2_per_us=c.diffusion) for c in self.clusters.values()],
            bonds=[list(b) for b in sorted(self.bonds)],stats=self.stats,
            wall_elapsed_s=time.perf_counter()-self.started)
        atomic_json(self.out/'progress.json',value)
        self.log.write(f"{now()} t={self.t_ps/1.e6:.9f}us phase={phase} clusters={len(self.clusters)} FMBD={self.active_groups} bonds={len(self.bonds)} wall={value['wall_elapsed_s']:.2f}s\n")

    def save_checkpoint(self):
        if not getattr(self,'_state_valid',True) or getattr(self,'_advancing',False):
            raise RuntimeError('Cannot checkpoint an incomplete assembly interval; the last consistent checkpoint is preserved')
        data=dict(config=self.cfg,time_ps=self.t_ps,c=host(self.c),R=host(self.R),q=host(self.q),
            bonds=list(self.bonds),occupied=list(self.occupied),full_since=self.full_since,
            release_since=self.release_since,
            post_dock_relaxation=self.post_dock_relaxation,
            active=list(self.active),active_groups=self.active_groups,stats=self.stats,
            epoch_steps=self.epoch_steps,last_sample_steps=self.last_sample_steps,
            next_mc_output_ps=self.next_mc_output_ps,rng_state=self.rng.state_dict(),
            torch_rng=self.torch_rng.get_state(),clusters=[],
            resident_enabled=self.resident_enabled,resident_phase=self.resident_phase,
            resident_buffer_steps=self.resident_buffer_steps)
        for cl in self.clusters.values():
            d=dict(members=cl.members,radius=cl.radius,diffusion=cl.diffusion,mixing=cl.mixing)
            for key in ('C','R','offsets','orientations','nodes','B','D'):d[key]=host(getattr(cl,key))
            data['clusters'].append(d)
        if getattr(self,'stable_docking',None) is not None:
            data['stable_binding_state']=self.stable_docking.history.state_dict()
        path=self.out/'restart.pt';tmp=path.with_name(path.name+'.tmp')
        torch.save(data,tmp);os.replace(tmp,path)
        self._last_checkpoint_time_ps=float(self.t_ps)

    def restore(self,path):
        # A manually restored instance may still hold an older packed layout.
        if hasattr(self,'_batched_mc'):del self._batched_mc
        if hasattr(self,'_fpt_screen'):del self._fpt_screen
        if hasattr(self,'_resident_cluster'):del self._resident_cluster
        self._internal_screen_signature=None
        data=torch.load(path,map_location='cpu',weights_only=False)
        for k in ('n_units','box_nm','handoff_nm'):
            if data['config'][k]!=self.cfg[k]:raise ValueError(f'Restart setting changed: {k}')
        # The public facade validates model identity (including relocated files),
        # the fixed physical preset and checkpoint policy before construction.
        self.t_ps=float(data['time_ps'])
        for k in ('c','R','q'):getattr(self,k)[:]=cp.asarray(data[k])
        if self.c.shape!=(self.n,3) or self.R.shape!=(self.n,3,3) or self.q.shape!=(self.n,self.model.n_mode):
            raise ValueError('Initial q/R/c dimensions differ from the body model/count')
        if not all(bool(cp.isfinite(x).all().get()) for x in (self.c,self.R,self.q)):
            raise ValueError('Initial state must be finite')
        if (float(cp.abs(self.R@self.R.transpose(0,2,1)-cp.eye(3)).max().get())>1.e-8 or
                bool(cp.any(cp.linalg.det(self.R)<=0.).get())):
            raise ValueError('Initial rotations must belong to SO(3)')
        self.y=self.X[None]+(self.q@self.phi.T).reshape(self.n,self.model.n_node,3)
        self.xyz=cp.einsum('nij,nkj->nki',self.R,self.y)+self.c[:,None]
        self.body_radii=cp.linalg.norm(self.y,axis=2).max(axis=1)
        self.bonds={tuple(x) for x in data['bonds']};self.occupied={tuple(x) for x in data['occupied']}
        self.active=set(data['active']);self.active_groups=[tuple(x) for x in data['active_groups']]
        self.full_since=data['full_since'];self.release_since=data.get('release_since',{});self.stats=data['stats']
        # Legacy checkpoints have no pending hold; existing rigid bonds are not
        # relaxed retroactively. New checkpoints preserve physical deadlines.
        self.post_dock_relaxation=data.get('post_dock_relaxation',{})
        if getattr(self,'stable_docking',None) is not None:
            if 'stable_binding_state' not in data:
                raise ValueError('Stable-binding checkpoint is missing rolling-window history')
            self.stable_docking.history.load_state_dict(data['stable_binding_state'])
        for k in ('resident_enabled','resident_phase','resident_buffer_steps'):
            if k in data:setattr(self,k,data[k])
        if self.resident_phase==4 and (self.cfg['end_us'] is None or self.t_ps<float(self.cfg['end_us'])*1.e6):
            # Re-evaluate the saved geometry after extending an old time limit.
            self.resident_phase=1
        for k in ('epoch_steps','last_sample_steps','next_mc_output_ps'):setattr(self,k,data[k])
        self.clusters={}
        for row in data['clusters']:
            row=dict(row)
            for k in ('C','R','offsets','orientations','nodes','B','D'):row[k]=cp.asarray(row[k])
            cl=Cluster(**row);self.clusters[cl.members[0]]=cl
        self.rng=ReplayableGPUGenerator(int(self.cfg['seed']),history=data.get('rng_history'),
                                       state=data.get('rng_state'))
        self.torch_rng.set_state(data['torch_rng']);self.membership=None
        self._state_valid=True;self._advancing=False
        self._last_checkpoint_time_ps=float(self.t_ps)

    def run(self, *, max_intervals=None):
        if not getattr(self,'_state_valid',True):
            raise RuntimeError('Cannot continue a partial assembly state; resume the last consistent checkpoint')
        self._advancing=False
        end_ps=math.inf if self.cfg['end_us'] is None else float(self.cfg['end_us'])*1.e6
        reason='time_reached';last_wall_output=last_checkpoint=time.perf_counter()
        intervals=0;route_hint=None
        # Disposable, run-local reuse only. A reason-0 resident endpoint has
        # already screened ALL free native ports at this committed pose.
        # Never carry this certificate across a new run(), any output hook,
        # checkpoint hook, topology/FPT transition, or flexible interval.
        reuse_route=bool(getattr(self,'reuse_mc_route',getattr(self,'n',0)>=16))
        if reuse_route and not hasattr(self,'route_reuse_counters'):
            self.route_reuse_counters=dict(certified=0,reused=0)
        try:
            while self.t_ps<end_ps-1.e-6:
                if max_intervals is not None and intervals>=max_intervals:
                    reason='requested_interval_limit';break
                wall_limit=self.cfg.get('wall_limit_s')
                if wall_limit is not None and time.perf_counter()-self.started>=wall_limit:
                    reason='wall_limit';break
                if (self.out/'stop_requested.txt').exists():reason='user_stop';break
                if route_hint is not None and not self.active and getattr(self,'reuse_mc_route',reuse_route):
                    gap=route_hint;self.route_reuse_counters['reused']+=1
                else:
                    gap,_=self.route()
                route_hint=None
                interval_start_ps=self.t_ps
                # MC, FMBD, the common clock, and topology must commit as one
                # interval. A failure may leave device arrays partially moved.
                self._advancing=True
                if self.active:
                    common_dt=min(10.,end_ps-self.t_ps)
                    # All state in this interval starts at the same physical time.
                    # MC clusters outside the 7/8.5nm guard have no force coupling.
                    self.advance_mc(common_dt/1.e6)
                    self.advance_fmbd(common_dt)
                    self.t_ps+=common_dt
                    if getattr(self,'stable_docking',None) is not None:
                        # The next loop routes this committed state before
                        # any further integration; do not duplicate that scan.
                        self.detect_docking()
                    if self.epoch_steps-self.last_sample_steps>=500:
                        if getattr(self,'stable_docking',None) is None:
                            self.detect_docking();self.route()
                        self._advancing=False
                        self.snapshot('FMBD');self.last_sample_steps=self.epoch_steps
                    self._advancing=False
                else:
                    # gap<=8.5 is an actual cross-cluster node distance (the
                    # broad-only entries are strictly >8.5). Such a pair forces
                    # the global FPT protection radius below 110 nm, so the
                    # old advance_far call would return False without RNG draws.
                    if not self.advance_singleton_search(end_ps):
                        if self.cfg.get('mc_backend')=='gpu_resident_cluster_packets':
                            packet=self.advance_mc_packet(end_ps)
                            if (reuse_route and isinstance(packet,dict) and
                                    packet.get('reason')==0 and packet.get('steps',0)>0 and
                                    packet.get('minimum_binding',-math.inf)>self.cfg['handoff_nm']+1.e-9 and
                                    'gap' in packet and not math.isnan(packet['gap']) and
                                    not self.active and not self.active_groups and
                                    not getattr(self,'post_dock_relaxation',{})):
                                route_hint=packet['gap'];self.route_reuse_counters['certified']+=1
                        elif not (gap>8.5 and self.advance_far(end_ps)):
                            h=1.e-5 if gap<=8.5 else min(.001,max(1.e-5,(.1*max(.05,gap-6.))**2/(4.*self.mc_diffusion_bound())))
                            h=min(h,(end_ps-self.t_ps)/1.e6)
                            self.advance_mc(h);self.t_ps+=h*1.e6
                            if h>1.e-5:self.stats['buffer_sweeps']+=1
                    self._advancing=False
                    if self.t_ps>=self.next_mc_output_ps:
                        route_hint=None
                        self.snapshot('MC');self.next_mc_output_ps=self.t_ps+float(self.cfg['mc_output_us'])*1.e6
                if self.t_ps>interval_start_ps:intervals+=1
                if time.perf_counter()-last_wall_output>=self.cfg.get('publish_wall_s',5.):
                    route_hint=None
                    self.snapshot('FMBD' if self.active else 'MC');last_wall_output=time.perf_counter()
                if time.perf_counter()-last_checkpoint>=self.cfg.get('checkpoint_wall_s',30.):
                    route_hint=None
                    self.save_checkpoint();last_checkpoint=time.perf_counter()
            self.event('finish',reason=reason)
            return reason
        except BaseException as exc:
            reason='error'
            if getattr(self,'_advancing',False):self._state_valid=False
            self._advancing=False
            try:
                self.event('error',message=repr(exc))
            except BaseException as log_error:
                if hasattr(exc,'add_note'):exc.add_note(f'Error event could not be saved: {log_error!r}')
            raise
        finally:
            active_error=sys.exc_info()[1]
            finalization_errors=[]
            prefetch=getattr(self,'_prefetched_cluster',None)
            if prefetch is not None:
                try:prefetch.close()
                except BaseException as exc:finalization_errors.append(exc)
            state_consistent=bool(getattr(self,'_state_valid',True))
            checkpoint_preserved=(not state_consistent and (self.out/'restart.pt').is_file())
            # A partial MC/FMBD state must never replace the last good restart
            # or be exported as a final trajectory frame/PDB at the old clock.
            actions=((lambda:self.snapshot('final'),
                      lambda:self.write_structure(self.out/'final_structure.cif'),self.save_checkpoint)
                     if state_consistent else ())
            for action in actions:
                try:action()
                except BaseException as exc:finalization_errors.append(exc)
            publisher=getattr(self,'_dcd_publisher',None)
            if publisher is not None:
                try:
                    if state_consistent:
                        if not publisher.finish():publisher.finish(self.out/'trajectory_complete.dcd')
                    else:publisher.wait()
                except BaseException as exc:finalization_errors.append(exc)
            try:
                summary=dict(dcd_publication=None if publisher is None else publisher.status,
                    status=('error' if finalization_errors or reason=='error' else
                                     'completed' if reason=='time_reached' else 'stopped'),
                    reason='finalization_error' if finalization_errors else reason,
                    simulation_stop_reason=reason,
                    state_consistent=state_consistent,checkpoint_preserved=checkpoint_preserved,
                    last_checkpoint_time_us=(None if getattr(self,'_last_checkpoint_time_ps',None) is None
                                             else self._last_checkpoint_time_ps/1.e6),
                    completed_at=now(),time_us=self.t_ps/1.e6,stats=self.stats,
                    bonds=[list(b) for b in sorted(self.bonds)],active_groups=self.active_groups,
                    post_dock_relaxation=self.relaxation_status(),
                    clusters=[dict(members=c.members,free_ports=sum((i,p) not in self.occupied for i in c.members for p in ('L','R'))) for c in self.clusters.values()],
                    finalization_errors=[repr(exc) for exc in finalization_errors],
                    wall_elapsed_s=time.perf_counter()-self.started)
                atomic_json(self.out/'summary.json',summary)
            except BaseException as exc:finalization_errors.append(exc)
            for handle in (self.frames,self.events,self.log):
                try:handle.close()
                except BaseException as exc:finalization_errors.append(exc)
            if finalization_errors:
                message='Assembly finalization failed: '+', '.join(repr(exc) for exc in finalization_errors)
                if active_error is not None:
                    if hasattr(active_error,'add_note'):active_error.add_note(message)
                else:
                    if isinstance(finalization_errors[0],(KeyboardInterrupt,SystemExit)):
                        raise finalization_errors[0]
                    raise RuntimeError(message) from finalization_errors[0]
