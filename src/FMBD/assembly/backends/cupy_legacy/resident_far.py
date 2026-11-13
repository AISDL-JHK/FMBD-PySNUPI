"""Resident far-field FPT and bounded GPU orientation propagation.

Canonical state is c/R/clock/phase on the device. Phase 0 retains the FPT
entry threshold of 110 nm, independently of BUFFER's 122.5 nm return rule.
An event in progress uses phase 7; its pending COM/elapsed/remaining arrays
must be checkpointed with the canonical state. No full pose is downloaded.

The GPU stream is new: supplied CuPy normals/uniforms are not a replay of
NumPy PCG64. Isotropized COM translation and independent far orientation are
the same existing modeling approximation, not exact anisotropic rigid BD.
"""
from __future__ import annotations

from pathlib import Path
import os
import tempfile

import numpy as np

from .runtime import initialize_cuda_runtime

from .resident_fpt import ResidentFPT

PHASE_FPT=0
PHASE_BUFFER=1
PHASE_FPT_ROTATION=7

_ROTATION_CUDA=r'''
__device__ double4 fm(double4 a,double4 b){return make_double4(
 a.w*b.x+b.w*a.x+a.y*b.z-a.z*b.y,a.w*b.y+b.w*a.y+a.z*b.x-a.x*b.z,
 a.w*b.z+b.w*a.z+a.x*b.y-a.y*b.x,a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z);}
__device__ double4 fu(double4 q){double s=sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w);
 return make_double4(q.x/s,q.y/s,q.z/s,q.w/s);}
__device__ double4 matrix_quat(const double* r){
 double x,y,z,w,t=r[0]+r[4]+r[8];
 if(t>0.){double s=sqrt(1.+t)*2.;w=.25*s;x=(r[7]-r[5])/s;y=(r[2]-r[6])/s;z=(r[3]-r[1])/s;}
 else if(r[0]>r[4]&&r[0]>r[8]){double s=sqrt(1.+r[0]-r[4]-r[8])*2.;x=.25*s;y=(r[1]+r[3])/s;z=(r[2]+r[6])/s;w=(r[7]-r[5])/s;}
 else if(r[4]>r[8]){double s=sqrt(1.+r[4]-r[0]-r[8])*2.;y=.25*s;x=(r[1]+r[3])/s;z=(r[5]+r[7])/s;w=(r[2]-r[6])/s;}
 else{double s=sqrt(1.+r[8]-r[0]-r[4])*2.;z=.25*s;x=(r[2]+r[6])/s;y=(r[5]+r[7])/s;w=(r[3]-r[1])/s;}
 return fu(make_double4(x,y,z,w));}
__device__ void quat_matrix(double4 q,double* r){double x=q.x,y=q.y,z=q.z,w=q.w;
 r[0]=1.-2.*(y*y+z*z);r[1]=2.*(x*y-z*w);r[2]=2.*(x*z+y*w);
 r[3]=2.*(x*y+z*w);r[4]=1.-2.*(x*x+z*z);r[5]=2.*(y*z-x*w);
 r[6]=2.*(x*z-y*w);r[7]=2.*(y*z+x*w);r[8]=1.-2.*(x*x+y*y);}

extern "C" __global__ void haar_rotations(double* rotations,const int* selected,
 const double* normals,int bodies,int selected_count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=bodies*selected_count)return;
 int slot=i/bodies,body=i%bodies,rep=selected[slot];
 double4 q=fu(make_double4(normals[4*i],normals[4*i+1],normals[4*i+2],normals[4*i+3]));
 quat_matrix(q,rotations+(rep*bodies+body)*9);
}

extern "C" __global__ void rotation_burst(double* rotations,const int* selected,
 const double* normals,const double* B,const double* h,const int* counts,
 int bodies,int selected_count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=bodies*selected_count)return;
 int slot=i/bodies,body=i%bodies,rep=selected[slot],count=counts[slot];
 double* r=rotations+(rep*bodies+body)*9;
 double4 initial=matrix_quat(r),prefix=make_double4(0.,0.,0.,1.);
 double scale=sqrt(h[slot]);
 for(int step=0;step<count;++step){
  const double* z=normals+((step*selected_count+slot)*bodies+body)*6;
  double w[3];for(int j=0;j<3;++j){w[j]=0.;for(int k=0;k<6;++k)w[j]+=B[(j+3)*6+k]*z[k];w[j]*=scale;}
  double angle=sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]);
  double factor=angle==0.?.5:sin(.5*angle)/angle;
  double4 increment=make_double4(factor*w[0],factor*w[1],factor*w[2],cos(.5*angle));
  prefix=fm(prefix,increment);
 }
 // The reference computes its final prefix with a balanced scan. This
 // sequential product has identical SO(3) mathematics; only float64
 // association/roundoff differs. Intermediate matrices are never formed.
 quat_matrix(fu(fm(initial,fu(prefix))),r);
}
'''


class ResidentFar:
    """Advance resident far events without per-body host loops or pose copies.

    ``advance`` prepares phase-0 events, including the exact FPT/BUFFER
    hysteresis. ``advance_rotations`` executes at most ``bursts`` kernels of
    at most 512 orientation steps each and commits completed events. The
    driver can interleave other replicas between bursts to avoid long CUDA
    launches. Both methods return a device metadata table with columns:
    phase, pending elapsed, remaining rotation time, completed FPT events,
    completed far time, and rotational substeps.
    """
    def __init__(self,X,B,mobility,far_diffusion,mixing_us,horizon,box=5000.,device=0,
                 far_min_domain_nm=110.,rotation_step_us=.001):
        initialize_cuda_runtime()
        import cupy as cp
        self.cp,self.device=cp,cp.cuda.Device(int(device))
        self.X_host=np.asarray(X,dtype=np.float64)
        self.mobility_host=np.asarray(mobility,dtype=np.float64)
        self.far_diffusion=float(far_diffusion);self.mixing_us=float(mixing_us)
        self.horizon,self.box=float(horizon),float(box)
        self.far_min_domain_nm=float(far_min_domain_nm)
        self.rotation_step_us=float(rotation_step_us)
        if (self.mobility_host.shape!=(3,) or np.asarray(B).shape!=(6,6)
                or min(self.far_diffusion,self.mixing_us,self.horizon,self.box,
                       self.rotation_step_us)<=0):
            raise ValueError("Invalid far geometry, covariance, time or length scale")
        with self.device:
            self.mobility=cp.asarray(self.mobility_host)
            self.B=cp.asarray(B,dtype=cp.float64)
            module=cp.RawModule(code=_ROTATION_CUDA,options=("--std=c++11","--fmad=false"))
            self.haar_kernel=module.get_function("haar_rotations")
            self.rotation_kernel=module.get_function("rotation_burst")
            self.fpt=ResidentFPT(device=device)
        self._shape=None

    def _ensure(self,c,R,clocks,phases):
        replicas,bodies,three=c.shape
        if (three!=3 or R.shape!=(replicas,bodies,3,3) or clocks.shape!=(replicas,)
                or phases.shape!=(replicas,)):
            raise ValueError("Expected c(rep,body,3), R(rep,body,3,3), clocks/phases(rep)")
        if self._shape is not None:
            if self._shape!=(replicas,bodies):
                raise ValueError("ResidentFar shape cannot change while pending state exists")
            return
        cp=self.cp
        with self.device:
            self.pending_com=cp.zeros_like(c)
            self.pending_elapsed_us=cp.zeros(replicas,dtype=cp.float64)
            self.remaining_rotation_us=cp.zeros(replicas,dtype=cp.float64)
            self.pending_mixed=cp.zeros(replicas,dtype=cp.bool_)
            self.fpt_events=cp.zeros(replicas,dtype=cp.int64)
            self.far_time_us=cp.zeros(replicas,dtype=cp.float64)
            self.rotation_substeps=cp.zeros(replicas,dtype=cp.int64)
            self.haar_events=cp.zeros(replicas,dtype=cp.int64)
        self._shape=replicas,bodies

    def _status(self,phases):
        cp=self.cp
        return cp.column_stack((phases.astype(cp.float64),self.pending_elapsed_us,
            self.remaining_rotation_us,self.fpt_events.astype(cp.float64),
            self.far_time_us,self.rotation_substeps.astype(cp.float64)))

    def advance(self,c,R,clocks,phases,cupy_rng,mode="gpu",*,numpy_rng=None):
        """Select phase-0 replicas and prepare at most one event per replica.

        An explicit CPU fallback needs an explicit NumPy RNG; no silent RNG
        family conversion is performed. ``cupy_rng`` is caller-owned and its
        call history can be logged for restart by the production driver.
        """
        cp=self.cp
        with self.device:
            self._ensure(c,R,clocks,phases)
            selected=cp.flatnonzero(phases==PHASE_FPT)
            if not selected.size:return self._status(phases)
            center=cp.mod(c[selected]+cp.einsum("rnij,j->rni",R[selected],self.mobility),self.box)
            delta=center[:,:,None]-center[:,None,:]
            delta-=self.box*cp.rint(delta/self.box)
            distance=cp.sqrt(cp.sum(delta*delta,axis=-1))
            diagonal=cp.arange(self._shape[1]);distance[:,diagonal,diagonal]=cp.inf
            radii=.5*(distance.min(axis=-1)-self.horizon)
            eligible=radii.min(axis=1)>=self.far_min_domain_nm
            phases[selected[~eligible]]=PHASE_BUFFER
            chosen=selected[eligible]
            if not chosen.size:return self._status(phases)
            if mode=="gpu":
                event=self.fpt.gpu_event(radii[eligible],self.far_diffusion,cupy_rng)
            elif mode in ("cpu","cpu_event"):
                if numpy_rng is None:
                    raise ValueError("Explicit CPU FPT fallback requires numpy_rng")
                event=self.fpt.cpu_event(radii[eligible],self.far_diffusion,numpy_rng)
            else:raise ValueError("mode must be gpu or explicit cpu")
            self.pending_com[chosen]=cp.mod(center[eligible]+event.displacement_nm,self.box)
            self.pending_elapsed_us[chosen]=event.elapsed_us
            self.remaining_rotation_us[chosen]=event.elapsed_us
            self.pending_mixed[chosen]=event.elapsed_us>=self.mixing_us
            phases[chosen]=PHASE_FPT_ROTATION
            return self._status(phases)

    def _commit(self,c,R,clocks,phases,selected):
        cp=self.cp
        if not selected.size:return
        c[selected]=cp.mod(self.pending_com[selected]-cp.einsum(
            "rnij,j->rni",R[selected],self.mobility),self.box)
        clocks[selected]+=self.pending_elapsed_us[selected]
        self.far_time_us[selected]+=self.pending_elapsed_us[selected]
        self.fpt_events[selected]+=1
        self.pending_elapsed_us[selected]=0.
        self.remaining_rotation_us[selected]=0.
        self.pending_mixed[selected]=False
        # Remain FPT. A fresh phase-0 preparation checks min radius <110,
        # rather than using BUFFER's separate 122.5nm return criterion.
        phases[selected]=PHASE_FPT

    def advance_rotations(self,c,R,clocks,phases,cupy_rng,*,bursts=1):
        """Progress phase 7 with bounded GPU orientation kernels.

        Every nonmixed burst generates full six-dimensional Gaussian noise;
        only B's rotational rows are retained, exactly as the original far
        routine discards translation after a full 6D draw. Each replica uses
        h=min(.001,remaining), at most 512 steps, and a final shorter step.
        Extra tape entries for other replicas are unused independent draws;
        no original PCG64 consumption/bitwise-equivalence claim is made.
        """
        cp=self.cp
        if int(bursts)<1:raise ValueError("bursts must be positive")
        with self.device:
            self._ensure(c,R,clocks,phases)
            _,bodies=self._shape
            mixed=cp.flatnonzero((phases==PHASE_FPT_ROTATION)&self.pending_mixed)
            if mixed.size:
                normals=cupy_rng.standard_normal(size=(mixed.size,bodies,4),dtype=cp.float64)
                self.haar_kernel(((mixed.size*bodies+127)//128,),(128,),
                    (R,mixed.astype(cp.int32),normals,np.int32(bodies),np.int32(mixed.size)))
                self.haar_events[mixed]+=1
                self.remaining_rotation_us[mixed]=0.
            for _ in range(int(bursts)):
                selected=cp.flatnonzero((phases==PHASE_FPT_ROTATION)
                    &(self.remaining_rotation_us>1e-14))
                if not selected.size:break
                remaining=self.remaining_rotation_us[selected]
                h=cp.minimum(self.rotation_step_us,remaining)
                count=cp.minimum(512,cp.maximum(1,cp.floor(remaining/h+1e-9))).astype(cp.int32)
                normals=cupy_rng.standard_normal(size=(512,selected.size,bodies,6),dtype=cp.float64)
                self.rotation_kernel(((selected.size*bodies+127)//128,),(128,),
                    (R,selected.astype(cp.int32),normals,self.B,h,count,
                     np.int32(bodies),np.int32(selected.size)))
                self.remaining_rotation_us[selected]-=count*h
                self.rotation_substeps[selected]+=count
            complete=cp.flatnonzero((phases==PHASE_FPT_ROTATION)
                                   &(self.remaining_rotation_us<=1e-14))
            self._commit(c,R,clocks,phases,complete)
            return self._status(phases)

    def snapshot_arrays(self):
        """Borrowed device arrays; the driver must copy them into its checkpoint."""
        if self._shape is None:return {}
        return {"far_pending_com":self.pending_com,
            "far_pending_elapsed_us":self.pending_elapsed_us,
            "far_remaining_rotation_us":self.remaining_rotation_us,
            "far_pending_mixed":self.pending_mixed,
            "far_fpt_events":self.fpt_events,"far_time_us":self.far_time_us,
            "far_rotation_substeps":self.rotation_substeps,"far_haar_events":self.haar_events}

    def restore_snapshot(self,arrays,c,R,clocks,phases):
        """Restore exact pending phase-7 state after canonical arrays are loaded."""
        with self.device:
            self._ensure(c,R,clocks,phases)
            for name,target in self.snapshot_arrays().items():
                if name not in arrays:raise ValueError(f"Missing pending far checkpoint field {name}")
                source=self.cp.asarray(arrays[name],dtype=target.dtype)
                if source.shape!=target.shape:raise ValueError(f"Shape mismatch for {name}")
                target[:]=source

    def metadata(self):
        return dict(implementation="GPU-resident centered-sphere FPT and bounded far rotation",
            far_min_domain_nm=self.far_min_domain_nm,buffer_return_domain_nm=122.5,
            far_diffusion_nm2_per_us=self.far_diffusion,mixing_us=self.mixing_us,
            rotation_step_us=self.rotation_step_us,maximum_rotation_steps_per_kernel=512,
            force_free_translation="Existing isotropized center-of-mobility first passage",
            orientation="Haar at mixing threshold; full6D rotational marginal below threshold",
            cuda_rng="Caller-owned new CuPy stream, not original NumPy PCG64",
            arithmetic="Float64; serial quaternion composition differs from reference prefix association only by roundoff",
            checkpoint="Save snapshot_arrays with canonical c/R/clocks/phases and driver RNG history")
