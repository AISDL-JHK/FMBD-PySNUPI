"""Centered-sphere first-passage events for a resident rigid MC state.

Only radii and event displacements cross the host boundary in CPU mode; a
body's full coordinates, rotations and modal state remain on the device.
GPU mode uses the same two survival/CDF series and the same killed-process
conditional-position distributions as the archived scalar helper.  It uses
CuPy-generated random tapes, so it is distribution-equivalent, not PCG64
stream/trajectory equivalent.  No free Gaussian replaces no-passage sampling.

The event starts every domain at its center, samples all exit times, advances
all bodies to the earliest exit and discards the other future exit times.
Far-field isotropization remains a caller-owned modeling approximation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

from . import fpt_kernel as reference


CUDA_SOURCE = r'''
#define PI 3.141592653589793238462643383279502884
#define PI2 (PI*PI)
#define TOL 2.e-16

__device__ double clip01(double x){return fmin(1.,fmax(0.,x));}
__device__ double small_cdf(double u){
    if(u==0.)return 0.;
    double leading=log(2.)-.5*log(PI*u)-.25/u;
    if(leading < -745.)return 0.;
    double correction=1.;
    for(int k=1;k<100;++k){
        double term=exp(-double(k*(k+1))/u);
        correction+=term; if(term<TOL)break;
    }
    return clip01(exp(leading)*correction);
}
__device__ double large_survival(double u){
    double correction=1.;
    for(int n=2;n<100;++n){
        double term=exp(-PI2*double(n*n-1)*u);
        correction+=n%2?term:-term; if(term<TOL)break;
    }
    return clip01(2.*exp(-PI2*u)*correction);
}
__device__ double survival(double u){
    return u==0.?1.:(u<=.08?1.-small_cdf(u):large_survival(u));
}
__device__ double cdf(double u){
    return u==0.?0.:(u<=.08?small_cdf(u):1.-large_survival(u));
}
__device__ double root_value(double u,double q){
    return q>.5?cdf(u)-(1.-q):q-survival(u);
}
__device__ double killed_ratio(double x,double u){
    double ratio=1.;
    for(int k=1;k<100;++k){
        double term;
        if(x==0.)term=exp(-double(k*k)/u)*(2.-4.*double(k*k)/u);
        else{
            double z=2.*k*x/u;
            double bracket=1.+exp(-z)+(2.*k/x)*expm1(-z);
            term=exp(-k*(k-x)/u)*bracket;
        }
        ratio+=term;
        int next=k+1;
        double bound=exp(-double(next*(next-1))/u)*(2.+4.*double(next*next)/u);
        if(bound<TOL)break;
    }
    return ratio;
}

extern "C" __global__ void inverse_exit(const double* qin,double* uout,int* errors,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=count)return;
    double q=fmax(qin[i],2.2250738585072014e-308);
    if(!(q>0. && q<1.)){errors[i]=-1;return;}
    double lower=0.,upper=(log(2.)-log(q))/PI2;
    // Match the archived analytical upper bracket repair, without redrawing q.
    if(q<=.5 && root_value(upper,q)<0.){
        int repaired=0;
        for(int k=0;k<32;++k){
            upper=nextafter(upper,1.7976931348623157e308);
            if(root_value(upper,q)>=0.){repaired=1;break;}
        }
        if(!repaired){errors[i]=-2;return;}
    }
    if(root_value(upper,q)<0.){errors[i]=-3;return;}
    // A monotone bracketed bisection has a stricter absolute root tolerance
    // than the scalar Brent solver's 1e-14; the target CDF is unchanged.
    for(int k=0;k<100;++k){
        double mid=.5*(lower+upper);
        if(root_value(mid,q)<0.)lower=mid;else upper=mid;
        if(upper-lower <= 1.e-15+1.7763568394002505e-15*fabs(mid))break;
    }
    double u=.5*(lower+upper);
    if(!(u>0. && isfinite(u))){errors[i]=-4;return;}
    uout[i]=u; errors[i]=0;
}

extern "C" __global__ void ratios(const double* x,const double* u,double* out,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    out[i]=killed_ratio(x[i],u[i]);
}

extern "C" __global__ void conditional_positions(const double* radius,const double* u,
    const int* winner,const double* normals,const double* uniforms,double* displacement,
    int* status,int* attempts,int bodies,int count,int tape_length){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count || status[i]!=0)return;
    double b=radius[i],elapsed=u[i];
    if(elapsed==0.){
        displacement[3*i]=displacement[3*i+1]=displacement[3*i+2]=0.;status[i]=1;return;
    }
    if(i%bodies==winner[i/bodies]){
        double x=normals[3*i*tape_length],y=normals[3*i*tape_length+1],z=normals[3*i*tape_length+2];
        double norm=sqrt(x*x+y*y+z*z);
        if(norm>0. && isfinite(norm)){
            displacement[3*i]=b*x/norm;displacement[3*i+1]=b*y/norm;displacement[3*i+2]=b*z/norm;
            status[i]=1;
        }
        return;
    }
    double weights[100],bound=1.,scale=sqrt(2.*elapsed);int m=0;
    if(elapsed>=.08){
        for(int n=2;n<100;++n){
            double weight=exp(-PI2*double(n*n-1)*elapsed);
            weights[m++]=weight;bound+=n*n*weight;
            int next=n+1;
            double term=next*next*exp(-PI2*double(next*next-1)*elapsed);
            if(2.*term<TOL)break;
        }
        bound+=TOL;
    }
    for(int p=0;p<tape_length;++p){
        int at=3*(i*tape_length+p);attempts[i]+=1;
        double x=normals[at],y=normals[at+1],z=normals[at+2];
        double norm=sqrt(x*x+y*y+z*z);
        if(elapsed<.08){
            double radial=scale*norm;
            if(radial>=1.)continue;
            double ratio=killed_ratio(radial,elapsed);
            if(!isfinite(ratio) || ratio< -1.e-11 || ratio>1.+1.e-11){status[i]=-10;return;}
            if(uniforms[at]<clip01(ratio)){
                displacement[3*i]=b*scale*x;displacement[3*i+1]=b*scale*y;displacement[3*i+2]=b*scale*z;
                status[i]=1;return;
            }
        }else{
            double radial=sqrt(uniforms[at]);
            if(radial==0. || uniforms[at+1]>=sin(PI*radial))continue;
            double cosine=cos(PI*radial),previous=1.,current=2.*cosine,correction=1.;
            for(int k=0;k<m;++k){
                correction+=(k+2)*current*weights[k];
                double next=2.*cosine*current-previous;previous=current;current=next;
            }
            if(!isfinite(correction) || correction< -1.e-11 || correction>bound+1.e-11){status[i]=-11;return;}
            if(uniforms[at+2]*bound<fmax(0.,correction) && norm>0. && isfinite(norm)){
                double factor=b*radial/norm;
                displacement[3*i]=factor*x;displacement[3*i+1]=factor*y;displacement[3*i+2]=factor*z;
                status[i]=1;return;
            }
        }
    }
}
'''


@dataclass
class FPTEvent:
    """One batched earliest exit; all arrays retain their replica axis."""
    elapsed_us: object
    winner: object
    displacement_nm: object
    exit_times_us: object
    backend: str
    rng_semantics: str
    proposal_rounds: int = 0


def cpu_event(radii_nm, diffusion_nm2_per_us, rng):
    """Original scalar helper order, optionally batched across replicas.

    Passing a NumPy Generator preserves its original sequential scalar draw
    ordering within each replica.  Every body's unused future time is thrown
    away after conditional interruption, exactly as in the archived sampler.
    """
    radii = np.asarray(radii_nm, dtype=np.float64)
    if radii.ndim == 1:
        radii = radii[None]
    if radii.ndim != 2 or not np.isfinite(radii).all() or (radii<=0).any():
        raise ValueError("radii_nm must be finite and positive, shape (replica,body)")
    d = np.broadcast_to(np.asarray(diffusion_nm2_per_us, float), (len(radii),))
    if not np.isfinite(d).all() or (d<=0).any():
        raise ValueError("Diffusivity must be finite and positive")
    times, elapsed, winners, displacement = [], [], [], []
    for r, diffusivity in zip(radii, d):
        t = np.array([reference.sample_exit_time(b, diffusivity, rng) for b in r])
        winner = int(t.argmin());dt = float(t[winner])
        move = np.array([reference.sample_exit_displacement(b,rng) if i==winner
                         else reference.sample_surviving_displacement(b,diffusivity,dt,rng)
                         for i,b in enumerate(r)])
        times.append(t);elapsed.append(dt);winners.append(winner);displacement.append(move)
    return FPTEvent(np.asarray(elapsed),np.asarray(winners,dtype=np.int32),
                    np.asarray(displacement),np.asarray(times),"cpu_event",
                    "Original NumPy Generator scalar ordering for each replica")


class ResidentFPT:
    """GPU CDF/conditional sampler plus a rare-event CPU fallback bridge.

    ``gpu_event`` and ``cpu_event`` are explicit so a driver cannot silently
    switch RNG families.  ``recommended_backend`` reads an optional measured
    local calibration; absence means the exact original CPU helper is used.
    Caller-owned orientations are never downloaded, modified, or integrated.
    """
    def __init__(self,device=0,tape_length=16):
        import cupy as cp
        self.cp,self.device,self.tape_length=cp,cp.cuda.Device(int(device)),int(tape_length)
        if self.tape_length<=0:
            raise ValueError("tape_length must be positive")
        with self.device:
            module=cp.RawModule(code=CUDA_SOURCE,options=("--std=c++11","--fmad=false"))
            self.inverse_kernel=module.get_function("inverse_exit")
            self.conditional_kernel=module.get_function("conditional_positions")
            self.ratio_kernel=module.get_function("ratios")

    def inverse_cdf(self,uniform_q):
        """Device dimensionless exit times from supplied survival quantiles."""
        cp=self.cp
        with self.device:
            q=cp.asarray(uniform_q,dtype=cp.float64,order="C")
            result=cp.empty_like(q);errors=cp.empty(q.shape,dtype=cp.int32)
            self.inverse_kernel(((q.size+127)//128,),(128,),
                                (q,result,errors,np.int32(q.size)))
            # A tiny error aggregate is an event-level synchronization, not
            # a pose/state download or high-frequency Brownian-step boundary.
            error=int(cp.min(errors).get())
            if error<0:
                raise ArithmeticError(f"GPU first-passage inverse CDF error {error}")
            return result

    def radial_ratios(self,x,u):
        cp=self.cp
        with self.device:
            x,u=cp.broadcast_arrays(cp.asarray(x,dtype=cp.float64),cp.asarray(u,dtype=cp.float64))
            x,u=cp.ascontiguousarray(x),cp.ascontiguousarray(u)
            out=cp.empty_like(x)
            self.ratio_kernel(((x.size+127)//128,),(128,),(x,u,out,np.int32(x.size)))
            return out

    def _uniform(self,rng,shape):
        if hasattr(rng,"random_sample"):
            return rng.random_sample(size=shape,dtype=self.cp.float64)
        return rng.random(size=shape,dtype=self.cp.float64)

    def conditional_positions(self,radii,u,winner,rng):
        """Device displacements at a supplied interrupted dimensionless time.

        ``winner=-1`` for a replica samples every body conditional on survival;
        otherwise its winning body is placed uniformly on its sphere boundary.
        Fresh independent tapes continue every rejected domain; exhaustion is
        never handled by an unconstrained Gaussian or a reselected event time.
        """
        cp=self.cp
        with self.device:
            radii,u=cp.broadcast_arrays(cp.asarray(radii,dtype=cp.float64),cp.asarray(u,dtype=cp.float64))
            if radii.ndim!=2:
                raise ValueError("radii and u must broadcast to (replica,body)")
            radii,u=cp.ascontiguousarray(radii),cp.ascontiguousarray(u)
            replicas,bodies=radii.shape;count=replicas*bodies
            winner=cp.ascontiguousarray(cp.asarray(winner,dtype=cp.int32))
            if winner.shape!=(replicas,):
                raise ValueError("winner must have one index per replica")
            out=cp.empty((replicas,bodies,3),dtype=cp.float64)
            status=cp.zeros((replicas,bodies),dtype=cp.int32)
            attempts=cp.zeros_like(status)
            rounds=0
            while True:
                normals=rng.standard_normal(size=(count,self.tape_length,3),dtype=cp.float64)
                uniforms=self._uniform(rng,(count,self.tape_length,3))
                self.conditional_kernel(((count+127)//128,),(128,),
                    (radii,u,winner,normals,uniforms,out,status,attempts,
                     np.int32(bodies),np.int32(count),np.int32(self.tape_length)))
                rounds+=1
                # A short event-level status copy permits exact continuation
                # of the rejection process rather than a finite-tape bias.
                host_status=cp.asnumpy(status)
                if (host_status<0).any():
                    raise ArithmeticError(f"Invalid GPU conditional heat kernel: {host_status.min()}")
                if (host_status==1).all():
                    return out,rounds
                if rounds*self.tape_length>=reference._MAX_DRAWS:
                    raise ArithmeticError("GPU conditional rejection budget exhausted")

    def gpu_event(self,radii_nm,diffusion_nm2_per_us,rng):
        """All earliest-exit and no-passage calculations stay on the GPU."""
        cp=self.cp
        with self.device:
            radii=cp.asarray(radii_nm,dtype=cp.float64)
            if radii.ndim==1:radii=radii[None]
            if radii.ndim!=2:
                raise ValueError("Expected radii (replica,body)")
            d=cp.broadcast_to(cp.asarray(diffusion_nm2_per_us,dtype=cp.float64),(len(radii),))
            valid=cp.all(cp.isfinite(radii)&(radii>0))&cp.all(cp.isfinite(d)&(d>0))
            if not bool(valid.get()):raise ValueError("Radii and diffusion must be finite and positive")
            unit=self.inverse_cdf(self._uniform(rng,radii.shape))
            times=unit*radii*radii/d[:,None]
            winner=cp.argmin(times,axis=1).astype(cp.int32)
            elapsed=cp.take_along_axis(times,winner[:,None],axis=1)[:,0]
            u=d[:,None]*elapsed[:,None]/(radii*radii)
            moves,rounds=self.conditional_positions(radii,u,winner,rng)
            return FPTEvent(elapsed,winner,moves,times,"gpu_event",
                "Independent CuPy uniform/normal tapes; distribution equivalent, not PCG64 trajectory equivalent",rounds)

    def cpu_event(self,radii_nm,diffusion_nm2_per_us,rng):
        """One radius-only download and event-output upload; poses stay resident."""
        cp=self.cp
        with self.device:
            host_radii=cp.asnumpy(radii_nm) if isinstance(radii_nm,cp.ndarray) else np.asarray(radii_nm)
            host_d=cp.asnumpy(diffusion_nm2_per_us) if isinstance(diffusion_nm2_per_us,cp.ndarray) else diffusion_nm2_per_us
            result=cpu_event(host_radii,host_d,rng)
            return FPTEvent(cp.asarray(result.elapsed_us),cp.asarray(result.winner),
                cp.asarray(result.displacement_nm),cp.asarray(result.exit_times_us),result.backend,result.rng_semantics)

    def recommended_backend(self,replicas=1):
        """No machine-specific benchmark is embedded in the installed package."""
        return 'cpu_event'
