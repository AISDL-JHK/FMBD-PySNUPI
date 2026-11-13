"""GPU-resident BUFFER state machine, with no pose transfers inside a burst.

The packet rule, 500-step boundary, full 6D covariance, adaptive step, PBC,
and actual compatible-node gate match the custom reference search. Supplied
standard-normal noise lives on the GPU. A new GPU RNG stream is intentionally
not claimed to reproduce NumPy PCG64 trajectories. Near geometry uses a
bounded-memory exact minimum reduction, never a dense node-pair allocation.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import numpy as np

from .runtime import initialize_cuda_runtime

PHASE_FPT, PHASE_BUFFER, PHASE_DMC, PHASE_CONTACT, PHASE_LIMIT = range(5)
PHASE_WIDE_BUFFER = 6

_CUDA = r'''
#define NB __NB__
#define NN __NN__
#define NP (NB*(NB-1)/2)
__device__ double image(double x,double box){return x-box*nearbyint(x/box);}
__device__ double wrap(double x,double box){double v=fmod(x,box);return v<0.?v+box:v;}
__device__ double4 qm(double4 a,double4 b){return make_double4(
 a.w*b.x+b.w*a.x+a.y*b.z-a.z*b.y,a.w*b.y+b.w*a.y+a.z*b.x-a.x*b.z,
 a.w*b.z+b.w*a.z+a.x*b.y-a.y*b.x,a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z);}
__device__ double4 qu(double4 a){double v=sqrt(a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w);
 return make_double4(a.x/v,a.y/v,a.z/v,a.w/v);}
__device__ double3 qr(double4 q,double3 v){double3 a=make_double3(
 q.y*v.z-q.z*v.y+q.w*v.x,q.z*v.x-q.x*v.z+q.w*v.y,q.x*v.y-q.y*v.x+q.w*v.z);
 return make_double3(v.x+2.*(q.y*a.z-q.z*a.y),v.y+2.*(q.z*a.x-q.x*a.z),v.z+2.*(q.x*a.y-q.y*a.x));}
__device__ double4 matrix_q(const double* r){
 double x,y,z,w,t=r[0]+r[4]+r[8];
 if(t>0.){double s=sqrt(1.+t)*2.;w=.25*s;x=(r[7]-r[5])/s;y=(r[2]-r[6])/s;z=(r[3]-r[1])/s;}
 else if(r[0]>r[4]&&r[0]>r[8]){double s=sqrt(1.+r[0]-r[4]-r[8])*2.;x=.25*s;y=(r[1]+r[3])/s;z=(r[2]+r[6])/s;w=(r[7]-r[5])/s;}
 else if(r[4]>r[8]){double s=sqrt(1.+r[4]-r[0]-r[8])*2.;y=.25*s;x=(r[1]+r[3])/s;z=(r[5]+r[7])/s;w=(r[2]-r[6])/s;}
 else{double s=sqrt(1.+r[8]-r[0]-r[4])*2.;z=.25*s;x=(r[2]+r[6])/s;y=(r[5]+r[7])/s;w=(r[3]-r[1])/s;}
 return qu(make_double4(x,y,z,w));}
__device__ void q_matrix(double4 q,double* r){double x=q.x,y=q.y,z=q.z,w=q.w;
 r[0]=1.-2.*(y*y+z*z);r[1]=2.*(x*y-z*w);r[2]=2.*(x*z+y*w);
 r[3]=2.*(x*y+z*w);r[4]=1.-2.*(x*x+z*z);r[5]=2.*(y*z-x*w);
 r[6]=2.*(x*z-y*w);r[7]=2.*(y*z+x*w);r[8]=1.-2.*(x*x+y*y);}
__device__ double reduce_min(double value,double* temporary){
 temporary[threadIdx.x]=value;__syncthreads();
 for(int d=128;d;d/=2){if(threadIdx.x<d)temporary[threadIdx.x]=fmin(temporary[threadIdx.x],temporary[threadIdx.x+d]);__syncthreads();}
 double result=temporary[0];__syncthreads();return result;}

extern "C" __global__ void buffer_advance(double* global_c,double* global_r,
 double* clocks,int* phases,long long* buffer_steps,const double* normals,
 const double* B,const double* X,const double* mobility,const int* ia,const int* ib,
 const int* binds,double* metadata,int replicas,int noise_steps,int packet_limit,
 int stop_at_wide,int check_dmc,double box,double radius,double horizon,double force_cutoff,double hmax,
 double hmin,double guard,double target,double exact_center,double far_return,double end_time){
 int rep=blockIdx.x,tid=threadIdx.x;
 int initial_phase=phases[rep];
 if(initial_phase!=1&&!(check_dmc&&initial_phase==2))return;
 __shared__ double c[NB*3],r[NB*9],com[NB*3],dist[NP],bounds[NP];
 __shared__ double query[NN*3],temporary[256],binding[12],geo[8];
 __shared__ double4 quaternions[NB];
 __shared__ int count,keep,used,packets,stop;
 __shared__ double h,current_time;
 for(int k=tid;k<NB*3;k+=256)c[k]=global_c[rep*NB*3+k];
 for(int k=tid;k<NB*9;k+=256)r[k]=global_r[rep*NB*9+k];
 if(tid==0){used=packets=stop=0;h=0.;current_time=clocks[rep];for(int j=0;j<8;j++)geo[j]=1./0.;}__syncthreads();
 while(packets<packet_limit){
  if(tid==0){geo[2]=geo[3]=1./0.;geo[5]=geo[6]=geo[7]=-1.;}
  __syncthreads();if(stop)break;
  for(int b=tid;b<NB;b+=256)for(int j=0;j<3;j++)com[3*b+j]=wrap(c[3*b+j]+r[9*b+3*j]*mobility[0]+r[9*b+3*j+1]*mobility[1]+r[9*b+3*j+2]*mobility[2],box);
  __syncthreads();double min_center=1./0.,min_com=1./0.;
  for(int p=tid;p<NP;p+=256){int a=ia[p],b=ib[p];double d2=0.,dc2=0.;
   for(int j=0;j<3;j++){double d=image(c[3*b+j]-c[3*a+j],box);d2+=d*d;
    double v=image(com[3*b+j]-com[3*a+j],box);dc2+=v*v;}
   double d=sqrt(d2);dist[p]=d;bounds[p]=d-2.*radius;min_center=fmin(min_center,d);min_com=fmin(min_com,sqrt(dc2));}
  double dc=reduce_min(min_center,temporary);if(tid==0)geo[0]=dc;
  dc=reduce_min(min_com,temporary);if(tid==0)geo[4]=.5*(dc-horizon);__syncthreads();
  if(geo[0]<=2.*radius+fmax(force_cutoff,guard)){
  for(int p=0;p<NP;p++)if(dist[p]<=2.*radius+fmax(force_cutoff,guard)){
   int a=ia[p],b=ib[p];double shift[3];for(int j=0;j<3;j++)shift[j]=image(c[3*b+j]-c[3*a+j],box);
   for(int n=tid;n<NN;n+=256){double w[3];for(int j=0;j<3;j++)w[j]=r[9*a+3*j]*X[3*n]+r[9*a+3*j+1]*X[3*n+1]+r[9*a+3*j+2]*X[3*n+2]-shift[j];
    for(int j=0;j<3;j++)query[3*n+j]=w[0]*r[9*b+j]+w[1]*r[9*b+3+j]+w[2]*r[9*b+6+j];}
   __syncthreads();double nearest2=1./0.;
   for(int pair=tid;pair<NN*NN;pair+=256){int u=pair/NN,v=pair%NN;double d2=0.;
    for(int j=0;j<3;j++){double d=query[3*u+j]-X[3*v+j];d2+=d*d;}nearest2=fmin(nearest2,d2);}
   double nearest=sqrt(reduce_min(nearest2,temporary));
   if(tid==0){bounds[p]=nearest;geo[2]=fmin(geo[2],nearest);}
   if(tid<12){int u=binds[2*tid],v=binds[2*tid+1];double d2=0.;
    for(int j=0;j<3;j++){double d=r[9*b+3*j]*X[3*v]+r[9*b+3*j+1]*X[3*v+1]+r[9*b+3*j+2]*X[3*v+2]+shift[j]-r[9*a+3*j]*X[3*u]-r[9*a+3*j+1]*X[3*u+1]-r[9*a+3*j+2]*X[3*u+2];d2+=d*d;}binding[tid]=sqrt(d2);}
   __syncthreads();if(tid==0)for(int k=0;k<12;k++)if(binding[k]<geo[3]){geo[3]=binding[k];geo[5]=a;geo[6]=b;geo[7]=k;}__syncthreads();
  }
  }
  double gap=geo[0]-2.*radius;
  if(geo[0]<=2.*radius+fmax(force_cutoff,guard)){
   gap=1./0.;for(int p=tid;p<NP;p+=256)gap=fmin(gap,bounds[p]);gap=reduce_min(gap,temporary);
  }
  if(tid==0){geo[1]=gap;
   if(geo[3]<=target){phases[rep]=3;stop=1;}
   else if(current_time>=end_time){phases[rep]=4;stop=1;}
   else if(initial_phase==2){if(geo[2]>=8.5)phases[rep]=1;stop=1;}
   else if(geo[4]>=far_return){phases[rep]=0;stop=1;}
   else if(geo[2]<=guard){phases[rep]=2;stop=1;}
   else if(stop_at_wide&&geo[0]>exact_center){phases[rep]=6;stop=1;}
   double d=.1*fmax(.05,gap-force_cutoff);h=fmin(hmax,fmax(hmin,d*d/(4.*154.4038628574113)));
   count=geo[0]>exact_center?256:1;count=min(count,int(500-buffer_steps[rep]%500));keep=count;
   if(used+count>noise_steps)stop=1;
  }__syncthreads();if(stop)break;
  if(tid<NB)quaternions[tid]=matrix_q(r+9*tid);__syncthreads();
  for(int step=0;step<count;step++){
   if(tid<NB){double e[6];for(int j=0;j<6;j++){e[j]=0.;for(int k=0;k<6;k++)e[j]+=B[6*j+k]*normals[(((used+step)*replicas+rep)*NB+tid)*6+k];e[j]*=sqrt(h);}
    double angle=sqrt(e[3]*e[3]+e[4]*e[4]+e[5]*e[5]);
    double f=angle==0.?.5:sin(.5*angle)/angle,hh=angle==0.?.25:sin(.25*angle)/angle;
    double4 full=qu(make_double4(f*e[3],f*e[4],f*e[5],cos(.5*angle)));
    double4 half=make_double4(hh*e[3],hh*e[4],hh*e[5],cos(.25*angle));
    double3 dc=qr(qm(quaternions[tid],half),make_double3(e[0],e[1],e[2]));
    for(int j=0;j<3;j++)c[3*tid+j]=wrap(c[3*tid+j]+(j==0?dc.x:(j==1?dc.y:dc.z)),box);
    quaternions[tid]=qu(qm(quaternions[tid],full));q_matrix(quaternions[tid],r+9*tid);
   }__syncthreads();
   if(count>1){double d2min=1./0.;for(int p=tid;p<NP;p+=256){double d2=0.;for(int j=0;j<3;j++){double d=image(c[3*ib[p]+j]-c[3*ia[p]+j],box);d2+=d*d;}d2min=fmin(d2min,d2);}
    double d=sqrt(reduce_min(d2min,temporary));if(tid==0&&d<=exact_center)keep=step+1;__syncthreads();if(keep<count)break;}
  }
  if(tid==0){current_time+=keep*h;buffer_steps[rep]+=keep;used+=count;packets++;
   if(buffer_steps[rep]%500==0)stop=1;}__syncthreads();if(stop)break;
 }
 for(int k=tid;k<NB*3;k+=256)global_c[rep*NB*3+k]=c[k];
 for(int k=tid;k<NB*9;k+=256)global_r[rep*NB*9+k]=r[k];
 if(tid==0){clocks[rep]=current_time;for(int j=0;j<8;j++)metadata[rep*12+j]=geo[j];metadata[rep*12+8]=used;metadata[rep*12+9]=packets;metadata[rep*12+10]=h;metadata[rep*12+11]=stop;}
}

extern "C" __global__ void matrix_quaternions(const double* rotations,double4* q,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)q[i]=matrix_q(rotations+9*i);}
extern "C" __global__ void commit_wide(double* c,double* r,double* clocks,int* phases,
 long long* steps,const double* path_c,const double* path_r,const double* minimum,
 int replicas,int packet_steps,double h,double threshold,double end_time){
 int rep=blockIdx.x,tid=threadIdx.x;if(phases[rep]!=6)return;
 __shared__ int keep;
 if(tid==0){
  keep=min(packet_steps,int(500-steps[rep]%500));
  for(int k=0;k<keep;k++)if(minimum[k*replicas+rep]<=threshold){keep=k+1;break;}
  if(clocks[rep]>=end_time){keep=0;phases[rep]=4;}
 }
 __syncthreads();if(!keep)return;
 for(int i=tid;i<NB*3;i+=256)c[rep*NB*3+i]=path_c[((keep-1)*replicas+rep)*NB*3+i];
 for(int i=tid;i<NB*9;i+=256)r[rep*NB*9+i]=path_r[((keep-1)*replicas+rep)*NB*9+i];
 if(tid==0){clocks[rep]+=keep*h;steps[rep]+=keep;phases[rep]=1;}
}
'''


class ResidentBuffer:
    def __init__(self, local_nodes, B, mobility_center, binding_pairs, box=5000.,
                 bodies=38, device=0, radius=None, horizon=None):
        initialize_cuda_runtime()
        import cupy as cp
        self.cp, self.device = cp, cp.cuda.Device(device)
        self.bodies, self.box = int(bodies), float(box)
        X = np.asarray(local_nodes, dtype=np.float64)
        # With 882 nodes, 48 bodies fit the 48 KiB static shared-memory
        # budget. Check the compiled footprint as well as this shape bound.
        if self.bodies < 2 or self.bodies > 48 or len(X) > 882:
            raise ValueError("This shared-memory implementation supports 2..48 bodies, <=882 nodes")
        self.radius = float(np.linalg.norm(X, axis=1).max()) if radius is None else float(radius)
        self.horizon = float(2*np.linalg.norm(X-mobility_center, axis=1).max()+7.) if horizon is None else float(horizon)
        with self.device:
            self.X, self.B, self.mobility = (cp.asarray(value, dtype=cp.float64) for value in (X, B, mobility_center))
            self.binds = cp.asarray(binding_pairs, dtype=cp.int32)
            i, j = np.triu_indices(self.bodies, 1)
            self.ia, self.ib = cp.asarray(i, dtype=cp.int32), cp.asarray(j, dtype=cp.int32)
            code = _CUDA.replace("__NB__", str(self.bodies)).replace("__NN__", str(len(X)))
            self.module = cp.RawModule(code=code, options=("--std=c++11", "--fmad=false"))
            self.kernel = self.module.get_function("buffer_advance")
            self.shared_memory_bytes = int(self.kernel.attributes['shared_size_bytes'])
            limit = int(cp.cuda.runtime.getDeviceProperties(self.device.id)['sharedMemPerBlock'])
            if self.shared_memory_bytes > limit:
                raise ValueError(f"BUFFER needs {self.shared_memory_bytes} shared bytes; device allows {limit}")
            self.quaternion_kernel = self.module.get_function("matrix_quaternions")
            self.wide_commit = self.module.get_function("commit_wide")
            self._wide_engine = None

    def advance(self, centers, rotations, clocks, phases, buffer_steps, normals,
                *, packet_limit=64, end_time_us=np.inf, stop_at_wide=False,
                check_dmc=False):
        """Mutate persistent device arrays; return only a device metadata table.

        centers (rep,N,3), rotations (rep,N,3,3), clocks/phases/counters (rep,)
        and normals (steps,rep,N,6). No .get()/asnumpy occurs in this method.
        """
        cp = self.cp
        replicas = len(centers)
        if normals.shape[1:] != (replicas, self.bodies, 6):
            raise ValueError("Unexpected normal tape shape")
        with self.device:
            metadata = cp.full((replicas, 12), cp.nan, dtype=cp.float64)
            self.kernel((replicas,), (256,), (centers, rotations, clocks, phases, buffer_steps,
                normals, self.B, self.X, self.mobility, self.ia, self.ib, self.binds, metadata,
                np.int32(replicas), np.int32(len(normals)), np.int32(packet_limit),
                np.int32(bool(stop_at_wide)), np.int32(bool(check_dmc)),
                np.float64(self.box), np.float64(self.radius), np.float64(self.horizon),
                np.float64(6.), np.float64(.001), np.float64(1.e-5), np.float64(7.),
                np.float64(5.), np.float64(80.), np.float64(122.5), np.float64(end_time_us)))
        return metadata

    def advance_wide(self, centers, rotations, clocks, phases, buffer_steps,
                     normals, *, end_time_us=np.inf):
        """Parallel GPU prefix packet, then GPU-only first-endpoint commit.

        No pose or phase data is fetched to the CPU. Non-wide replicas are
        masked during commit. The 500-step boundary and first 80nm crossing
        are honored even when different replicas retain different lengths.
        """
        from gpu_kernels import CupyBufferKernels
        cp = self.cp
        replicas, n, _ = centers.shape
        if len(normals) != 256 or normals.shape[1:] != (replicas, n, 6):
            raise ValueError("Wide packet requires 256 supplied normal endpoints")
        with self.device:
            if self._wide_engine is None:
                self._wide_engine = CupyBufferKernels(bodies=n, box=self.box, device=self.device.id)
            q = cp.empty((replicas, n, 4), dtype=cp.float64)
            self.quaternion_kernel(((replicas*n+127)//128,), (128,),
                                   (rotations, q, np.int32(replicas*n)))
            eta = cp.ascontiguousarray(normals @ self.B.T * np.sqrt(.001))
            path_c, path_r, minimum = self._wide_engine.run(centers, q, eta)
            self.wide_commit((replicas,), (256,), (centers, rotations, clocks, phases,
                buffer_steps, path_c, path_r, minimum, np.int32(replicas), np.int32(256),
                np.float64(.001), np.float64(80.), np.float64(end_time_us)))
