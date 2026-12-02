"""Fixed-shape, graph-capturable spatial hashing of the shared FP64 pair law.

Cells are rebuilt on the GPU on EVERY evaluation; there is no stale list,
capacity limit, truncated neighbor set, displacement readback or cutoff
approximation. Integer sorting makes each node's gather order deterministic.
"""
from __future__ import annotations

import math
import numpy as np
import torch

from ._shared_pair_force import SharedPairForce


CUDA = r'''
__device__ unsigned int bucket(int x,int y,int z,unsigned int mask){
 return ((unsigned int)x*73856093u^(unsigned int)y*19349663u^
         (unsigned int)z*83492791u)&mask;
}
extern "C" __global__ void cell_keys(const double* x,const double* p,
 int* cells,long long* keys,long long* counts,int* invalid,int n,int mask){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int c[3];for(int a=0;a<3;++a){
  double t=x[3*i+a];if(!isfinite(t)){atomicExch(invalid,1);t=0.;}
  if(p[a]>0.)t-=floor(t/p[a])*p[a];
  double v=floor(t/p[19+a]);
  if(fabs(v)>1073741820.){atomicExch(invalid,1);v=0.;}
  c[a]=(int)v;if(p[a]>0.){int nc=(int)p[22+a];c[a]=(c[a]%nc+nc)%nc;}
  cells[3*i+a]=c[a];
 }
 unsigned int b=bucket(c[0],c[1],c[2],(unsigned int)mask);
 keys[i]=(long long)b*n+i;atomicAdd((unsigned long long*)(counts+b),1ull);
}
extern "C" __global__ void bounds(const double* x,const long long* offsets,
 double* lo,double* hi,int bodies){
 int b=blockIdx.x;if(b>=bodies)return;
 __shared__ double mins[128*3],maxs[128*3];
 for(int a=0;a<3;++a){double l=1.7976931348623157e308,h=-1.7976931348623157e308;
  for(long long i=offsets[b]+threadIdx.x;i<offsets[b+1];i+=blockDim.x){
   double t=x[3*i+a];l=fmin(l,t);h=fmax(h,t);}
  mins[3*threadIdx.x+a]=l;maxs[3*threadIdx.x+a]=h;
 }
 __syncthreads();
 for(int s=blockDim.x/2;s;s/=2){if(threadIdx.x<s)for(int a=0;a<3;++a){
   int at=3*threadIdx.x+a;mins[at]=fmin(mins[at],mins[at+3*s]);
   maxs[at]=fmax(maxs[at],maxs[at+3*s]);}__syncthreads();}
 if(threadIdx.x==0)for(int a=0;a<3;++a){lo[3*b+a]=mins[a];hi[3*b+a]=maxs[a];}
}
__device__ void switching(double r,double a,double b,double* s,double* ds){
 double z=fmin(1.,fmax(0.,(r-a)/(b-a))),t=1.-z;
 *s=t*t*t*t*(1.+z*(4.+z*(10.+20.*z)));
 *ds=-140.*z*z*z*t*t*t/(b-a);
}
__device__ double delta(const double* x,int i,int j,int a,const double* p){
 double d=x[3*j+a]-x[3*i+a];return p[a]>0.?d-nearbyint(d/p[a])*p[a]:d;
}
__device__ double binding_coefficient(double r,const double* p){
 double s,ds;switching(r,p[7],p[8],&s,&ds);
 double dr=r-p[4],w=p[5]*exp(-.5*dr*dr/(p[6]*p[6]));
 double derivative=-p[3]*w*(ds-s*dr/(p[6]*p[6]))/(1.+w*s);
 switching(r,p[12],p[13],&s,&ds);double e=exp(-p[11]*(r-p[9]));
 derivative+=p[3]*p[10]*(2.*p[11]*(e-e*e)*s+(e*e-2.*e)*ds);
 return r>0.?derivative/r:0.;
}
extern "C" __global__ void forces(const double* x,const int* cells,
 const long long* keys,const long long* starts,const long long* owners,
 const long long* native_ptr,const long long* native_nodes,
 const double* lo,const double* hi,const double* p,double* out,
 int n,int bodies,int mask){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 double f[3]={0.,0.,0.};long long begin=native_ptr[i],end=native_ptr[i+1];
 for(long long at=begin;at<end;++at){int j=(int)native_nodes[at];double d[3],r2=0.;
  for(int a=0;a<3;++a){d[a]=delta(x,i,j,a,p);r2+=d[a]*d[a];}
  double c=binding_coefficient(sqrt(r2),p);for(int a=0;a<3;++a)f[a]+=c*d[a];
 }
 bool near=p[0]>0.;
 if(!near)for(int b=0;b<bodies&&!near;++b){if(b==owners[i])continue;
  double r2=0.;for(int a=0;a<3;++a){double v=x[3*i+a];
   double d=fmax(lo[3*b+a]-v,fmax(v-hi[3*b+a],0.));r2+=d*d;}
  near=r2<=p[15]*p[15]*(1.+1.e-12);
 }
 if(near)for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)for(int dz=-1;dz<=1;++dz){
  int shifts[3]={dx,dy,dz},c[3];bool skip=false;
  for(int a=0;a<3;++a){int nc=(int)p[22+a];
   if(p[a]>0.&&((nc==1&&shifts[a]!=0)||(nc==2&&shifts[a]==1)))skip=true;
   c[a]=cells[3*i+a]+shifts[a];if(p[a]>0.)c[a]=(c[a]%nc+nc)%nc;
  }
  if(skip)continue;
  unsigned int b=bucket(c[0],c[1],c[2],(unsigned int)mask);
  for(long long at=starts[b];at<starts[b+1];++at){int j=(int)(keys[at]%n);
   if(owners[i]==owners[j]||cells[3*j]!=c[0]||cells[3*j+1]!=c[1]||cells[3*j+2]!=c[2])continue;
   bool excluded=false;for(long long k=begin;k<end;++k)if(native_nodes[k]==j){excluded=true;break;}
   if(excluded)continue;
   double d[3],r2=0.;for(int a=0;a<3;++a){d[a]=delta(x,i,j,a,p);r2+=d[a]*d[a];}
   double r=sqrt(r2);if(r>p[15])continue;double coef;
   if(r<1.e-12)coef=-p[18]/1.e-12;
   else if(r<p[14])coef=-p[18]/r;
   else coef=-p[17]*exp(-p[16]*r)*(p[16]/r+1./(r*r))/r;
   for(int a=0;a<3;++a)f[a]+=coef*d[a];
  }
 }
 for(int a=0;a<3;++a)out[3*i+a]=f[a];
}
'''

VERLET_CUDA = r'''
extern "C" __global__ void guard_partial(const double* x,const double* ref,
 const double* p,double* partial,int* invalid,int n){
 __shared__ double values[128];int i=blockIdx.x*blockDim.x+threadIdx.x;double r2=0.;
 if(i<n)for(int a=0;a<3;++a){double d=x[3*i+a]-ref[3*i+a];
  if(!isfinite(d)){atomicOr(invalid,1);d=0.;}if(p[a]>0.)d-=nearbyint(d/p[a])*p[a];r2+=d*d;}
 values[threadIdx.x]=r2;__syncthreads();
 for(int s=blockDim.x/2;s;s/=2){if(threadIdx.x<s)values[threadIdx.x]=fmax(values[threadIdx.x],values[threadIdx.x+s]);__syncthreads();}
 if(threadIdx.x==0)partial[blockIdx.x]=values[0];
}
extern "C" __global__ void guard_finish(const double* partial,const double* p,
 const int* built,int* rebuild,int n){
 __shared__ double values[128];double value=0.;
 for(int i=threadIdx.x;i<n;i+=blockDim.x)value=fmax(value,partial[i]);values[threadIdx.x]=value;__syncthreads();
 for(int s=blockDim.x/2;s;s/=2){if(threadIdx.x<s)values[threadIdx.x]=fmax(values[threadIdx.x],values[threadIdx.x+s]);__syncthreads();}
 if(threadIdx.x==0)*rebuild=!*built||4.*values[0]>=p[25]*p[25]*(1.-1.e-10);
}
extern "C" __global__ void guard(const double* x,const double* ref,
 const double* p,const int* built,int* rebuild,int* invalid,int n){
 __shared__ double maxima[128];double value=0.;
 for(int i=threadIdx.x;i<n;i+=blockDim.x){double r2=0.;for(int a=0;a<3;++a){
  double d=x[3*i+a]-ref[3*i+a];if(!isfinite(d)){atomicOr(invalid,1);d=0.;}
  if(p[a]>0.)d-=nearbyint(d/p[a])*p[a];r2+=d*d;}value=fmax(value,r2);}
 maxima[threadIdx.x]=value;__syncthreads();
 for(int s=blockDim.x/2;s;s/=2){if(threadIdx.x<s)maxima[threadIdx.x]=fmax(maxima[threadIdx.x],maxima[threadIdx.x+s]);__syncthreads();}
 if(threadIdx.x==0)*rebuild=!*built||4.*maxima[0]>=p[25]*p[25]*(1.-1.e-10);
}
extern "C" __global__ void linked_cells(const double* x,double* ref,
 const double* p,int* cells,int* heads,int* next,const int* rebuild,int* built,int* invalid,int n,int mask){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||!*rebuild)return;
 int c[3];for(int a=0;a<3;++a){double t=x[3*i+a];ref[3*i+a]=t;
  if(!isfinite(t)){atomicOr(invalid,1);t=0.;}if(p[a]>0.)t-=floor(t/p[a])*p[a];
  double v=floor(t/p[19+a]);if(fabs(v)>1073741820.){atomicOr(invalid,1);v=0.;}
  c[a]=(int)v;if(p[a]>0.){int nc=(int)p[22+a];c[a]=(c[a]%nc+nc)%nc;}
  cells[3*i+a]=c[a];}
 int b=(int)bucket(c[0],c[1],c[2],(unsigned int)mask);
 next[i]=atomicExch(heads+b,i);if(i==0)*built=1;
}
__device__ long long visit_neighbors(int i,const double* x,const double* p,
 const int* cells,const int* heads,const int* next,const long long* owners,
 const long long* native_ptr,const long long* native_nodes,int mask,long long* output){
 long long count=0;double rc=p[15]+p[25];
 for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)for(int dz=-1;dz<=1;++dz){
  int shifts[3]={dx,dy,dz},c[3];bool skip=false;
  for(int a=0;a<3;++a){int nc=(int)p[22+a];
   if(p[a]>0.&&((nc==1&&shifts[a]!=0)||(nc==2&&shifts[a]==1)))skip=true;
   c[a]=cells[3*i+a]+shifts[a];if(p[a]>0.)c[a]=(c[a]%nc+nc)%nc;}
  if(skip)continue;
  int b=(int)bucket(c[0],c[1],c[2],(unsigned int)mask);
  for(int j=heads[b];j>=0;j=next[j]){
   if(owners[i]==owners[j]||cells[3*j]!=c[0]||cells[3*j+1]!=c[1]||cells[3*j+2]!=c[2])continue;
   bool excluded=false;for(long long k=native_ptr[i];k<native_ptr[i+1];++k)if(native_nodes[k]==j){excluded=true;break;}
   if(excluded)continue;
   double r2=0.;for(int a=0;a<3;++a){double d=delta(x,i,j,a,p);r2+=d*d;}
   if(r2>rc*rc*(1.+1.e-12))continue;
   if(output)output[count]=j;++count;
  }
 }
 return count;
}
extern "C" __global__ void neighbor_counts(const double* x,const double* p,
 const int* cells,const int* heads,const int* next,const long long* owners,
 const long long* native_ptr,const long long* native_nodes,const int* rebuild,long long* counts,long long* active,int n,int mask){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||!*rebuild)return;
 counts[i]=visit_neighbors(i,x,p,cells,heads,next,owners,native_ptr,native_nodes,mask,0);
 active[i]=counts[i]>0||native_ptr[i+1]>native_ptr[i];
}
extern "C" __global__ void active_nodes(const long long* active,const long long* prefix,
 const int* rebuild,int* nodes,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n&&*rebuild&&active[i])nodes[prefix[i]-1]=i;}
extern "C" __global__ void neighbor_fill(const double* x,const double* p,
 const int* cells,const int* heads,const int* next,const long long* owners,
 const long long* native_ptr,const long long* native_nodes,const int* rebuild,
 const long long* ptr,long long* nodes,int* invalid,int n,int mask,long long capacity){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||!*rebuild)return;
 if(ptr[n]>capacity){atomicOr(invalid,2);return;}
 long long* out=nodes+ptr[i];long long len=visit_neighbors(i,x,p,cells,heads,next,owners,native_ptr,native_nodes,mask,out);
 // Linked insertion order is nondeterministic; the accepted force summation
 // order is not. Sort each CSR row by node ID before evaluating forces.
 for(long long j=1;j<len;++j){long long v=out[j],k=j;while(k>0&&out[k-1]>v){out[k]=out[k-1];--k;}out[k]=v;}
}
extern "C" __global__ void neighbor_forces(const double* x,const double* p,
 const long long* native_ptr,const long long* native_nodes,
 const long long* ptr,const long long* nodes,const int* invalid,
 const int* active,const long long* prefix,double* out,int n){
 if(*invalid)return;
 int lane=threadIdx.x%32,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 for(int k=warp;k<prefix[n-1];k+=gridDim.x*blockDim.x/32){int i=active[k];
 double f[3]={0.,0.,0.};
 for(long long at=native_ptr[i]+lane;at<native_ptr[i+1];at+=32){int j=(int)native_nodes[at];double d[3],r2=0.;
  for(int a=0;a<3;++a){d[a]=delta(x,i,j,a,p);r2+=d[a]*d[a];}
  double c=binding_coefficient(sqrt(r2),p);for(int a=0;a<3;++a)f[a]+=c*d[a];}
 for(long long at=ptr[i]+lane;at<ptr[i+1];at+=32){int j=(int)nodes[at];double d[3],r2=0.;
  for(int a=0;a<3;++a){d[a]=delta(x,i,j,a,p);r2+=d[a]*d[a];}
  double r=sqrt(r2);if(r>p[15])continue;double c;
  if(r<1.e-12)c=-p[18]/1.e-12;else if(r<p[14])c=-p[18]/r;
  else c=-p[17]*exp(-p[16]*r)*(p[16]/r+1./(r*r))/r;
  for(int a=0;a<3;++a)f[a]+=c*d[a];}
 for(int s=16;s;s/=2)for(int a=0;a<3;++a)f[a]+=__shfl_down_sync(0xffffffffu,f[a],s);
 if(lane==0)for(int a=0;a<3;++a)out[3*i+a]=f[a];}
}
'''


class CellPairForce:
    """Prepared conservative pair forces for a fixed body/binding topology.

    Body node ranges must be contiguous; binding pairs are undirected and
    unique. Unknown/invalid coordinates set a persistent device error flag;
    call check_errors() before publishing a graph-run block/checkpoint.
    Instances/workspaces must not be used concurrently across CUDA streams.
    """

    def __init__(self, physics, counts, binding_pairs, *, device, box_nm=None):
        import cupy as cp
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('CellPairForce requires CUDA')
        if self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        self.counts = tuple(int(v) for v in counts)
        if not self.counts or min(self.counts) <= 0:
            raise ValueError('Positive body node counts required')
        n = sum(self.counts)
        if n >= 2**31:
            raise ValueError('Too many nodes')
        pairs = np.asarray(binding_pairs, dtype=np.int64).reshape(-1, 2)
        if pairs.size and ((pairs < 0).any() or (pairs >= n).any()):
            raise ValueError('Binding indices outside geometry')
        pairs = np.sort(pairs, axis=1)
        if len(np.unique(pairs, axis=0)) != len(pairs) or np.any(pairs[:,0]==pairs[:,1]):
            raise ValueError('Binding pairs must be unique and non-self')
        ids = np.repeat(np.arange(len(self.counts)), self.counts)
        if pairs.size and np.any(ids[pairs[:,0]]==ids[pairs[:,1]]):
            raise ValueError('Binding pairs must join distinct bodies')
        adjacency = np.r_[pairs, pairs[:,::-1]]
        adjacency = adjacency[np.lexsort((adjacency[:,1],adjacency[:,0]))]
        lengths = np.bincount(adjacency[:,0], minlength=n)
        def integer(value):
            return torch.as_tensor(value, device=self.device, dtype=torch.int64)
        self.owners = integer(ids)
        self.body_offsets = integer(np.r_[0,np.cumsum(self.counts)])
        self.native_ptr = integer(np.r_[0,np.cumsum(lengths)])
        self.native_nodes = integer(adjacency[:,1].copy())
        self.box = None if box_nm is None else np.broadcast_to(np.asarray(box_nm,dtype=float),(3,)).copy()
        if self.box is not None and (not np.isfinite(self.box).all() or (self.box<=0.).any()):
            raise ValueError('Positive finite box lengths required')
        shared = SharedPairForce(physics)
        rc = float(physics['interbody_DH']['force_cutoff_nm'])
        if not math.isfinite(rc) or rc <= 0.:
            raise ValueError('Positive finite DH cutoff required')
        safe_rc = rc*(1.+1.e-12)
        nc = np.zeros(3) if self.box is None else np.maximum(1.,np.floor(self.box/safe_rc))
        if not np.isfinite(nc).all() or (nc>2**30).any():
            raise ValueError('Periodic cell count outside integer range')
        widths = np.full(3,safe_rc) if self.box is None else self.box/nc
        parameters = [*(np.zeros(3) if self.box is None else self.box), *shared.parameters, *widths, *nc]
        self.parameters = torch.tensor(parameters,device=self.device,dtype=torch.float64)
        self.n = n
        self.buckets = 1 << max(1,(2*n-1).bit_length())
        self.keys = torch.empty(n,device=self.device,dtype=torch.int64)
        self.sorted_keys = torch.empty_like(self.keys)
        self.sort_indices = torch.empty_like(self.keys)
        self.count_buffer = torch.zeros(self.buckets,device=self.device,dtype=torch.int64)
        self.starts = torch.zeros(self.buckets+1,device=self.device,dtype=torch.int64)
        self.cells = torch.empty((n,3),device=self.device,dtype=torch.int32)
        self.invalid = torch.zeros(1,device=self.device,dtype=torch.int32)
        self.lo = torch.empty((len(self.counts),3),device=self.device,dtype=torch.float64)
        self.hi = torch.empty_like(self.lo)
        with cp.cuda.Device(self.device.index):
            module = cp.RawModule(code=CUDA,options=('--std=c++11','--fmad=false'))
            self.kernels = {name:module.get_function(name) for name in ('cell_keys','bounds','forces')}

    @torch.no_grad()
    def __call__(self, x):
        import cupy as cp
        if x.device != self.device or x.dtype != torch.float64 or x.shape != (self.n,3):
            raise ValueError('Prepared geometry requires matching CUDA float64 (N,3)')
        if x.requires_grad:
            raise ValueError('CellPairForce is not differentiable')
        x = x.contiguous()
        result = torch.empty_like(x)
        def c(value):
            return cp.from_dlpack(value) if isinstance(value,torch.Tensor) else np.int32(value)
        with cp.cuda.Device(self.device.index), cp.cuda.Stream.from_external(torch.cuda.current_stream(self.device)):
            self.count_buffer.zero_()
            self.kernels['cell_keys'](((self.n+127)//128,),(128,),tuple(map(c,
                (x,self.parameters,self.cells,self.keys,self.count_buffer,self.invalid,self.n,self.buckets-1))))
            torch.sort(self.keys,out=(self.sorted_keys,self.sort_indices))
            torch.cumsum(self.count_buffer,0,out=self.starts[1:])
            self.kernels['bounds']((len(self.counts),),(128,),tuple(map(c,
                (x,self.body_offsets,self.lo,self.hi,len(self.counts)))))
            self.kernels['forces'](((self.n+127)//128,),(128,),tuple(map(c,
                (x,self.cells,self.sorted_keys,self.starts,self.owners,self.native_ptr,self.native_nodes,
                 self.lo,self.hi,self.parameters,result,self.n,len(self.counts),self.buckets-1))))
        return result

    def check_errors(self):
        if bool(self.invalid.item()):
            raise FloatingPointError('Nonfinite or out-of-range GPU cell coordinates')


class CachedCellPairForce(CellPairForce):
    """GPU-guarded exact Verlet CSR; no per-step readback or CPU rebuild.

    A device-detected capacity overflow is fatal, NEVER a truncated accepted
    neighbor list. The graph runner restores the entire block on errors.
    Increase capacity for unusually dense configurations before retrying.
    """
    def __init__(self,physics,counts,binding_pairs,*,device,box_nm=None,skin_nm=2.,capacity=None):
        import cupy as cp
        super().__init__(physics,counts,binding_pairs,device=device,box_nm=box_nm)
        if not math.isfinite(skin_nm) or skin_nm<=0.:
            raise ValueError('Positive finite Verlet skin required')
        rc=float(physics['interbody_DH']['force_cutoff_nm'])+skin_nm
        nc=np.zeros(3) if self.box is None else np.maximum(1.,np.floor(self.box/(rc*(1.+1.e-12))))
        if not np.isfinite(nc).all() or (nc>2**30).any():
            raise ValueError('Periodic cell count outside integer range')
        widths=np.full(3,rc*(1.+1.e-12)) if self.box is None else self.box/nc
        values=self.parameters.cpu().tolist()
        values[19:25]=[*widths,*nc]
        self.parameters=torch.tensor([*values,skin_nm],device=self.device,dtype=torch.float64)
        self.capacity=128*self.n if capacity is None else int(capacity)
        if self.capacity<0:raise ValueError('Nonnegative neighbor capacity required')
        self.reference=torch.zeros((self.n,3),device=self.device,dtype=torch.float64)
        self.heads=torch.empty(self.buckets,device=self.device,dtype=torch.int32)
        self.next=torch.empty(self.n,device=self.device,dtype=torch.int32)
        self.built=torch.zeros(1,device=self.device,dtype=torch.int32)
        self.rebuild=torch.ones_like(self.built)
        self.degrees=torch.zeros(self.n,device=self.device,dtype=torch.int64)
        self.active_flags=torch.zeros_like(self.degrees)
        self.active_prefix=torch.empty_like(self.degrees)
        self.active_nodes=torch.empty(self.n,device=self.device,dtype=torch.int32)
        self.partial=torch.empty((self.n+127)//128,device=self.device,dtype=torch.float64)
        self.ptr=torch.zeros(self.n+1,device=self.device,dtype=torch.int64)
        self.nodes=torch.empty(self.capacity,device=self.device,dtype=torch.int64)
        with cp.cuda.Device(self.device.index):
            module=cp.RawModule(code=CUDA+VERLET_CUDA,options=('--std=c++11','--fmad=false'))
            self.vkernels={name:module.get_function(name) for name in ('guard_partial','guard_finish','linked_cells','neighbor_counts','neighbor_fill','active_nodes','neighbor_forces')}

    @torch.no_grad()
    def __call__(self,x):
        import cupy as cp
        if x.device!=self.device or x.dtype!=torch.float64 or x.shape!=(self.n,3):
            raise ValueError('Prepared geometry requires matching CUDA float64 (N,3)')
        if x.requires_grad:raise ValueError('CachedCellPairForce is not differentiable')
        x=x.contiguous();result=torch.zeros_like(x)
        def c(v):return cp.from_dlpack(v) if isinstance(v,torch.Tensor) else np.int32(v)
        blocks=((self.n+127)//128,)
        with cp.cuda.Device(self.device.index),cp.cuda.Stream.from_external(torch.cuda.current_stream(self.device)):
            self.vkernels['guard_partial'](blocks,(128,),tuple(map(c,(x,self.reference,self.parameters,self.partial,self.invalid,self.n))))
            self.vkernels['guard_finish']((1,),(128,),tuple(map(c,(self.partial,self.parameters,self.built,self.rebuild,len(self.partial)))))
            self.heads.fill_(-1)
            self.vkernels['linked_cells'](blocks,(128,),tuple(map(c,(x,self.reference,self.parameters,self.cells,self.heads,self.next,self.rebuild,self.built,self.invalid,self.n,self.buckets-1))))
            common=(x,self.parameters,self.cells,self.heads,self.next,self.owners,self.native_ptr,self.native_nodes,self.rebuild)
            self.vkernels['neighbor_counts'](blocks,(128,),tuple(map(c,(*common,self.degrees,self.active_flags,self.n,self.buckets-1))))
            torch.cumsum(self.degrees,0,out=self.ptr[1:])
            torch.cumsum(self.active_flags,0,out=self.active_prefix)
            self.vkernels['active_nodes'](blocks,(128,),tuple(map(c,(self.active_flags,self.active_prefix,self.rebuild,self.active_nodes,self.n))))
            self.vkernels['neighbor_fill'](blocks,(128,),(*map(c,(*common,self.ptr,self.nodes,self.invalid,self.n,self.buckets-1)),np.int64(self.capacity)))
            self.vkernels['neighbor_forces']((min(256,blocks[0]),),(128,),tuple(map(c,(x,self.parameters,self.native_ptr,self.native_nodes,self.ptr,self.nodes,self.invalid,self.active_nodes,self.active_prefix,result,self.n))))
        return result

    def check_errors(self):
        error=int(self.invalid.item())
        if error&2:
            raise OverflowError(f'GPU Verlet capacity {self.capacity} exceeded (required {int(self.ptr[-1].item())}); no truncated forces may be accepted')
        if error:
            raise FloatingPointError('Nonfinite or out-of-range GPU cell coordinates')
