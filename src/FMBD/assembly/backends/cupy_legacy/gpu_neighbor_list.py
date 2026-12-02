"""Reusable stable GPU neighbor lists for campaign rigid-cluster MC.

The builders preserve ascending pair order and the existing 10.5 nm
cutoff. Large bodies use spatial cells rather than an m*m flag array.
Unsupported array layouts or node counts use the dense builder.
Buffers and CUDA functions are initialized lazily on the first rebuild.
"""
from __future__ import annotations

import numpy as np
import cupy as cp


CUDA = r'''
// Each block owns a contiguous tile of 1024 ascending flattened pairs.
extern "C" __global__ void neighbor_flags(
 const double* xyz,const double* centers,double box,int i,int j,int m,
 unsigned char* flags,int* block_counts,double* refs){
 const int tid=threadIdx.x,base=blockIdx.x*1024,total=m*m;
 __shared__ double shift[3];
 __shared__ int counts[256];
 if(tid<3)shift[tid]=-box*nearbyint((centers[3*j+tid]-centers[3*i+tid])/box);
 __syncthreads();
 int count=0;
 for(int q=0;q<4;++q){
  int pair=base+4*tid+q;
  if(pair<total){
   int u=pair/m,v=pair-u*m;
   // Match the baseline's materialized xb=xyz[j]+shift, then xa-xb.
   double b0=xyz[3*(j*m+v)]+shift[0];
   double b1=xyz[3*(j*m+v)+1]+shift[1];
   double b2=xyz[3*(j*m+v)+2]+shift[2];
   double d0=xyz[3*(i*m+u)]-b0;
   double d1=xyz[3*(i*m+u)+1]-b1;
   double d2=xyz[3*(i*m+u)+2]-b2;
   double square=(d0*d0+d1*d1)+d2*d2;
   unsigned char hit=square<=110.25;
   flags[pair]=hit;count+=hit;
  }
 }
 counts[tid]=count;__syncthreads();
 for(int offset=128;offset;offset>>=1){
  if(tid<offset)counts[tid]+=counts[tid+offset];
  __syncthreads();
 }
 if(tid==0)block_counts[blockIdx.x]=counts[0];
 // The reference convention also matches xa and shifted xb exactly.
 for(int k=blockIdx.x*blockDim.x+tid;k<3*m;k+=gridDim.x*blockDim.x){
  refs[k]=xyz[3*i*m+k];
  refs[3*m+k]=xyz[3*j*m+k]+shift[k%3];
 }
}

extern "C" __global__ void neighbor_offsets(
 const int* block_counts,int* block_offsets,int blocks,int* counts,int slot){
 if(threadIdx.x==0){
  int total=0;
  for(int k=0;k<blocks;++k){block_offsets[k]=total;total+=block_counts[k];}
  counts[slot]=total;
 }
}

extern "C" __global__ void neighbor_compact(
 const unsigned char* flags,const int* block_offsets,int total,int* output){
 const int tid=threadIdx.x,base=blockIdx.x*1024;
 __shared__ int scan[256];
 int count=0;
 for(int q=0;q<4;++q){int pair=base+4*tid+q;if(pair<total)count+=flags[pair]!=0;}
 scan[tid]=count;__syncthreads();
 // Exclusive Blelloch scan over each thread's four contiguous entries.
 for(int offset=1;offset<256;offset<<=1){
  int at=(tid+1)*offset*2-1;
  if(at<256)scan[at]+=scan[at-offset];
  __syncthreads();
 }
 if(tid==0)scan[255]=0;
 __syncthreads();
 for(int offset=128;offset;offset>>=1){
  int at=(tid+1)*offset*2-1;
  if(at<256){int left=scan[at-offset];scan[at-offset]=scan[at];scan[at]+=left;}
  __syncthreads();
 }
 int dest=block_offsets[blockIdx.x]+scan[tid];
 for(int q=0;q<4;++q){
  int pair=base+4*tid+q;
  if(pair<total&&flags[pair])output[dest++]=pair;
 }
}
'''


CELL_CUDA = r'''
__device__ int cell_lower_bound(const long long* keys,int n,long long key){
 int lo=0,hi=n;while(lo<hi){int mid=lo+(hi-lo)/2;if(keys[mid]<key)lo=mid+1;else hi=mid;}return lo;
}
extern "C" __global__ void cell_neighbors(
 const double* xa,const double* xb,const double* origin,const double* maximum,
 const long long* keys,const long long* order,int m,int* counts,
 const long long* offsets,int* pairs,int fill){
 int u=blockIdx.x*blockDim.x+threadIdx.x;if(u>=m)return;
 int low[3],high[3];
 for(int q=0;q<3;++q){
  double x=xa[3*u+q];
  // The enlarged cell search is only a candidate filter. Membership below
  // still uses exactly the old FP64 squared-distance arithmetic/cutoff.
  double padding=1.e-9+128.*2.2204460492503131e-16*(fabs(x)+fabs(origin[q])+fabs(maximum[q]));
  if(x<origin[q]-10.5-padding||x>maximum[q]+10.5+padding){if(!fill)counts[u]=0;return;}
  low[q]=(int)fmax(0.,floor((x-10.5-padding-origin[q])/10.5));
  high[q]=(int)fmin(2097151.,floor((x+10.5+padding-origin[q])/10.5));
 }
 int count=0;
 for(int i=low[0];i<=high[0];++i)for(int j=low[1];j<=high[1];++j)for(int k=low[2];k<=high[2];++k){
  long long key=((long long)i<<42)|((long long)j<<21)|k;
  for(int at=cell_lower_bound(keys,m,key);at<m&&keys[at]==key;++at){
   int v=(int)order[at];
   double d0=xa[3*u]-xb[3*v],d1=xa[3*u+1]-xb[3*v+1],d2=xa[3*u+2]-xb[3*v+2];
   double square=(d0*d0+d1*d1)+d2*d2;
   if(square<=110.25){if(fill)pairs[offsets[u]+count]=u*m+v;++count;}
  }
 }
 if(!fill)counts[u]=count;
}
'''


class CellNeighborBuilder:
    """Exact sparse discovery; sort flattened indices to preserve reductions.

    Cells only prune impossible candidates. The materialized periodic image,
    cutoff arithmetic, references, pair ordering and Verlet skin are unchanged.
    Storage is O(m + retained pairs), including for an empty neighbor list.
    """
    def __init__(self, backend=None):
        self.backend = backend
        self.module = cp.RawModule(code=CELL_CUDA,
                                   options=('--std=c++11', '--fmad=false'))
        self.query = self.module.get_function('cell_neighbors')

    def rebuild(self, i, j, slot):
        backend, w = self.backend, self.backend.w
        m = int(w.model.n_node)
        xa = w.xyz[i]
        shift = -w.box * cp.rint((w.c[j]-w.c[i])/w.box)
        xb = cp.ascontiguousarray(w.xyz[j]+shift)
        pairs = self.build(xa, xb)
        if pairs is None:
            dense_rebuild(backend, i, j, slot)
            return
        required = int(pairs.size)
        if hasattr(backend, 'resize_lists'):
            backend.resize_lists(required)
        elif required > backend.lists.shape[1]:
            raise RuntimeError('Neighbor output capacity exhausted')
        backend.lists[slot, :required] = pairs
        backend.counts[slot] = required
        backend.refs[slot, :3*m] = xa.ravel()
        backend.refs[slot, 3*m:] = xb.ravel()

    def build(self, xa, xb):
        """Return sorted flat pair IDs, or None for unencodable coordinates.

        Both inputs already use the caller's selected periodic image. Sharing
        this discovery with routing avoids a separate quadratic flag array.
        """
        m = len(xa)
        origin, maximum = xb.min(axis=0), xb.max(axis=0)
        cells = cp.floor((xb-origin)/10.5).astype(cp.int64)
        if bool(cp.any((cells < 0) | (cells >= 2**21)).get()):
            # Encoding is bounded, not periodically wrapped. Huge/unsupported
            # shapes must fall back, never alias different spatial cells.
            return None
        keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
        order = cp.argsort(keys)
        keys = cp.ascontiguousarray(keys[order])
        order = cp.ascontiguousarray(order, dtype=cp.int64)
        counts = cp.empty(m, dtype=cp.int32)
        offsets = cp.empty(m+1, dtype=cp.int64)
        pairs = cp.empty(1, dtype=cp.int32)
        arguments = (xa, xb, origin, maximum, keys, order, np.int32(m), counts)
        self.query(((m+127)//128,), (128,),
                   (*arguments, offsets, pairs, np.int32(0)))
        offsets[0] = 0
        offsets[1:] = cp.cumsum(counts, dtype=cp.int64)
        required = int(offsets[-1].get())
        if required:
            pairs = cp.empty(required, dtype=cp.int32)
            self.query(((m+127)//128,), (128,),
                       (*arguments, offsets, pairs, np.int32(1)))
            return cp.sort(pairs)
        return cp.empty(0, dtype=cp.int32)


def dense_rebuild(backend, i, j, slot):
    """The original builder, retained for unsupported shapes or layouts."""
    w = backend.w
    m = w.model.n_node
    xa = w.xyz[i]
    shift = -w.box * cp.rint((w.c[j] - w.c[i]) / w.box)
    xb = w.xyz[j] + shift
    square = cp.sum((xa[:, None, :] - xb[None, :, :]) ** 2, axis=2)
    pairs = cp.flatnonzero(square.ravel() <= 110.25).astype(cp.int32)
    if hasattr(backend, 'resize_lists'):
        backend.resize_lists(int(pairs.size))
    backend.lists[slot, :pairs.size] = pairs
    backend.counts[slot] = pairs.size
    backend.refs[slot, :3*m] = xa.ravel()
    backend.refs[slot, 3*m:] = xb.ravel()


class PreallocatedNeighborBuilder:
    def __init__(self, backend, maximum_nodes=16384):
        self.backend = backend
        self.maximum_nodes = maximum_nodes
        self.m = None
        self.module = None
        self.gpu_rebuilds = 0
        self.fallback_rebuilds = 0
        self.cell_builder = None
        self.cell_rebuilds = 0

    def rebuild(self, i, j, slot):
        backend, w = self.backend, self.backend.w
        m = int(w.model.n_node)
        supported = (1 <= m <= self.maximum_nodes
                     and w.xyz.dtype == cp.float64 and w.c.dtype == cp.float64
                     and w.xyz.flags.c_contiguous and w.c.flags.c_contiguous)
        if not supported:
            dense_rebuild(backend, i, j, slot)
            self.fallback_rebuilds += 1
            return
        # Sorting/cell setup outweighs dense GPU discovery for small models
        # (including the archived 882-node six-helix preset).
        if m >= 4096:
            if self.cell_builder is None:
                self.cell_builder = CellNeighborBuilder(backend)
            self.cell_builder.rebuild(i, j, slot)
            self.gpu_rebuilds += 1
            self.cell_rebuilds += 1
            return
        if self.m != m:
            if self.module is None:
                self.module = cp.RawModule(code=CUDA,
                                           options=('--std=c++11', '--fmad=false'))
                self.flag_kernel = self.module.get_function('neighbor_flags')
                self.offset_kernel = self.module.get_function('neighbor_offsets')
                self.compact_kernel = self.module.get_function('neighbor_compact')
            self.m = m
            self.total = m*m
            self.blocks = (self.total+1023)//1024
            self.flags = cp.empty(self.total, dtype=cp.uint8)
            self.block_counts = cp.empty(self.blocks, dtype=cp.int32)
            self.block_offsets = cp.empty(self.blocks, dtype=cp.int32)
        self.flag_kernel((self.blocks,), (256,),
                         (w.xyz, w.c, np.float64(w.box), np.int32(i), np.int32(j),
                          np.int32(m), self.flags, self.block_counts, backend.refs[slot]))
        self.offset_kernel((1,), (256,),
                           (self.block_counts, self.block_offsets, np.int32(self.blocks),
                            backend.counts, np.int32(slot)))
        required=int(backend.counts[slot].get())
        if hasattr(backend,'resize_lists'):backend.resize_lists(required)
        self.compact_kernel((self.blocks,), (256,),
                            (self.flags, self.block_offsets, np.int32(self.total),
                             backend.lists[slot]))
        self.gpu_rebuilds += 1


class SparsePairBuilder:
    """Multi-block discovery without an (m,m,3) FP64 distance tensor.

    Stable ascending flattened indices preserve sparse energy reduction order.
    Large bodies share the cell search used by resident MC. The original
    quadratic byte flags remain available for small/unencodable geometries.
    """
    def __init__(self, *, use_cells=True):
        self.module=cp.RawModule(code=CUDA,options=('--std=c++11','--fmad=false'))
        self.flag=self.module.get_function('neighbor_flags')
        self.m=None
        self.use_cells=bool(use_cells)
        self.cell_builder=None
        self.cell_rebuilds=0

    def build(self, xa, xb):
        m=len(xa)
        if xa.shape!=(m,3) or xb.shape!=(m,3) or m*m>2**31-1:
            raise ValueError('Unsupported homogeneous pair geometry')
        if m == 0:
            return cp.empty(0, dtype=cp.int64), cp.empty(0, dtype=cp.int64)
        if (self.use_cells and m >= 4096
                and xa.dtype == cp.float64 and xb.dtype == cp.float64
                and xa.flags.c_contiguous and xb.flags.c_contiguous):
            if self.cell_builder is None:
                self.cell_builder=CellNeighborBuilder()
            pairs=self.cell_builder.build(xa,xb)
            if pairs is not None:
                self.cell_rebuilds+=1
                pairs=pairs.astype(cp.int64)
                return pairs//m,pairs%m
        if self.m!=m:
            self.m=m;self.blocks=(m*m+1023)//1024
            self.flags=cp.empty(m*m,dtype=cp.uint8)
            self.counts=cp.empty(self.blocks,dtype=cp.int32)
            self.refs=cp.empty(6*m,dtype=cp.float64)
            self.centers=cp.zeros((2,3),dtype=cp.float64)
        xyz=cp.ascontiguousarray(cp.stack((xa,xb)))
        self.flag((self.blocks,),(256,),(xyz,self.centers,np.float64(1.),np.int32(0),np.int32(1),
            np.int32(m),self.flags,self.counts,self.refs))
        pairs=cp.flatnonzero(self.flags).astype(cp.int64)
        return pairs//m,pairs%m
