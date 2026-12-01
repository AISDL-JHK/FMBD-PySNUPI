"""Reusable stable GPU neighbor lists for campaign rigid-cluster MC.

The three kernels preserve ascending pair order and the existing 10.5 nm
cutoff. Unsupported array layouts or node counts use the dense builder.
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


def dense_rebuild(backend, i, j, slot):
    """The original builder, retained for unsupported shapes or layouts."""
    w = backend.w
    m = w.model.n_node
    xa = w.xyz[i]
    shift = -w.box * cp.rint((w.c[j] - w.c[i]) / w.box)
    xb = w.xyz[j] + shift
    square = cp.sum((xa[:, None, :] - xb[None, :, :]) ** 2, axis=2)
    pairs = cp.flatnonzero(square.ravel() <= 110.25).astype(cp.int32)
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
    Only flags occupy O(m²) bytes; the retained index list is compact.
    """
    def __init__(self):
        self.module=cp.RawModule(code=CUDA,options=('--std=c++11','--fmad=false'))
        self.flag=self.module.get_function('neighbor_flags')
        self.m=None

    def build(self, xa, xb):
        m=len(xa)
        if xa.shape!=(m,3) or xb.shape!=(m,3) or m*m>2**31-1:
            raise ValueError('Unsupported homogeneous pair geometry')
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
