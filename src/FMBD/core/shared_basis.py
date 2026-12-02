"""FP64 small-batch basis maps that read a shared tall matrix only once.

Opt-in inference path used by the CUDA graph runner, not an autograd
replacement. Unlike strided batched GEMV, a tile reuses each basis element
across all bodies with the same model. No precision/mode truncation.
"""
import numpy as np
import torch


SOURCE=r'''
#define BATCH @BATCH@
extern "C" __global__ void basis_forward(const double* phi,const double* q,
 double* out,int rows,int modes){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
 if(row>=rows)return;double values[BATCH]={0.};
 for(int m=lane;m<modes;m+=32){double p=phi[(long long)row*modes+m];
  #pragma unroll
  for(int b=0;b<BATCH;++b)values[b]+=p*q[b*modes+m];}
 for(int s=16;s;s/=2){
  #pragma unroll
  for(int b=0;b<BATCH;++b)values[b]+=__shfl_down_sync(0xffffffffu,values[b],s);}
 if(lane==0){
  #pragma unroll
  for(int b=0;b<BATCH;++b)out[(long long)b*rows+row]=values[b];}
}
extern "C" __global__ void basis_transpose_partial(const double* phi,
 const double* f,double* partial,int rows,int modes){
 int m=blockIdx.x*32+threadIdx.x,start=blockIdx.y*512;
 double values[BATCH]={0.};
 if(m<modes)for(int r=start+threadIdx.y;r<rows&&r<start+512;r+=8){double p=phi[(long long)r*modes+m];
  #pragma unroll
  for(int b=0;b<BATCH;++b)values[b]+=p*f[(long long)b*rows+r];}
 __shared__ double reduction[BATCH][8][32];
 #pragma unroll
 for(int b=0;b<BATCH;++b)reduction[b][threadIdx.y][threadIdx.x]=values[b];
 __syncthreads();
 if(threadIdx.y==0&&m<modes){
  #pragma unroll
  for(int b=0;b<BATCH;++b){double sum=0.;for(int j=0;j<8;++j)sum+=reduction[b][j][threadIdx.x];
   partial[((long long)blockIdx.y*BATCH+b)*modes+m]=sum;}}
}
extern "C" __global__ void basis_transpose_finish(const double* partial,
 double* out,int modes,int chunks){
 int at=blockIdx.x*blockDim.x+threadIdx.x;if(at>=BATCH*modes)return;
 double sum=0.;for(int j=0;j<chunks;++j)sum+=partial[(long long)j*BATCH*modes+at];out[at]=sum;
}
'''


class SharedBasisMap:
    def __init__(self,basis,batch):
        import cupy as cp
        if basis.device.type!='cuda' or basis.dtype!=torch.float64 or not basis.is_contiguous() or basis.requires_grad:
            raise ValueError('Shared basis requires contiguous, no-grad CUDA FP64')
        if not 1<=batch<=16:raise ValueError('Shared basis supports up to 16 simultaneous RHS')
        self.basis=basis
        self.batch=batch
        self.rows,self.modes=basis.shape
        self.chunks=(self.rows+511)//512
        self.forward_mode='custom'
        self.transpose_mode='custom'
        self.tuning={}
        with cp.cuda.Device(basis.device.index):
            # cuBLAS also uses correctly rounded FP64 FMA. Do not enable
            # fast-math, TF32, reduced accumulation or lower-precision input.
            module=cp.RawModule(code=SOURCE.replace('@BATCH@',str(batch)),options=('--std=c++11',))
            self.forward_kernel=module.get_function('basis_forward')
            self.partial_kernel=module.get_function('basis_transpose_partial')
            self.finish_kernel=module.get_function('basis_transpose_finish')

    def forward(self,q):
        import cupy as cp
        if q.shape!=(self.batch,self.modes) or q.requires_grad or q.device!=self.basis.device or q.dtype!=torch.float64:
            raise ValueError('Shared forward shape/autograd mismatch')
        if self.forward_mode=='bmm':
            return torch.bmm(self.basis.expand(self.batch,-1,-1),q[:,:,None]).squeeze(-1)
        if self.forward_mode=='mm':
            return (self.basis@q.T).T.contiguous()
        q=q.contiguous();out=q.new_empty((self.batch,self.rows))
        with cp.cuda.Device(q.device.index),cp.cuda.Stream.from_external(torch.cuda.current_stream(q.device)):
            self.forward_kernel(((self.rows*32+127)//128,),(128,),
                (cp.from_dlpack(self.basis),cp.from_dlpack(q),cp.from_dlpack(out),np.int32(self.rows),np.int32(self.modes)))
        return out

    def transpose(self,f):
        import cupy as cp
        if f.shape!=(self.batch,self.rows) or f.requires_grad or f.device!=self.basis.device or f.dtype!=torch.float64:
            raise ValueError('Shared transpose shape/autograd mismatch')
        if self.transpose_mode=='bmm':
            return torch.bmm(f[:,None],self.basis.expand(self.batch,-1,-1)).squeeze(1)
        if self.transpose_mode=='mm':
            return f@self.basis
        f=f.contiguous();out=f.new_empty((self.batch,self.modes))
        partial=f.new_empty((self.chunks,self.batch,self.modes))
        with cp.cuda.Device(f.device.index),cp.cuda.Stream.from_external(torch.cuda.current_stream(f.device)):
            self.partial_kernel(((self.modes+31)//32,self.chunks),(32,8),
                (cp.from_dlpack(self.basis),cp.from_dlpack(f),cp.from_dlpack(partial),np.int32(self.rows),np.int32(self.modes)))
            self.finish_kernel(((out.numel()+127)//128,),(128,),
                (cp.from_dlpack(partial),cp.from_dlpack(out),np.int32(self.modes),np.int32(self.chunks)))
        return out

    def tune(self):
        """Select each exact FP64 implementation outside the production graph.

        Tuning uses zeros, not the simulation RNG, and graph replays so Python
        dispatch cannot bias the comparison. Only modes/timing are cached.
        """
        # Events without an explicit stream use the CURRENT device. A plan on
        # another GPU must time its own kernels, not an idle coordinator stream.
        with torch.cuda.device(self.basis.device):
            self._tune_on_device()

    def _tune_on_device(self):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Warm up shared basis plans before graph capture')
        key=(self.basis.device,self.rows,self.modes,self.batch)
        if key in _TUNING:
            self.forward_mode,self.transpose_mode,self.tuning=_TUNING[key]
            return
        q=self.basis.new_zeros((self.batch,self.modes))
        f=self.basis.new_zeros((self.batch,self.rows))
        stream=torch.cuda.Stream(device=self.basis.device)
        stream.wait_stream(torch.cuda.current_stream(self.basis.device))
        selected=[];all_timings={}
        for field,method,value in (('forward_mode',self.forward,q),('transpose_mode',self.transpose,f)):
            times={}
            for mode in ('bmm','mm','custom'):
                setattr(self,field,mode)
                with torch.cuda.stream(stream):
                    for _ in range(3):method(value)
                torch.cuda.current_stream(self.basis.device).wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    output=method(value)
                graph.replay()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(16):graph.replay()
                end.record();end.synchronize()
                times[mode]=start.elapsed_time(end)/16.
                del output,graph
            mode=min(times,key=times.get)
            setattr(self,field,mode);selected.append(mode);all_timings[field]=times
        self.tuning=all_timings
        _TUNING[key]=(*selected,all_timings)


_TUNING={}


def shared_map(group,basis,label='position'):
    if not getattr(group,'_cuda_shared_basis',False) or not group.shared or not 2<=len(group.bodies)<=16:
        return None
    key=(id(basis),basis._version,len(group.bodies))
    cache=getattr(group,'_shared_linear_maps',None)
    if cache is None:
        cache={}
        group._shared_linear_maps=cache
    cached=cache.get(label)
    if cached is None or cached[0]!=key:
        plan=SharedBasisMap(basis,len(group.bodies))
        plan.tune()
        cached=(key,plan)
        cache[label]=cached
    if label=='position':group._shared_basis_map=cached
    return cached[1]
