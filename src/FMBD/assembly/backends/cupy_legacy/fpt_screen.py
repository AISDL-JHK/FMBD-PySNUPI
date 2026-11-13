"""Cached GPU protection-radius check for the custom assembly FPT path."""
import numpy as np
import cupy as cp


CUDA = r'''
extern "C" __global__ void protection_radii(
 const double* c,const double* radius,double* output,int n,double box){
 int t=threadIdx.x;double minimum=__longlong_as_double(0x7ff0000000000000ULL);
 for(int i=t;i<n;i+=256){
  double value=__longlong_as_double(0x7ff0000000000000ULL);
  if(n==1)value=box*.25;
  else for(int j=0;j<n;++j)if(i!=j){
   double square=0.;for(int a=0;a<3;++a){
    double d=c[3*i+a]-c[3*j+a];d-=box*nearbyint(d/box);square+=d*d;
   }
   double gap=sqrt(square)-radius[i]-radius[j]-7.;
   value=fmin(value,.5*gap);
  }
  output[i]=value;minimum=fmin(minimum,value);
 }
 __shared__ double reduced[256];reduced[t]=minimum;__syncthreads();
 for(int step=128;step;step>>=1){
  if(t<step)reduced[t]=fmin(reduced[t],reduced[t+step]);__syncthreads();
 }
 if(t==0)output[n]=reduced[0];
}
'''


class FPTScreen:
    def __init__(self, box):
        self.box = float(box)
        self.kernel = cp.RawKernel(CUDA, 'protection_radii',
                                   options=('--std=c++11', '--fmad=false'))
        self.signature = None
        self.counters = dict(calls=0, rejected=0, layout_rebuilds=0, threshold_fallbacks=0)

    def evaluate(self, centers, clusters):
        signature = tuple((id(c), c.radius, c.diffusion) for c in clusters)
        n = len(clusters)
        if signature != self.signature:
            self.radius = cp.asarray([c.radius for c in clusters], dtype=cp.float64)
            self.diffusion = cp.asarray([c.diffusion for c in clusters], dtype=cp.float64)
            self.output = cp.empty(n+1, dtype=cp.float64)
            self.signature = signature
            self.counters['layout_rebuilds'] += 1
        self.kernel((1,), (256,), (centers, self.radius, self.output,
                                  np.int32(n), np.float64(self.box)))
        minimum = float(self.output[n].get())
        radii = self.output[:n]
        # Retain the original CuPy reduction at the decision boundary, where
        # changing the order of three squared terms could change a last bit.
        if n > 1 and abs(minimum-110.) <= 1.e-9:
            delta = centers[:, None]-centers[None]
            delta -= self.box*cp.rint(delta/self.box)
            gaps = cp.linalg.norm(delta, axis=2)-self.radius[:, None]-self.radius[None, :]-7.
            cp.fill_diagonal(gaps, cp.inf)
            radii = .5*gaps.min(axis=1)
            minimum = float(radii.min().get())
            self.counters['threshold_fallbacks'] += 1
        self.counters['calls'] += 1
        self.counters['rejected'] += int(minimum < 110.)
        return radii, minimum
