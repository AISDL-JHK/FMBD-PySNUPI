"""Fused sparse DH/binding energy and Verlet check, no change to the potential."""
import math
import numpy as np
import cupy as cp


CUDA = r'''
#define INFINITY __longlong_as_double(0x7ff0000000000000ULL)
extern "C" __global__ void copy_reference(const double* xa,const double* xb,
 const double* ca,const double* cb,double* out,int n,double box){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=3*n)return;int a=k%3;
 out[k]=xa[k];out[3*n+k]=xb[k]-box*nearbyint((cb[a]-ca[a])/box);
}
__device__ double sw(double r,double a,double b){
 double z=fmin(1.,fmax(0.,(r-a)/(b-a))),t=1.-z;
 return t*t*t*t*(1.+z*(4.+z*(10.+20.*z)));
}
extern "C" __global__ void evaluate(
 const double* xa,const double* xb,const double* ca,const double* cb,
 const double* refa,const double* refb,const long long* ia,const long long* ib,
 const int* pairs,const unsigned char* allowed,const double* bind,
 const double* p,double* result,int nodes,int count,int energy){
 int t=threadIdx.x,k0=blockIdx.x*blockDim.x+t,stride=gridDim.x*blockDim.x;double shift[3];
 for(int a=0;a<3;++a)shift[a]=-p[0]*nearbyint((cb[a]-ca[a])/p[0]);
 double ma=0.,mb=0.,minimum=INFINITY,value=0.;
 for(int k=k0;k<nodes;k+=stride){
  double aa=0.,bb=0.;for(int a=0;a<3;++a){
   double da=xa[3*k+a]-refa[3*k+a],db=xb[3*k+a]+shift[a]-refb[3*k+a];
   aa+=da*da;bb+=db*db;
  }ma=fmax(ma,aa);mb=fmax(mb,bb);
 }
 for(int k=k0;k<count;k+=stride){
  int i=ia[k],j=ib[k];double d2=0.;
  for(int a=0;a<3;++a){double d=xb[3*j+a]+shift[a]-xa[3*i+a];d2+=d*d;}
  double d=sqrt(d2);minimum=fmin(minimum,d);
  if(energy && d<=p[2]){
   bool eligible=true;for(int b=0;b<BP;++b)
    if(allowed[b] && i==pairs[2*b] && j==pairs[2*b+1])eligible=false;
   if(eligible){double r=fmax(d,p[3]);
    value+=(p[4]*exp(-p[5]*r)/r-p[6]+p[7]*fmax(p[3]-d,0.))/p[8];}
  }
 }
 if(energy)for(int b=k0;b<BP;b+=stride)if(allowed[b]){
  int i=pairs[2*b],j=pairs[2*b+1];double d2=0.;
  for(int a=0;a<3;++a){double d=xb[3*j+a]+shift[a]-xa[3*i+a];d2+=d*d;}
  double d=sqrt(d2);const double* v=bind+4*(b%HP);
  value-=log1p(p[9]*exp(-.5*(d-v[0])*(d-v[0]))*sw(d,4.,6.));
  double e=exp(-v[3]*(d-v[1]));value+=v[2]*(e*e-2.*e)*sw(d,1.,2.);
 }
 __shared__ double sums[256],maxa[256],maxb[256],mins[256];
 sums[t]=value;maxa[t]=ma;maxb[t]=mb;mins[t]=minimum;__syncthreads();
 for(int s=128;s;s>>=1){if(t<s){sums[t]+=sums[t+s];maxa[t]=fmax(maxa[t],maxa[t+s]);
  maxb[t]=fmax(maxb[t],maxb[t+s]);mins[t]=fmin(mins[t],mins[t+s]);}__syncthreads();}
 if(t==0){result[4*blockIdx.x]=sums[0];result[4*blockIdx.x+1]=maxa[0];
  result[4*blockIdx.x+2]=maxb[0];result[4*blockIdx.x+3]=mins[0];}
}
extern "C" __global__ void finish(const double* partial,double* result,int n,double skin){
 int t=threadIdx.x;__shared__ double v[256],a[256],b[256],m[256];
 v[t]=t<n?partial[4*t]:0.;a[t]=t<n?partial[4*t+1]:0.;
 b[t]=t<n?partial[4*t+2]:0.;m[t]=t<n?partial[4*t+3]:INFINITY;__syncthreads();
 for(int s=128;s;s>>=1){if(t<s){v[t]+=v[t+s];a[t]=fmax(a[t],a[t+s]);
  b[t]=fmax(b[t],b[t+s]);m[t]=fmin(m[t],m[t+s]);}__syncthreads();}
 if(t==0){result[0]=v[0];result[1]=sqrt(a[0])+sqrt(b[0])>skin;result[2]=m[0];}
}
extern "C" __global__ void certify(
 const double* xa,const double* xb,const double* na,const double* nb,
 const double* ca,const double* cb,const double* nca,const double* ncb,
 const double* ra,const double* rb,const int* pairs,const unsigned char* allowed,
 double* out,int n,double box,double refmin){
 int t=threadIdx.x;double amax=0.,bmax=0.,shifts[4][3];
 for(int a=0;a<2;++a)for(int b=0;b<2;++b)for(int q=0;q<3;++q)
  shifts[2*a+b][q]=-box*nearbyint(((b?ncb:cb)[q]-(a?nca:ca)[q])/box);
 for(int k=t;k<n;k+=256){
  for(int a=0;a<2;++a){double d2=0.;for(int q=0;q<3;++q){
   double d=(a?na:xa)[3*k+q]-ra[3*k+q];d2+=d*d;}amax=fmax(amax,d2);}
  for(int a=0;a<2;++a)for(int b=0;b<2;++b){double d2=0.;for(int q=0;q<3;++q){
   double d=(b?nb:xb)[3*k+q]+shifts[2*a+b][q]-rb[3*k+q];d2+=d*d;}bmax=fmax(bmax,d2);}
 }
 __shared__ double a[256],b[256];__shared__ int capture;
 if(t==0)capture=0;__syncthreads();
 if(t<BP && allowed[t]){int i=pairs[2*t],j=pairs[2*t+1];
  for(int aa=0;aa<2;++aa)for(int bb=0;bb<2;++bb){double d2=0.;for(int q=0;q<3;++q){
   double d=(bb?nb:xb)[3*j+q]+shifts[2*aa+bb][q]-(aa?na:xa)[3*i+q];d2+=d*d;}
   if(d2<=(6.+1.e-8)*(6.+1.e-8))atomicExch(&capture,1);}}
 a[t]=amax;b[t]=bmax;__syncthreads();
 for(int s=128;s;s>>=1){if(t<s){a[t]=fmax(a[t],a[t+s]);b[t]=fmax(b[t],b[t+s]);}__syncthreads();}
 if(t==0){out[0]=refmin-sqrt(a[0])-sqrt(b[0]);out[1]=capture;}
}
'''


class FusedPairEnergy:
    def __init__(self, energy):
        self.e = energy
        module = cp.RawModule(code=f"#define HP {len(energy.pairs)//2}\n#define BP {len(energy.pairs)}\n"+CUDA, options=('--std=c++11', '--fmad=false'))
        self.kernel = module.get_function('evaluate')
        self.finish = module.get_function('finish')
        self.certify_kernel = module.get_function('certify')
        self.copy_reference = module.get_function('copy_reference')
        self.out = cp.empty(3, dtype=cp.float64)
        self.partial = cp.empty((64, 4), dtype=cp.float64)
        self.pairs = energy.pairs.astype(cp.int32)
        self.params = cp.asarray([energy.w.box, energy.skin, energy.cutoff, energy.rmin,
                                 energy.prefactor, energy.kappa, energy.shift, energy.cap,
                                 .013806504*300., math.expm1(8.)], dtype=cp.float64)
        self.binding = cp.stack((energy.rest, energy.dock_rest, energy.depth, energy.alpha), axis=1)
        self.allowed_cache = {}
        self.minima = {}
        self.certificate_refs = {}

    def allowed(self, i, j):
        w = self.e.w
        signature = ((i, 'L') in w.occupied, (i, 'R') in w.occupied,
                     (j, 'L') in w.occupied, (j, 'R') in w.occupied,
                     (i, 'R', j, 'L') in w.bonds, (i, 'L', j, 'R') in w.bonds)
        key = i, j, signature
        if key not in self.allowed_cache:
            mask = np.zeros(len(self.pairs), dtype=np.uint8)
            mask[self.e.allowed(i, j)] = 1
            self.allowed_cache[key] = cp.asarray(mask)
        return self.allowed_cache[key]

    def raw_geometry(self, i, j, override):
        w = self.e.w
        override = {} if override is None else override
        ca, xa = override.get(i, (w.c[i], w.xyz[i]))
        cb, xb = override.get(j, (w.c[j], w.xyz[j]))
        return ca, xa, cb, xb

    def rebuild(self, i, j, override):
        xa, xb = self.e.geometry(i, j, override)
        from .gpu_neighbor_list import SparsePairBuilder
        if not hasattr(self, '_builder'):self._builder=SparsePairBuilder()
        ia,ib=self._builder.build(xa,xb)
        cached = cp.ascontiguousarray(ia), cp.ascontiguousarray(ib), xa.copy(), xb.copy()
        self.e.cache[i,j]=cached
        distance=cp.linalg.norm(xa[ia]-xb[ib],axis=1)
        minimum=float(distance.min().get()) if len(ia) else self.e.radius
        self.minima[i,j]=(id(cached[2]),id(cached[3]),minimum)
        return cached

    def certify_zero(self, i, j, trial_c, trial_xyz):
        cached = self.e.cache.get((i, j))
        ref = self.minima.get((i, j))
        recent=self.certificate_refs.get((i,j))
        if recent is not None:
            points,refmin=recent;ra,rb=points[0],points[1]
        else:
            if cached is None or ref is None or ref[:2] != (id(cached[2]), id(cached[3])):
                return False
            ra,rb=cached[2:];refmin=ref[2]
        w = self.e.w
        self.certify_kernel((1,), (256,), (w.xyz[i], w.xyz[j], trial_xyz[i], trial_xyz[j],
            w.c[i], w.c[j], trial_c[i], trial_c[j], ra,rb,self.pairs,self.allowed(i,j),self.out,
            np.int32(w.model.n_node), np.float64(w.box), np.float64(refmin)))
        # Triangle inequality for every node pair and all old/new poses.
        result=cp.asnumpy(self.out[:2])
        return result[0]>self.e.cutoff+1.e-8 and result[1]==0.

    def evaluate(self, i, j, override=None, energy=True):
        # Caller has screened enclosing spheres. Sparse lists are shared with
        # the original route/geometry methods, including their 2 nm skin.
        cached = self.e.cache.get((i, j))
        if cached is None:
            cached = self.rebuild(i, j, override)
        elif cached[0].strides != (8,) or cached[1].strides != (8,):
            # CuPy nonzero returns strided columns of a shared index array.
            cached = (cp.ascontiguousarray(cached[0]), cp.ascontiguousarray(cached[1]), *cached[2:])
            self.e.cache[i, j] = cached
        ca, xa, cb, xb = self.raw_geometry(i, j, override)
        mask = self.allowed(i, j)
        for attempt in range(2):
            ia, ib, refa, refb = cached
            blocks = min(64, max(1, (max(xa.shape[0], ia.size)+255)//256))
            self.kernel((blocks,), (256,), (xa, xb, ca, cb, refa, refb, ia, ib,
                self.pairs, mask, self.binding, self.params, self.partial,
                np.int32(xa.shape[0]), np.int32(ia.size), np.int32(energy)))
            self.finish((1,), (256,), (self.partial, self.out, np.int32(blocks), np.float64(self.e.skin)))
            result = cp.asnumpy(self.out)
            if not result[1]:
                if not energy:
                    # Routing has just computed a current node minimum. Copy
                    # this reference once rather than retaining a progressively
                    # looser old Verlet reference for the zero-energy proof.
                    # Unlisted pairs remain farther than radius-skin, so cap
                    # the sparse minimum there to retain a rigorous lower bound.
                    minimum=min(float(result[2]),self.e.radius-self.e.skin)
                    if minimum>self.e.cutoff:
                        recent=self.certificate_refs.get((i,j))
                        points=recent[0] if recent is not None else cp.empty((2,xa.shape[0],3),dtype=cp.float64)
                        self.copy_reference(((xa.size+127)//128,),(128,),
                            (xa,xb,ca,cb,points,np.int32(xa.shape[0]),np.float64(self.e.w.box)))
                        self.certificate_refs[i,j]=(points,minimum)
                return float(result[0]), float(result[2]) if ia.size else self.e.radius
            cached = self.rebuild(i, j, override)
        raise RuntimeError('Verlet references changed during a pair energy evaluation')

    def value(self, i, j, override=None):
        return self.evaluate(i, j, override)[0]

    def minimum_nodes(self, i, j):
        return self.evaluate(i, j, energy=False)[1]
