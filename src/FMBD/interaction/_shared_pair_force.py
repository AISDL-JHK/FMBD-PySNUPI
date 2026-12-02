"""Analytic CUDA derivative of the assembly's finite-support shared pair law.

Only force evaluation is fused. Callers own exact, displacement-guarded
candidate lists and must exclude native binding pairs from the DH list.
FP64, node-wise minimum images and the original C3 switches/capped DH law
are retained. Nodal gather is ordered (no floating-point atomic additions).
"""
from __future__ import annotations

import math
import numpy as np
import torch


CUDA = r'''
__device__ void switching(double r,double a,double b,double* s,double* ds){
 double z=fmin(1.,fmax(0.,(r-a)/(b-a))),t=1.-z;
 *s=t*t*t*t*(1.+z*(4.+z*(10.+20.*z)));
 *ds=-140.*z*z*z*t*t*t/(b-a);
}
extern "C" __global__ void pair_forces(
 const double* x,const long long* pairs,int binding,int total,
 const double* p,double* output){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=total)return;
 int i=pairs[2*k],j=pairs[2*k+1];double d[3],d2=0.;
 for(int a=0;a<3;++a){d[a]=x[3*j+a]-x[3*i+a];
  if(p[a]>0.)d[a]-=nearbyint(d[a]/p[a])*p[a];d2+=d[a]*d[a];}
 double r=sqrt(d2),coefficient=0.;
 if(k<binding){
  double s,ds;switching(r,p[7],p[8],&s,&ds);
  double dr=r-p[4],w=p[5]*exp(-.5*dr*dr/(p[6]*p[6]));
  double derivative=-p[3]*w*(ds-s*dr/(p[6]*p[6]))/(1.+w*s);
  switching(r,p[12],p[13],&s,&ds);
  double e=exp(-p[11]*(r-p[9]));
  derivative+=p[3]*p[10]*(2.*p[11]*(e-e*e)*s+(e*e-2.*e)*ds);
  // torch.linalg.vector_norm defines its gradient at coincident nodes as 0.
  if(r>0.)coefficient=derivative/r;
 }else if(r<=p[15]){
  if(r<1.e-12)coefficient=-p[18]/1.e-12;
  else if(r<p[14])coefficient=-p[18]/r;
  else coefficient=-p[17]*exp(-p[16]*r)*(p[16]/r+1./(r*r))/r;
 }
 for(int a=0;a<3;++a)output[3*k+a]=coefficient*d[a];
}
extern "C" __global__ void gather_forces(
 const long long* pointers,const long long* order,const double* pair_force,
 double* force,int nodes){
 int node=blockIdx.x*blockDim.x+threadIdx.x;if(node>=nodes)return;
 double sum[3]={0.,0.,0.};
 for(long long at=pointers[node];at<pointers[node+1];++at){
  long long endpoint=order[at],pair=endpoint/2;double sign=endpoint%2?-1.:1.;
  for(int a=0;a<3;++a)sum[a]+=sign*pair_force[3*pair+a];
 }
 for(int a=0;a<3;++a)force[3*node+a]=sum[a];
}
'''


def _identity(value):
    try:
        return (value.data_ptr(), value._version, tuple(value.shape),
                value.device, value.dtype)
    except RuntimeError:
        # Inference tensors have no mutation counter. Never cache their layout.
        return None


class SharedPairForce:
    """Sparse analytic forces for capture + Morse + linearly capped DH.

    No autograd or CPU fallback. Parameters mirror the assembly physics JSON.
    Lists may include inactive DH candidates: the physical cutoff is applied
    on every force call. The optional dependency CuPy is imported lazily.
    """

    def __init__(self, physics):
        cap, dock, dh = (physics[k] for k in ('capture', 'docking', 'interbody_DH'))
        kbt = .013806504*float(cap['temperature'])
        rm = float(dh['min_distance_nm'])
        rc = float(dh['force_cutoff_nm'])
        kappa = float(dh['kappa_per_nm'])
        prefactor = float(dh['prefactor_pN_nm2'])
        width = float(cap['width_nm'])
        bounds = [float(cap[k]) for k in ('switch_on_nm', 'cutoff_nm')]
        bounds += [float(dock[k]) for k in ('switch_on_nm', 'cutoff_nm')]
        if not (rm >= 1.e-12 and rc >= rm and width > 0.
                and 0. <= bounds[0] < bounds[1] and 0. <= bounds[2] < bounds[3]):
            raise ValueError('Invalid shared pair-force radial parameters')
        force_cap = prefactor*math.exp(-kappa*rm)*(kappa/rm+1./rm**2)
        self.parameters = [kbt, float(cap['rest_distance_nm']),
            math.expm1(float(cap['depth_kbt'])), width, *bounds[:2],
            float(dock['rest_distance_nm']), float(dock['depth_kbt']),
            float(dock['inverse_range_nm']), *bounds[2:], rm, rc, kappa, prefactor, force_cap]
        if not all(math.isfinite(v) for v in self.parameters):
            raise ValueError('Shared pair-force parameters must be finite')
        self._modules = {}
        self._workspaces = {}

    def __call__(self, x, binding_pairs, dh_candidates, box_nm=None):
        import cupy as cp
        if x.device.type != 'cuda' or x.dtype != torch.float64 or x.ndim != 2 or x.shape[1] != 3:
            raise ValueError('SharedPairForce requires CUDA float64 (N,3) coordinates')
        if x.requires_grad:
            raise ValueError('SharedPairForce does not build autograd graphs')
        for pairs in (binding_pairs, dh_candidates):
            if (pairs.device != x.device or pairs.dtype != torch.int64 or pairs.ndim != 2
                    or pairs.shape[1] != 2 or not pairs.is_contiguous()):
                raise ValueError('Pair lists must be contiguous CUDA int64 (P,2) on the coordinate device')
        if x.shape[0] > 2**31-1 or len(binding_pairs)+len(dh_candidates) > 2**30-1:
            raise ValueError('Shared pair-force geometry is too large')
        box = np.zeros(3) if box_nm is None else np.broadcast_to(np.asarray(box_nm, dtype=float), (3,))
        if box_nm is not None and (not np.isfinite(box).all() or (box <= 0.).any()):
            raise ValueError('box_nm must contain finite positive lengths')
        ids = _identity(binding_pairs), _identity(dh_candidates)
        key = (x.shape[0], x.device, ids, tuple(box))
        stream = torch.cuda.current_stream(x.device).cuda_stream
        with cp.cuda.Device(x.device.index), cp.cuda.ExternalStream(stream), torch.no_grad():
            if x.device.index not in self._modules:
                module = cp.RawModule(code=CUDA, options=('--std=c++11', '--fmad=false'))
                self._modules[x.device.index] = (module.get_function('pair_forces'),
                                                module.get_function('gather_forces'))
            pair_kernel, gather_kernel = self._modules[x.device.index]
            # Keep the source tensors alive: allocator reuse must not disguise
            # a changed list with the same address/version/shape. Each stream
            # owns separate buffers so unfinished work cannot be overwritten.
            workspace_key = (x.device.index, stream)
            workspace = self._workspaces.get(workspace_key)
            if workspace is None or key != workspace['key'] or None in ids:
                pairs = cp.concatenate([cp.from_dlpack(t) for t in (binding_pairs, dh_candidates)])
                flat = pairs.ravel()
                if flat.size and bool(cp.any((flat < 0) | (flat >= len(x))).get()):
                    raise ValueError('Pair node indices are outside the coordinate array')
                # Tie-break by endpoint ID for an explicitly ordered sum.
                endpoint = cp.arange(flat.size, dtype=cp.int64)
                order = cp.argsort(flat*max(1, flat.size)+endpoint)
                pointers = cp.empty(x.shape[0]+1, dtype=cp.int64)
                pointers[0] = 0
                pointers[1:] = cp.cumsum(cp.bincount(flat, minlength=x.shape[0]), dtype=cp.int64)
                workspace = dict(key=key, sources=(binding_pairs, dh_candidates), pairs=pairs,
                    order=order, pointers=pointers,
                    parameters=cp.asarray([*box, *self.parameters], dtype=cp.float64),
                    pair_force=cp.empty((len(pairs), 3), dtype=cp.float64))
                self._workspaces[workspace_key] = workspace
            w = workspace
            nodes, total = x.shape[0], len(w['pairs'])
            result = torch.empty_like(x, memory_format=torch.contiguous_format)
            if total:
                pair_kernel(((total+127)//128,), (128,),
                    (cp.from_dlpack(x.contiguous()), w['pairs'], np.int32(len(binding_pairs)),
                     np.int32(total), w['parameters'], w['pair_force']))
            if nodes:
                gather_kernel(((nodes+127)//128,), (128,),
                    (w['pointers'], w['order'], w['pair_force'], cp.from_dlpack(result), np.int32(nodes)))
            return result
