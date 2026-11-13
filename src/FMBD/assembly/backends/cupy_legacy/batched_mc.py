"""GPU broad phase and batch commit for the custom hybrid assembly runner.

Both endpoints of every MC proposal are screened. An isolated proposal has
zero interaction energy for every old/new choice of every other proposal;
only those independent moves may bypass sequential Metropolis evaluation.
The physical step, proposal distribution, permutation and acceptance draws
are the same as in the original runner.
"""
from __future__ import annotations

import math
import numpy as np
import cupy as cp


MC_CUDA = r'''
extern "C" __global__ void mc_trial_nodes(const double* pc,const double* pr,const int* group,
 const double* nodes,const double* current,double* trial,int n,int nn){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n*nn)return;int g=group[k/nn];
 if(g<0){for(int q=0;q<3;++q)trial[3*k+q]=current[3*k+q];return;}
 const double* r=pr+9*g;const double* x=nodes+3*k;
 for(int q=0;q<3;++q)trial[3*k+q]=r[3*q]*x[0]+r[3*q+1]*x[1]+r[3*q+2]*x[2]+pc[3*g+q];
}
extern "C" __global__ void mc_trial_geometry(
 const double* pc,const double* pr,const int* group,const double* offsets,
 const double* orientations,const double* current_c,const double* current_R,
 const double* radii,double* trial_c,double* trial_R,double* bounds,int n) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int g=group[i];
 if(g<0){
  for(int k=0;k<3;++k)trial_c[3*i+k]=current_c[3*i+k];
  for(int k=0;k<9;++k)trial_R[9*i+k]=current_R[9*i+k];
 }else{
  const double* r=pr+9*g;const double* o=offsets+3*i;
  const double* t=orientations+9*i;
  for(int k=0;k<3;++k){
   trial_c[3*i+k]=r[3*k]*o[0]+r[3*k+1]*o[1]+r[3*k+2]*o[2]+pc[3*g+k];
   for(int j=0;j<3;++j)
    trial_R[9*i+3*k+j]=r[3*k]*t[j]+r[3*k+1]*t[3+j]+r[3*k+2]*t[6+j];
  }
 }
 bounds[2*i]=radius_bound(current_R+9*i,radii[i]);
 bounds[2*i+1]=radius_bound(trial_R+9*i,radii[i]);
}

extern "C" __global__ void mc_candidates(
 const double* old_c,const double* trial_c,const double* bounds,
 const int* group,const int* owner,int* packet,int n,int ng,double box,double cutoff) {
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n*n)return;
 int i=k/n,j=k%n;
 if(i>=j || owner[i]==owner[j] || (group[i]<0 && group[j]<0))return;
 // Testing all four combinations is necessary: an earlier MH proposal may
 // be accepted or rejected. Testing only the current geometry is unsafe.
 bool hit=false;
 for(int a=0;a<2;++a)for(int b=0;b<2;++b){
  const double* ci=(a?trial_c:old_c)+3*i;
  const double* cj=(b?trial_c:old_c)+3*j;
  double x=cj[0]-ci[0],y=cj[1]-ci[1],z=cj[2]-ci[2];
  x-=box*nearbyint(x/box);y-=box*nearbyint(y/box);z-=box*nearbyint(z/box);
  double r=bounds[2*i+a]+bounds[2*j+b]+cutoff;
  // Also cover subtraction/coordinate roundoff for unwrapped periodic poses.
  r+=1.e-10+128.*2.2204460492503131e-16*(r+box+
      fabs(ci[0])+fabs(ci[1])+fabs(ci[2])+fabs(cj[0])+fabs(cj[1])+fabs(cj[2]));
  hit=hit || (x*x+y*y+z*z<=r*r);
 }
 if(hit){
  packet[ng+k]=1;
  if(group[i]>=0)atomicExch(packet+group[i],1);
  if(group[j]>=0)atomicExch(packet+group[j],1);
 }
}

extern "C" __global__ void mc_commit_free(
 const double* pc,const double* pr,const int* group,const int* packet,
 const double* local_nodes,const double* trial_c,const double* trial_R,
 double* cluster_c,double* cluster_R,double* c,double* R,double* xyz,
 int n,int nn,int ng) {
 int k=blockIdx.x*blockDim.x+threadIdx.x;
 if(k<ng && !packet[k]){
  for(int a=0;a<3;++a)cluster_c[3*k+a]=pc[3*k+a];
  for(int a=0;a<9;++a)cluster_R[9*k+a]=pr[9*k+a];
 }
 if(k>=n*nn)return;
 int i=k/nn,g=group[i];if(g<0 || packet[g])return;
 const double* r=pr+9*g;const double* x=local_nodes+3*k;
 for(int a=0;a<3;++a)
  xyz[3*k+a]=r[3*a]*x[0]+r[3*a+1]*x[1]+r[3*a+2]*x[2]+pc[3*g+a];
 if(k%nn==0){
  for(int a=0;a<3;++a)c[3*i+a]=trial_c[3*i+a];
  for(int a=0;a<9;++a)R[9*i+a]=trial_R[9*i+a];
 }
}
'''


class BatchedRigidMC:
    """Cached heterogeneous cluster layout, refreshed on membership changes."""
    def __init__(self, world, pose_cuda):
        self.w = world
        module = cp.RawModule(code=pose_cuda+MC_CUDA,
                              options=('--std=c++11', '--fmad=false'))
        self.trial_geometry = module.get_function('mc_trial_geometry')
        self.candidates = module.get_function('mc_candidates')
        self.commit_free = module.get_function('mc_commit_free')
        self.trial_nodes = module.get_function('mc_trial_nodes')
        self.signature = None
        self.current_energy = {}
        self.counters = dict(sweeps=0, free_proposals=0, narrow_proposals=0,
                             candidate_pairs=0, energy_calls=0, layout_rebuilds=0,
                             node_certified_pairs=0)

    def layout(self, inactive):
        w = self.w
        signature = (tuple((key, id(cl), cl.members) for key, cl in w.clusters.items()),
                     tuple(sorted(w.active)),tuple(sorted(w.occupied)),tuple(sorted(w.bonds)))
        if signature == self.signature:
            return
        self.inactive = inactive
        self.g = len(inactive)
        self.C = cp.stack([cl.C for cl in inactive])
        self.R = cp.stack([cl.R for cl in inactive])
        self.B = cp.stack([cl.B for cl in inactive])
        groups = np.full(w.n, -1, dtype=np.int32)
        owners = np.empty(w.n, dtype=np.int32)
        for key, cl in w.clusters.items():
            owners[list(cl.members)] = key
        self.offsets = cp.zeros((w.n, 3), dtype=cp.float64)
        self.orientations = cp.zeros((w.n, 3, 3), dtype=cp.float64)
        self.nodes = cp.zeros_like(w.xyz)
        self.trial_xyz = cp.empty_like(w.xyz)
        for g, cl in enumerate(inactive):
            ids = cp.asarray(cl.members)
            groups[list(cl.members)] = g
            self.offsets[ids] = cl.offsets
            self.orientations[ids] = cl.orientations
            self.nodes[ids] = cl.nodes
            # put_cluster and periodic rebasing update these buffers in place.
            cl.C, cl.R = self.C[g], self.R[g]
        self.groups_host = groups
        self.groups, self.owners = cp.asarray(groups), cp.asarray(owners)
        self.pc, self.pr = cp.empty_like(self.C), cp.empty_like(self.R)
        self.trial_c, self.trial_R = cp.empty_like(w.c), cp.empty_like(w.R)
        self.bounds = cp.empty((w.n, 2), dtype=cp.float64)
        self.packet = cp.empty(self.g+w.n*w.n, dtype=cp.int32)
        # A tiny order tail shares the candidate mask's single download.
        self.download = cp.empty(self.packet.size+self.g, dtype=cp.int32)
        self.signature = signature
        self.current_energy.clear()
        self.counters['layout_rebuilds'] += 1

    def advance(self, h_us):
        w = self.w
        inactive = [cl for cl in w.clusters.values()
                    if not any(i in w.active for i in cl.members)]
        if not inactive:
            return
        self.layout(inactive)
        g, n, nn = self.g, w.n, w.model.n_node
        # Retain the original RNG calls, permutation and pose kernel.
        z = w.rng.standard_normal((g, 6), dtype=cp.float64)
        eta = cp.einsum('nij,nj->ni', self.B, z)*math.sqrt(h_us)
        w.propose(((g+31)//32,), (32,),
                  (self.C, self.R, eta, self.pc, self.pr, np.int32(g)))
        order = cp.argsort(w.rng.random_sample((g,), dtype=cp.float64))
        self.trial_geometry(((n+31)//32,), (32,),
            (self.pc, self.pr, self.groups, self.offsets, self.orientations,
             w.c, w.R, w.body_radii, self.trial_c, self.trial_R, self.bounds, np.int32(n)))
        self.packet.fill(0)
        support = max(6., w.energy.cutoff)
        self.candidates(((n*n+127)//128,), (128,),
            (w.c, self.trial_c, self.bounds, self.groups, self.owners,
             self.packet, np.int32(n), np.int32(g), np.float64(w.box), np.float64(support)))
        self.download[:self.packet.size] = self.packet
        self.download[self.packet.size:] = order
        packet = cp.asnumpy(self.download)
        interacting = packet[:g].astype(bool)
        ia, ib = np.nonzero(packet[g:g+n*n].reshape(n, n))
        if len(ia) and hasattr(w.energy, '_fused'):
            self.trial_nodes(((n*nn+127)//128,), (128,),
                (self.pc,self.pr,self.groups,self.nodes,w.xyz,self.trial_xyz,np.int32(n),np.int32(nn)))
            keep = np.array([not w.energy._fused.certify_zero(int(i),int(j),self.trial_c,self.trial_xyz)
                             for i,j in zip(ia,ib)])
            self.counters['node_certified_pairs'] += int(np.count_nonzero(~keep))
            if not np.all(keep):
                packet[:g+n*n] = 0
                ia, ib = ia[keep], ib[keep]
                packet[g+ia*n+ib] = 1
                for pos in self.groups_host[np.concatenate((ia,ib))]:
                    if pos>=0:packet[int(pos)]=1
                self.packet.set(packet[:g+n*n])
                interacting = packet[:g].astype(bool)
        pair_groups_a, pair_groups_b = self.groups_host[ia], self.groups_host[ib]
        self.last_candidate_pairs = list(zip(ia.tolist(), ib.tolist()))
        self.last_free_count = int(g-np.count_nonzero(interacting))
        self.counters['sweeps'] += 1
        self.counters['free_proposals'] += self.last_free_count
        self.counters['narrow_proposals'] += int(np.count_nonzero(interacting))
        self.counters['candidate_pairs'] += len(ia)
        for pos in packet[-g:]:
            pos = int(pos)
            if not interacting[pos]:
                continue
            cl = inactive[pos]
            incident = (pair_groups_a == pos) | (pair_groups_b == pos)
            pairs = [(int(i), int(j)) for i, j in zip(ia[incident], ib[incident])]
            old_values=[]
            for pair in pairs:
                if pair not in self.current_energy:
                    self.current_energy[pair]=w.energy.value(*pair)
                    self.counters['energy_calls']+=1
                old_values.append(self.current_energy[pair])
            old=sum(old_values)
            nc = cl.offsets@self.pr[pos].T+self.pc[pos]
            nx = cp.einsum('ij,nkj->nki', self.pr[pos], cl.nodes)+self.pc[pos]
            override = {i: (nc[k], nx[k]) for k, i in enumerate(cl.members)}
            new_values={pair:w.energy.value(*pair,override) for pair in pairs}
            new=sum(new_values.values())
            self.counters['energy_calls'] += len(pairs)
            du = new-old
            accepted = math.isfinite(du) and (
                du <= 0. or math.log(max(float(w.rng.random_sample((1,), dtype=cp.float64)[0].get()), 1.e-300)) < -du)
            if accepted:
                w.put_cluster(cl,self.pc[pos].copy(),self.pr[pos].copy(),preserve_energy_cache=True)
                self.current_energy.update(new_values)
                w.stats['mc_accepted'] += 1
        # Independent zero-energy proposals commute with every MH decision.
        self.commit_free(((n*nn+127)//128,), (128,),
            (self.pc, self.pr, self.groups, self.packet, self.nodes,
             self.trial_c, self.trial_R, self.C, self.R, w.c, w.R, w.xyz,
             np.int32(n), np.int32(nn), np.int32(g)))
        w.stats['mc_attempts'] += g
        w.stats['mc_accepted'] += self.last_free_count
        w.stats['mc_sweeps'] += 1
        if w.active:
            w.stats['mc_sweeps_while_fmbd'] += 1
