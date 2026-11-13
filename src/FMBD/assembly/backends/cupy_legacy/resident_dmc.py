"""GPU-resident, tape-driven near-field dynamic Metropolis reference.

This experiment-local implementation neither draws random numbers nor chooses
the physical time step.  It advances identical rigid units with the archived
midpoint proposal, sequential single-body Metropolis updates, and the existing
capture/Morse/force-consistent DH energies.  All arithmetic is float64.

One CUDA block owns each independent replica.  Blocks never split an interacting
component: a replica contains *all* bodies, including isolated free bodies.  DH
uses a local-coordinate cell grid and a 2 nm displacement-checked Verlet list;
it does not scan 882**2 node pairs on each proposal.  Explicit capacity errors
roll back the unfinished sweep and return a nonzero status, never omitted pairs.

The supplied dense RNG tapes are indexed by sweep, replica, and body ID.  A
log-uniform is read only for finite positive delta energy.  CPU conditional-draw
tapes may therefore put NaN in unused slots.  A production GPU RNG stream is a
different stream from the archived NumPy PCG64 stream, even with the same seed.

``ResidentDMC(energy).run(c, R, eta, order, log_uniform, phase=None)`` updates
canonical CuPy c[rep,N,3] and R[rep,N,3,3] in place.  Returned metadata remains
on device.  Phase 2 is DMC, phase 3 is first compatible-node contact.  DMC exit
to BUFFER is intentionally left to the driver at the *packet boundary*.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile

import numpy as np


from .runtime import initialize_cuda_runtime as configure_runtime


CUDA = r'''
#define NAN __longlong_as_double(0x7ff8000000000000ULL)
#define INFINITY __longlong_as_double(0x7ff0000000000000ULL)
#define MAXB 64
#define THREADS 256
__device__ double mi(double x, double box) { return x-box*nearbyint(x/box); }
__device__ double wrap(double x, double box) {
    double y=fmod(x,box); return y<0.?y+box:y;
}
__device__ double sw(double r,double a,double b) {
    double z=fmin(1.,fmax(0.,(r-a)/(b-a))),t=1.-z;
    return t*t*t*t*(1.+z*(4.+z*(10.+20.*z)));
}
__device__ __noinline__ double sumblock(double v,double* sh) {
    sh[threadIdx.x]=v; __syncthreads();
    for(int s=128;s;s>>=1) { if(threadIdx.x<s)sh[threadIdx.x]+=sh[threadIdx.x+s]; __syncthreads(); }
    double result=sh[0];__syncthreads();return result;
}
__device__ __noinline__ double maxblock(double v,double* sh) {
    sh[threadIdx.x]=v; __syncthreads();
    for(int s=128;s;s>>=1) { if(threadIdx.x<s)sh[threadIdx.x]=fmax(sh[threadIdx.x],sh[threadIdx.x+s]); __syncthreads(); }
    double result=sh[0];__syncthreads();return result;
}
__device__ __noinline__ void proposal(const double* c,const double* R,const double* e,double box,double* pc,double* pr) {
    double x=e[3],y=e[4],z=e[5],angle=sqrt(x*x+y*y+z*z);
    double h=angle==0.?.25:sin(.25*angle)/angle;
    double qx=h*x,qy=h*y,qz=h*z,qw=cos(.25*angle);
    double tx=qy*e[2]-qz*e[1]+qw*e[0];
    double ty=qz*e[0]-qx*e[2]+qw*e[1];
    double tz=qx*e[1]-qy*e[0]+qw*e[2];
    double u[3]={e[0]+2.*(qy*tz-qz*ty),e[1]+2.*(qz*tx-qx*tz),e[2]+2.*(qx*ty-qy*tx)};
    for(int a=0;a<3;++a)pc[a]=wrap(c[a]+R[3*a]*u[0]+R[3*a+1]*u[1]+R[3*a+2]*u[2],box);
    double f=angle==0.?.5:sin(.5*angle)/angle;
    x*=f;y*=f;z*=f;double w=cos(.5*angle);
    double d[9]={1.-2.*(y*y+z*z),2.*(x*y-z*w),2.*(x*z+y*w),
        2.*(x*y+z*w),1.-2.*(x*x+z*z),2.*(y*z-x*w),
        2.*(x*z-y*w),2.*(y*z+x*w),1.-2.*(x*x+y*y)};
    for(int a=0;a<3;++a)for(int b=0;b<3;++b)
        pr[3*a+b]=R[3*a]*d[b]+R[3*a+1]*d[3+b]+R[3*a+2]*d[6+b];
}
struct Context {
    int N,M,NB,E,L,rep; double* c;double* R;const double* X;const double* p;
    const int* bp;const double* bind;const unsigned char* exclude;
    const int* cell_start;const int* cell_ids;const double* origin;const int* dims;
    int* edge_map;unsigned short* list;int* counts;double* refs;
    double* rel;double* proposed_rel;int* valid;int* propvalid;
    int* edges;int* error;double* scratch;double* pc;double* pr;
    long long* rebuilds;long long* hits;
};
__device__ const double* pose_c(Context& z,int body,int moved) { return body==moved?z.pc:z.c+3*body; }
__device__ const double* pose_R(Context& z,int body,int moved) { return body==moved?z.pr:z.R+9*body; }
__device__ __noinline__ double* ensure_rel(Context& z,int body,int moved) {
    int* valid=body==moved?z.propvalid:z.valid+body;
    double* out=body==moved?z.proposed_rel:z.rel+3*z.M*body;
    if(!*valid) {
        const double* R=pose_R(z,body,moved);
        for(int k=threadIdx.x;k<z.M;k+=THREADS)for(int a=0;a<3;++a)
            out[3*k+a]=R[3*a]*z.X[3*k]+R[3*a+1]*z.X[3*k+1]+R[3*a+2]*z.X[3*k+2];
        __syncthreads(); if(threadIdx.x==0)*valid=1; __syncthreads();
    }
    return out;
}
__device__ __noinline__ double pair_energy(Context& z,int a,int b,int moved) {
    const double* ca=pose_c(z,a,moved);const double* cb=pose_c(z,b,moved);
    double shift[3]={mi(cb[0]-ca[0],z.p[0]),mi(cb[1]-ca[1],z.p[0]),mi(cb[2]-ca[2],z.p[0])};
    double center2=shift[0]*shift[0]+shift[1]*shift[1]+shift[2]*shift[2];
    double threshold=2.*z.p[1]+z.p[2];
    if(center2>threshold*threshold)return 0.;
    double* ra=ensure_rel(z,a,moved);double* rb=ensure_rel(z,b,moved);
    __shared__ int slot,build;
    if(threadIdx.x==0) {
        slot=z.edge_map[a*z.N+b]; build=0;
        if(slot<0) {
            if(*z.edges==z.E) { *z.error=2;slot=-1; }
            else { slot=(*z.edges)++;z.edge_map[a*z.N+b]=slot;build=1; }
        }
    }
    __syncthreads();if(*z.error)return NAN;
    double* ref=z.refs+(long long)slot*(6*z.M+6);
    if(!build) {
        double da[3],db[3];
        for(int q=0;q<3;++q) { da[q]=mi(ca[q]-ref[q],z.p[0]);db[q]=mi(cb[q]-ref[3+q],z.p[0]); }
        double ma=0.,mb=0.;
        for(int k=threadIdx.x;k<z.M;k+=THREADS) {
            double va=0.,vb=0.;
            for(int q=0;q<3;++q) {
                double aa=ra[3*k+q]+da[q]-ref[6+3*k+q];
                double bb=rb[3*k+q]+db[q]-ref[6+3*z.M+3*k+q];
                va+=aa*aa;vb+=bb*bb;
            }
            ma=fmax(ma,va);mb=fmax(mb,vb);
        }
        double am=maxblock(ma,z.scratch),bm=maxblock(mb,z.scratch);
        if(threadIdx.x==0)build=sqrt(am)+sqrt(bm)>z.p[14];
        __syncthreads();
    }
    int* count=z.counts+slot*z.M;
    unsigned short* list=z.list+(long long)slot*z.M*z.L;
    if(build) {
        const double* Rb=pose_R(z,b,moved);double radius=z.p[3]+z.p[14],radius2=radius*radius;
        for(int k=threadIdx.x;k<z.M;k+=THREADS) {
            double dx=ra[3*k]-shift[0],dy=ra[3*k+1]-shift[1],dz=ra[3*k+2]-shift[2];
            double qx=Rb[0]*dx+Rb[3]*dy+Rb[6]*dz;
            double qy=Rb[1]*dx+Rb[4]*dy+Rb[7]*dz;
            double qz=Rb[2]*dx+Rb[5]*dy+Rb[8]*dz;
            int ix=(int)floor((qx-z.origin[0])/radius),iy=(int)floor((qy-z.origin[1])/radius),iz=(int)floor((qz-z.origin[2])/radius);
            int n=0;
            for(int ex=-1;ex<=1;++ex)for(int ey=-1;ey<=1;++ey)for(int ez=-1;ez<=1;++ez) {
                int cx=ix+ex,cy=iy+ey,cz=iz+ez;
                if(cx<0||cy<0||cz<0||cx>=z.dims[0]||cy>=z.dims[1]||cz>=z.dims[2])continue;
                int cell=(cx*z.dims[1]+cy)*z.dims[2]+cz;
                for(int t=z.cell_start[cell];t<z.cell_start[cell+1];++t) {
                    int j=z.cell_ids[t];if(z.exclude[k*z.M+j])continue;
                    double x=qx-z.X[3*j],y=qy-z.X[3*j+1],zz=qz-z.X[3*j+2];
                    if(x*x+y*y+zz*zz<=radius2) {
                        if(n<z.L)list[(long long)k*z.L+n]=(unsigned short)j;
                        ++n;
                    }
                }
            }
            if(n>z.L)atomicMax(z.error,1);count[k]=min(n,z.L);
            for(int q=0;q<3;++q) { ref[6+3*k+q]=ra[3*k+q];ref[6+3*z.M+3*k+q]=rb[3*k+q]; }
        }
        if(threadIdx.x==0) {
            for(int q=0;q<3;++q) { ref[q]=ca[q];ref[3+q]=cb[q]; }
            ++*z.rebuilds;
        }
        __syncthreads();if(*z.error)return NAN;
    } else if(threadIdx.x==0)++*z.hits;
    double value=0.;
    for(int k=threadIdx.x;k<z.M;k+=THREADS)for(int t=0;t<count[k];++t) {
        int j=list[(long long)k*z.L+t];
        double x=rb[3*j]+shift[0]-ra[3*k],y=rb[3*j+1]+shift[1]-ra[3*k+1],zz=rb[3*j+2]+shift[2]-ra[3*k+2];
        double r=sqrt(x*x+y*y+zz*zz);
        if(r<=z.p[3]) { double rc=fmax(r,z.p[4]);value+=(z.p[5]*exp(-z.p[6]*rc)/rc-z.p[7]+z.p[8]*fmax(z.p[4]-r,0.))/z.p[9]; }
    }
    for(int k=threadIdx.x;k<z.NB;k+=THREADS) {
        int i=z.bp[2*k],j=z.bp[2*k+1];
        double x=rb[3*j]+shift[0]-ra[3*i],y=rb[3*j+1]+shift[1]-ra[3*i+1],zz=rb[3*j+2]+shift[2]-ra[3*i+2];
        double r=sqrt(x*x+y*y+zz*zz);const double* b=z.bind+6*k;
        double arg=(r-b[0])/b[1];
        value-=log1p(b[2]*exp(-.5*arg*arg)*sw(r,z.p[10],z.p[11]));
        double e=exp(-b[5]*(r-b[3]));value+=b[4]*(e*e-2.*e)*sw(r,z.p[12],z.p[13]);
    }
    return sumblock(value,z.scratch);
}
extern "C" __global__ void advance(
    double* all_c,double* all_R,const double* eta,const int* order,const double* logu,
    int* phase,int phase_value,int K,int reps,int N,int M,int NB,int E,int L,
    const unsigned char* supplied_graph,int use_supplied_graph,
    const double* X,const double* params,const int* bp,const double* bind,const unsigned char* excluded,
    const int* cell_start,const int* cell_ids,const double* origin,const int* dims,
    int* edge_map,unsigned short* lists,int* counts,double* refs,double* relative,double* prop_rel,
    double* backup,double* energies,int* meta,long long* stats,double* min_distance,
    int trace,double* trace_c,double* trace_R,signed char* accepted,double* delta_energy) {
    int rep=blockIdx.x,tid=threadIdx.x;
    double* c=all_c+rep*N*3;double* R=all_R+rep*N*9;
    int* out=meta+rep*6;long long* st=stats+rep*4;
    if(tid<6)out[tid]=tid==1?-1:0;
    if(tid<4)st[tid]=0;
    if(tid==0)min_distance[rep]=INFINITY;
    __syncthreads();
    if(phase[rep]!=phase_value)return;
    __shared__ int valid[MAXB],seen[MAXB],propvalid,edges,error,accept,move;
    __shared__ unsigned char graph[MAXB*MAXB],active[MAXB];
    __shared__ double reach[MAXB];
    __shared__ double pc[3],pr[9],scratch[THREADS],newrow[MAXB],oldtotal,newtotal;
    __shared__ int indices[THREADS];
    __shared__ long long rebuilds,hits,saved_attempts,saved_accepts;
    if(tid==0) { edges=0;error=0;rebuilds=0;hits=0; }
    if(tid<N)valid[tid]=0;
    int* em=edge_map+(long long)rep*N*N;
    double* en=energies+(long long)rep*N*N;
    for(int k=tid;k<N*N;k+=THREADS) { em[k]=-1;en[k]=NAN; }
    Context z={N,M,NB,E,L,rep,c,R,X,params,bp,bind,excluded,cell_start,cell_ids,origin,dims,em,
        lists+(long long)rep*E*M*L,counts+(long long)rep*E*M,refs+(long long)rep*E*(6*M+6),
        relative+(long long)rep*N*M*3,prop_rel+(long long)rep*M*3,valid,&propvalid,&edges,&error,scratch,pc,pr,&rebuilds,&hits};
    // Conservative packet-wide interaction graph, valid under any MH history.
    // Midpoint rotations preserve each supplied translational increment length.
    if(tid<N) {
        double distance=0.;
        for(int k=0;k<K;++k) {
            const double* e=eta+(((long long)k*reps+rep)*N+tid)*6;
            distance+=sqrt(e[0]*e[0]+e[1]*e[1]+e[2]*e[2]);
        }
        reach[tid]=distance;active[tid]=0;
    }
    __syncthreads();
    for(int k=tid;k<N*N;k+=THREADS) {
        int a=k/N,b=k%N;double x=mi(c[3*b]-c[3*a],params[0]),y=mi(c[3*b+1]-c[3*a+1],params[0]),zz=mi(c[3*b+2]-c[3*a+2],params[0]);
        double threshold=2.*params[1]+fmax(params[2],params[15])+reach[a]+reach[b];
        graph[k]=(a!=b&&(sqrt(x*x+y*y+zz*zz)<=threshold||
            (use_supplied_graph&&supplied_graph[rep*N*N+k])));
    }
    __syncthreads();
    if(tid<N)for(int j=0;j<N;++j)active[tid]|=graph[tid*N+j];
    if(trace) {
        for(int k=tid;k<3*N;k+=THREADS)trace_c[rep*3*N+k]=c[k];
        for(int k=tid;k<9*N;k+=THREADS)trace_R[rep*9*N+k]=R[k];
    }
    __syncthreads();
    for(int sweep=0;sweep<K;++sweep) {
        double* bak=backup+rep*N*12;
        for(int k=tid;k<3*N;k+=THREADS)bak[k]=c[k];
        for(int k=tid;k<9*N;k+=THREADS)bak[3*N+k]=R[k];
        if(tid<N)seen[tid]=0;
        if(tid==0) { saved_attempts=st[0];saved_accepts=st[1]; }
        __syncthreads();
        for(int position=0;position<N;++position) {
            if(tid==0) {
                move=order[((long long)sweep*reps+rep)*N+position];
                if(move>=N||move< -1||(move>=0&&seen[move]))error=4;
                if(move>=0&&move<N)seen[move]=1;
            }
            __syncthreads();if(error)break;if(move<0)continue;
            if(!active[move]) {
                if(tid==0) {
                    proposal(c+3*move,R+9*move,eta+(((long long)sweep*reps+rep)*N+move)*6,params[0],pc,pr);
                    for(int q=0;q<3;++q)c[3*move+q]=pc[q];
                    for(int q=0;q<9;++q)R[9*move+q]=pr[q];valid[move]=0;
                }
                __syncthreads();continue;
            }
            if(tid==0) {
                propvalid=0;oldtotal=0.;newtotal=0.;
                proposal(c+3*move,R+9*move,eta+(((long long)sweep*reps+rep)*N+move)*6,params[0],pc,pr);
            }
            __syncthreads();
            for(int other=0;other<N;++other) {
                if(!graph[move*N+other])continue;int a=min(other,move),b=max(other,move);
                if(isnan(en[a*N+b])) {
                    double old=pair_energy(z,a,b,-1);
                    if(tid==0)en[a*N+b]=old;
                }
                __syncthreads();if(error)break;
                double next=pair_energy(z,a,b,move);
                if(tid==0) { oldtotal+=en[a*N+b];newtotal+=next;newrow[other]=next; }
                __syncthreads();if(error)break;
            }
            if(error)break;
            if(tid==0) {
                double du=newtotal-oldtotal;accept=0;
                if(isfinite(du)) {
                    if(du<=0.)accept=1;
                    else {
                        double lu=logu[((long long)sweep*reps+rep)*N+move];
                        if(!isfinite(lu)||lu>0.)error=3;else accept=lu< -du;
                    }
                }
                ++st[0];st[1]+=accept;
                if(trace) { accepted[((long long)sweep*reps+rep)*N+move]=(signed char)accept;
                    delta_energy[((long long)sweep*reps+rep)*N+move]=du; }
                if(accept&&!error) {
                    for(int q=0;q<3;++q)c[3*move+q]=pc[q];
                    for(int q=0;q<9;++q)R[9*move+q]=pr[q];
                    for(int j=0;j<N;++j)if(graph[move*N+j])en[min(j,move)*N+max(j,move)]=newrow[j];
                }
            }
            __syncthreads();if(error)break;
            if(accept) {
                if(propvalid)for(int k=tid;k<3*M;k+=THREADS)z.rel[3*M*move+k]=z.proposed_rel[k];
                __syncthreads();if(tid==0)valid[move]=propvalid;__syncthreads();
            }
        }
        if(error) {
            for(int k=tid;k<3*N;k+=THREADS)c[k]=bak[k];
            for(int k=tid;k<9*N;k+=THREADS)R[k]=bak[3*N+k];
            if(tid==0) { st[0]=saved_attempts;st[1]=saved_accepts;out[2]=error; }
            __syncthreads();break;
        }
        // A padded validation tape omits only caller-proven isolated bodies.
        // Production tapes contain every body in their sequential permutation.
        for(int body=tid;body<N;body+=THREADS)if(!seen[body]) {
            double cc[3],rr[9];proposal(c+3*body,R+9*body,
                eta+(((long long)sweep*reps+rep)*N+body)*6,params[0],cc,rr);
            for(int q=0;q<3;++q)c[3*body+q]=cc[q];
            for(int q=0;q<9;++q)R[9*body+q]=rr[q];valid[body]=0;
        }
        __syncthreads();
        double best=INFINITY;int bestindex=2147483647;
        for(int k=tid;k<N*(N-1)/2*NB;k+=THREADS) {
            int p=k%NB,pair=k/NB,a=0,remain=pair;
            while(remain>=N-a-1) { remain-=N-a-1;++a; }
            int b=a+1+remain;
            double shift[3]={mi(c[3*b]-c[3*a],params[0]),mi(c[3*b+1]-c[3*a+1],params[0]),mi(c[3*b+2]-c[3*a+2],params[0])};
            double cut=2.*params[1]+params[15];
            if(shift[0]*shift[0]+shift[1]*shift[1]+shift[2]*shift[2]>cut*cut)continue;
            int na=bp[2*p],nb=bp[2*p+1];double d2=0.;
            for(int q=0;q<3;++q) {
                double d=shift[q];for(int t=0;t<3;++t)d+=R[9*b+3*q+t]*X[3*nb+t]-R[9*a+3*q+t]*X[3*na+t];
                d2+=d*d;
            }
            int index=(a*N+b)*NB+p;
            if(d2<best||(d2==best&&index<bestindex)) { best=d2;bestindex=index; }
        }
        scratch[tid]=best;indices[tid]=bestindex;__syncthreads();
        for(int s=128;s;s>>=1) {
            if(tid<s&&(scratch[tid+s]<scratch[tid]||(scratch[tid+s]==scratch[tid]&&indices[tid+s]<indices[tid]))) {
                scratch[tid]=scratch[tid+s];indices[tid]=indices[tid+s];
            }
            __syncthreads();
        }
        if(tid==0) { out[0]=sweep+1;min_distance[rep]=sqrt(scratch[0]); }
        if(trace) {
            for(int k=tid;k<3*N;k+=THREADS)trace_c[((long long)(sweep+1)*reps+rep)*3*N+k]=c[k];
            for(int k=tid;k<9*N;k+=THREADS)trace_R[((long long)(sweep+1)*reps+rep)*9*N+k]=R[k];
        }
        __syncthreads();
        if(scratch[0]<=params[15]*params[15]) {
            if(tid==0) {
                int idx=indices[0];out[1]=sweep+1;out[3]=idx/NB/N;out[4]=(idx/NB)%N;out[5]=idx%NB;
                phase[rep]=3;
            }
            __syncthreads();break;
        }
    }
    if(tid==0) { st[2]=rebuilds;st[3]=hits; }
}
'''


class ResidentDMC:
    """Reusable GPU workspace, one independent full-system block per replica.

    ``energy`` is the immutable archived EnergyKernel configuration.  Capacity
    limits affect memory only; status 1/2 requires explicit caller retry/abort.
    No overflowing proposal or partial sweep is committed.  For 882 nodes and
    the default capacities the Verlet storage is about 15 MB per replica.
    """

    status_codes = {0: "ok", 1: "node_neighbor_capacity", 2: "body_edge_capacity",
                    3: "missing_log_uniform", 4: "invalid_body_order"}

    def __init__(self, energy, *, bodies=38, max_edges=16, node_neighbors=512,
                 device=0):
        configure_runtime()
        import cupy as cp
        self.cp = cp
        self.device = cp.cuda.Device(device)
        self.device.use()
        self.energy = energy
        self.N, self.M = int(bodies), int(energy.n_node)
        self.E, self.L = int(max_edges), int(node_neighbors)
        if not 1 < self.N <= 64 or not 0 < self.M < 65536:
            raise ValueError("Requires 2..64 bodies and 1..65535 local nodes")
        if self.E < 1 or self.L < 1:
            raise ValueError("Verlet capacities must be positive")
        self.box = float(energy.box_nm)
        self.NB = len(energy.binding_pairs)
        # No alternate model or default physical constants are introduced here.
        self.params = cp.asarray(np.array([
            self.box, energy.radius_nm, energy.cutoff_nm, energy.dh_cutoff_nm,
            energy.dh_minimum_distance_nm, energy.dh_prefactor_pN_nm2,
            energy.kappa_per_nm, energy._dh_cutoff_energy_pN_nm,
            energy.dh_force_cap_pN, energy.kbt_pN_nm,
            energy.capture_switch_on_nm, energy.capture_cutoff_nm,
            getattr(energy, "docking_switch_on_nm", 1.),
            getattr(energy, "docking_cutoff_nm", 2.), energy.cache_skin_nm,
            energy.binding_threshold_nm], dtype=np.float64))
        zeros = np.zeros(self.NB)
        bind = np.column_stack((energy._capture_rest, energy._capture_width,
            energy._capture_amplitude, getattr(energy, "_dock_rest", zeros),
            getattr(energy, "_dock_depth", zeros), getattr(energy, "_dock_alpha", zeros)))
        self.bind = cp.asarray(bind)
        self.bp = cp.asarray(energy.binding_pairs, dtype=cp.int32)
        X = np.asarray(energy.local_nodes_nm)
        self.X = cp.asarray(X)
        excluded = np.zeros((self.M, self.M), dtype=np.uint8)
        excluded[tuple(np.asarray(energy.dh_excluded_pairs).T)] = 1
        self.exclude = cp.asarray(excluded)
        cellsize = energy.dh_cutoff_nm + energy.cache_skin_nm
        origin = X.min(axis=0)-1.e-9
        ijk = np.floor((X-origin)/cellsize).astype(np.int32)
        dims = ijk.max(axis=0)+1
        keys = (ijk[:, 0]*dims[1]+ijk[:, 1])*dims[2]+ijk[:, 2]
        ids = np.argsort(keys, kind="stable").astype(np.int32)
        counts = np.bincount(keys, minlength=int(np.prod(dims)))
        starts = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
        self.cell_start, self.cell_ids = cp.asarray(starts), cp.asarray(ids)
        self.origin, self.dims = cp.asarray(origin), cp.asarray(dims)
        self.module = cp.RawModule(code=CUDA, options=("--std=c++11", "--fmad=false"))
        self.kernel = self.module.get_function("advance")
        self._workspace = {}

    def _arrays(self, reps, K, trace):
        cp, N, M, E, L = self.cp, self.N, self.M, self.E, self.L
        key = (reps, K if trace else 0)
        if key not in self._workspace:
            self._workspace[key] = dict(
                edge_map=cp.empty((reps, N, N), cp.int32),
                lists=cp.empty((reps, E, M, L), cp.uint16),
                counts=cp.empty((reps, E, M), cp.int32),
                refs=cp.empty((reps, E, 6*M+6), cp.float64),
                relative=cp.empty((reps, N, M, 3), cp.float64),
                prop_rel=cp.empty((reps, M, 3), cp.float64),
                backup=cp.empty((reps, N, 12), cp.float64),
                energies=cp.empty((reps, N, N), cp.float64),
                meta=cp.empty((reps, 6), cp.int32),
                stats=cp.empty((reps, 4), cp.int64),
                minimum_binding_nm=cp.empty(reps, cp.float64),
                centers_path=cp.empty((K+1, reps, N, 3) if trace else (1,), cp.float64),
                rotations_path=cp.empty((K+1, reps, N, 3, 3) if trace else (1,), cp.float64),
                accepted=cp.empty((K, reps, N) if trace else (1,), cp.int8),
                delta_energy=cp.empty((K, reps, N) if trace else (1,), cp.float64),
                default_phase=cp.full(reps, 2, cp.int32))
        return self._workspace[key]

    def run(self, c, R, eta, order, log_uniform, *, phase=None, phase_value=2,
            trace=False, allow_isolated_omissions=False, interaction_graph=None):
        """Launch a whole packet without host pose copies or MH synchronizations.

        Inputs must be contiguous CuPy arrays, c/R/eta/log_uniform float64 and
        order/phase int32.  Shapes are [rep,N,...], [K,rep,N,...].  A full order
        permutation is required by default; the validation wrapper alone permits
        -1 padded omissions after checking conservative isolation on the CPU.
        Device tape validation is performed by the kernel.  Each returned array
        is a borrowed workspace view, valid until the next same-shape run.

        meta columns: completed_sweeps, hit_sweep (1-based/-1), status,
        contact_body_a, contact_body_b, contact_candidate.  stats columns:
        attempted active moves, accepted active moves, rebuilds, cache hits.
        """
        cp = self.cp
        for name, arr, dtype in (("c", c, cp.float64), ("R", R, cp.float64),
                                  ("eta", eta, cp.float64), ("order", order, cp.int32),
                                  ("log_uniform", log_uniform, cp.float64)):
            if not isinstance(arr, cp.ndarray) or arr.dtype != dtype or not arr.flags.c_contiguous:
                raise TypeError(f"{name} must be a contiguous device {dtype} array")
            if arr.device.id != self.device.id:
                raise ValueError(f"{name} is on a different GPU")
        reps, N = c.shape[:2]
        K = eta.shape[0]
        if (c.shape != (reps, self.N, 3) or R.shape != (reps, self.N, 3, 3)
            or eta.shape != (K, reps, self.N, 6)
            or order.shape != (K, reps, self.N) or log_uniform.shape != order.shape):
            raise ValueError("Inconsistent replica/body/tape shapes")
        if not K:
            raise ValueError("A packet must contain at least one sweep")
        if allow_isolated_omissions is not True:
            # Enforce missing IDs on device rather than synchronizing a host check.
            # Replacing -1 by an invalid ID triggers rollback/status4 in the kernel.
            order = cp.where(order < 0, np.int32(self.N), order)
        w = self._arrays(reps, K, bool(trace))
        if phase is None:
            phase = w["default_phase"]
            phase.fill(phase_value)
        if not isinstance(phase, cp.ndarray) or phase.dtype != cp.int32 or phase.shape != (reps,):
            raise TypeError("phase must be contiguous int32[replicas] on the same device")
        if phase.device.id != self.device.id or not phase.flags.c_contiguous:
            raise ValueError("phase must share the canonical state device")
        if trace:
            w["accepted"].fill(-1)
            w["delta_energy"].fill(cp.nan)
            w["centers_path"].fill(cp.nan)
            w["rotations_path"].fill(cp.nan)
        if interaction_graph is None:
            graph = self.exclude  # unused non-null device pointer
        else:
            graph = interaction_graph
            if (not isinstance(graph, cp.ndarray) or graph.dtype != cp.uint8 or
                graph.shape != (reps, N, N) or not graph.flags.c_contiguous or
                graph.device.id != self.device.id):
                raise ValueError("interaction_graph requires device uint8[rep,N,N]")
        self.kernel((reps,), (256,), (c, R, eta, order, log_uniform, phase,
            np.int32(phase_value), np.int32(K), np.int32(reps), np.int32(N),
            np.int32(self.M), np.int32(self.NB), np.int32(self.E), np.int32(self.L),
            graph, np.int32(interaction_graph is not None),
            self.X, self.params, self.bp, self.bind, self.exclude,
            self.cell_start, self.cell_ids, self.origin, self.dims,
            w["edge_map"], w["lists"], w["counts"], w["refs"], w["relative"],
            w["prop_rel"], w["backup"], w["energies"], w["meta"], w["stats"],
            w["minimum_binding_nm"], np.int32(trace), w["centers_path"],
            w["rotations_path"], w["accepted"], w["delta_energy"]))
        return dict(c=c, R=R, phase=phase, meta=w["meta"], stats=w["stats"],
            completed_sweeps=w["meta"][:, 0], hit_sweep=w["meta"][:, 1],
            status=w["meta"][:, 2], minimum_binding_nm=w["minimum_binding_nm"],
            centers_path=w["centers_path"] if trace else None,
            rotations_path=w["rotations_path"] if trace else None,
            accepted=w["accepted"] if trace else None,
            delta_energy=w["delta_energy"] if trace else None)


def validation_replay(c, R, eta, order, log_uniform, energy, dt_us, box,
                      active=None, neighbors=None):
    """Host-only test adapter for original conditional-RNG tapes.

    This adapter intentionally copies traces to the host for comparison; the
    production ``run`` path does not.  Omitted bodies must be conservatively
    isolated for the supplied packet, independently rechecked here.  The
    archived full-500-sweep neighbor list may be a strict superset of this
    shorter tape's list, which is valid.  No force/threshold/model is changed.
    """
    import cupy as cp
    c, R, eta = (np.asarray(x, dtype=np.float64) for x in (c, R, eta))
    order = np.asarray(order, dtype=np.int32)
    log_uniform = np.asarray(log_uniform, dtype=np.float64)
    K, N = eta.shape[:2]
    if c.shape != (N, 3) or R.shape != (N, 3, 3) or order.shape != (K, N):
        raise ValueError("Expected unbatched [K,N] validation tapes")
    if float(box) != float(energy.box_nm) or not math.isfinite(dt_us) or dt_us <= 0:
        raise ValueError("Invalid validation box/time step")
    used = set(np.asarray(order[order >= 0], dtype=int).tolist())
    expected = set(range(N)) if active is None else set(np.asarray(active, dtype=int).tolist())
    if used != expected:
        raise ValueError("Order tape body IDs disagree with active set")
    for row in order:
        if set(row[row >= 0].tolist()) != expected or len(row[row >= 0]) != len(expected):
            raise ValueError("Each validation sweep must permute exactly the active IDs")
    omitted = sorted(set(range(N))-expected)
    if omitted:
        if neighbors is None or any(len(neighbors[i]) for i in omitted):
            raise ValueError("Omitted bodies require a conservative isolated-neighbor proof")
        reach = np.linalg.norm(eta[..., :3], axis=-1).sum(axis=0)
        delta = c[:, None]-c[None]
        delta -= box*np.rint(delta/box)
        near = np.linalg.norm(delta, axis=-1) <= (2*energy.radius_nm +
            max(energy.cutoff_nm, energy.binding_threshold_nm)+reach[:, None]+reach[None])
        np.fill_diagonal(near, False)
        if near[omitted].any():
            raise ValueError("An omitted body could interact during this tape")
    engine = ResidentDMC(energy, bodies=N)
    graph = None
    if neighbors is not None:
        graph = np.zeros((1, N, N), dtype=np.uint8)
        for i, ids in enumerate(neighbors):
            graph[0, i, np.asarray(ids, dtype=int)] = 1
    output = engine.run(cp.asarray(c[None]), cp.asarray(R[None]),
        cp.asarray(eta[:, None]), cp.asarray(order[:, None]),
        cp.asarray(log_uniform[:, None]), trace=True, allow_isolated_omissions=True,
        interaction_graph=None if graph is None else cp.asarray(graph))
    out = {key: cp.asnumpy(value) if isinstance(value, cp.ndarray) else value
           for key, value in output.items()}
    count = int(out["completed_sweeps"][0])
    out["centers_path"] = out["centers_path"][:count+1, 0]
    out["rotations_path"] = out["rotations_path"][:count+1, 0]
    # Raw -1 denotes a skipped isolated move; CPU trace uses False in that slot.
    out["accepted"] = out["accepted"][:count, 0] == 1
    out["delta_energy"] = out["delta_energy"][:count, 0]
    out["completed_sweeps"] = count
    out["hit_sweep"] = int(out["hit_sweep"][0])
    out["time_path_us"] = np.arange(count+1)*float(dt_us)
    out["provenance"] = dict(
        randomness="supplied original conditional-draw tape; no RNG in GPU kernel",
        isolated_roundoff="stepwise matrix midpoint instead of CPU normalized quaternion prefix",
        energies="same parameters; parallel float64 reduction changes summation roundoff",
        phase_exit="driver packet boundary only; endpoint contact checked after complete sweeps")
    return out
