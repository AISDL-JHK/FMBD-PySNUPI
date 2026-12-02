"""GPU-resident heterogeneous rigid-cluster MC packets for this campaign.

The dense noise tape uses the existing CuPy RNG but changes draw grouping.
Per-step covariance, midpoint poses, sequential MH and endpoint gates remain.
"""
import math
import numpy as np
import cupy as cp
from .batched_mc import BatchedRigidMC
from .gpu_neighbor_list import PreallocatedNeighborBuilder


CUDA = r'''
#define RINF __longlong_as_double(0x7ff0000000000000ULL)
#define RNAN __longlong_as_double(0x7ff8000000000000ULL)
#define RG 64
#define RT 256
__device__ double rsum(double v,double* s){
 s[threadIdx.x]=v;__syncthreads();for(int d=128;d;d>>=1){if(threadIdx.x<d)s[threadIdx.x]+=s[threadIdx.x+d];__syncthreads();}
 double r=s[0];__syncthreads();return r;
}
__device__ double rmin(double v,double* s){
 s[threadIdx.x]=v;__syncthreads();for(int d=128;d;d>>=1){if(threadIdx.x<d)s[threadIdx.x]=fmin(s[threadIdx.x],s[threadIdx.x+d]);__syncthreads();}
 double r=s[0];__syncthreads();return r;
}
__device__ double rmax(double v,double* s){return -rmin(-v,s);}
__device__ double rswitch(double r,double a,double b){
 double z=fmin(1.,fmax(0.,(r-a)/(b-a))),t=1.-z;return t*t*t*t*(1.+z*(4.+z*(10.+20.*z)));
}
__device__ double rmargin(double reach,double box,const double* a,const double* b){
 return 1.e-10+128.*2.2204460492503131e-16*(reach+box+fabs(a[0])+fabs(a[1])+fabs(a[2])+fabs(b[0])+fabs(b[1])+fabs(b[2]));
}
// Stable compaction: contiguous chunks preserve ascending body-pair order.
__device__ int rcompact(const int* flags,int* output,int size,const int* mapping=nullptr){
 __shared__ int offsets[RT/32],count;int tid=threadIdx.x,chunk=(size+RT-1)/RT,begin=tid*chunk,end=min(size,begin+chunk),num=0;
 for(int k=begin;k<end;++k)num+=flags[k]!=0;
 if(!__syncthreads_or(num!=0))return 0;
 // An ordered warp scan replaces the serial 256-element shared scan.
 int inclusive=num,lane=tid%32,warp=tid/32;
 for(int delta=1;delta<32;delta*=2){int value=__shfl_up_sync(0xffffffff,inclusive,delta);if(lane>=delta)inclusive+=value;}
 if(lane==31)offsets[warp]=inclusive;__syncthreads();
 if(tid==0){int sum=0;for(int k=0;k<RT/32;++k){int v=offsets[k];offsets[k]=sum;sum+=v;}count=sum;}__syncthreads();
 int at=offsets[warp]+inclusive-num;for(int k=begin;k<end;++k)if(flags[k])output[at++]=mapping?mapping[k]:k;__syncthreads();return count;
}
// A packet domain is only a broad-phase certificate, NEVER a physical wall.
// Actual current AND trial body spheres must fit before any pair is omitted.
// An escaped sphere falls back to the original dense screen on the same tape.
__device__ bool rdomain_inside(const double* center,double radius,const double* anchor,
                              double envelope,double box){
 double square=0.;for(int q=0;q<3;++q){double d=center[q]-anchor[q];d-=box*nearbyint(d/box);square+=d*d;}
 double pad=rmargin(envelope,box,center,anchor)*4.;
 return isfinite(radius)&&isfinite(square)&&sqrt(square)+radius+pad<envelope;
}
extern "C" __global__ void prepare_packet_domains(
 const double* c,const double* br,const double* radius,int N,double box,double support,double padding,
 double* anchors,double* envelopes,int* mask,int* pairs,int* count){
 int tid=threadIdx.x;
 for(int i=tid;i<N;i+=RT){for(int q=0;q<3;++q)anchors[3*i+q]=c[3*i+q];
  envelopes[i]=radius_bound(br+9*i,radius[i])+padding;}
 __syncthreads();
 for(int k=tid;k<N*N;k+=RT){int i=k/N,j=k%N;bool keep=i<j;
  if(keep){double square=0.;for(int q=0;q<3;++q){double d=anchors[3*j+q]-anchors[3*i+q];d-=box*nearbyint(d/box);square+=d*d;}
   double reach=envelopes[i]+envelopes[j]+support;
   reach+=4.*rmargin(reach,box,anchors+3*i,anchors+3*j);
   // Nonfinite/borderline geometry cannot certify separation.
   keep=!(isfinite(square)&&isfinite(reach)&&square>reach*reach);}
  mask[k]=keep;}
 __syncthreads();int size=rcompact(mask,pairs,N*N);if(tid==0)count[0]=size;
}
extern "C" __global__ void packet_has_cached_energy(
 const int* pairs,const int* count,const double* energies,int* result){
 bool hit=false;for(int v=threadIdx.x;v<count[0];v+=RT){double e=energies[pairs[v]];hit|=isfinite(e)&&e!=0.;}
 int any=__syncthreads_or(hit);if(threadIdx.x==0)result[0]=any;
}
struct RC {
 int n,m,g,E,L;double box;double* C;double* R;const double* B;const int* group;
 const double* nodes;const double* offsets;const double* orient;const int* starts;const int* members;
 double* c;double* br;double* x;double* tc;double* tr;double* tx;double* bounds;double* tb;
 const int* bp;const unsigned char* allowed;const unsigned char* freeports;const double* bind;const double* p;
 int* slots;int* counts;int* lists;double* refs;int* used;int* error;int* request;double* scratch;int* current_valid;int* trial_valid;
 const double* local_boxes;double* boxes;double* trial_boxes;const int* port_index;
 int hash_size,bitmap_words;int* hash_heads;int* hash_ends;int* hash_next;int* hash_cells;
 unsigned int* trial_bitmap;int* trial_stats;
 const double* nextC;const double* nextR;double* guard_meta;int* guard_valid;int* guard_stats;
};
// Bounds are in the cluster's frozen reference frame, not an approximate
// fitted rod/capsule. abs(R)*extent encloses every node even after roundoff
// has made the accumulated rotation slightly nonorthogonal.
__device__ void rbox(RC& z,int body,const double* cc,const double* rr,bool trial){
 double* out=(trial?z.trial_boxes:z.boxes)+6*body;
 if(z.group[body]<0){for(int q=0;q<3;++q){out[q]=z.c[3*body+q];out[3+q]=(trial?z.tb:z.bounds)[body];}return;}
 const double* local=z.local_boxes+6*body;
 for(int q=0;q<3;++q){
  out[q]=rr[3*q]*local[0]+rr[3*q+1]*local[1]+rr[3*q+2]*local[2]+cc[q];
  out[3+q]=fabs(rr[3*q])*local[3]+fabs(rr[3*q+1])*local[4]+fabs(rr[3*q+2])*local[5];
 }
}
__device__ bool rbox_far(RC& z,int i,int j,bool aa,bool bb,double cutoff){
 const double* a=(aa?z.trial_boxes:z.boxes)+6*i;const double* b=(bb?z.trial_boxes:z.boxes)+6*j;
 const double* ca=(aa?z.tc:z.c)+3*i;const double* cb=(bb?z.tc:z.c)+3*j;
 double margin=rmargin(cutoff,z.box,ca,cb),square=0.;
 for(int q=0;q<3;++q){
  double shift=-z.box*nearbyint((cb[q]-ca[q])/z.box);
  double pad=margin+128.*2.2204460492503131e-16*(fabs(a[q])+fabs(b[q])+a[3+q]+b[3+q]);
  double d=fmax(0.,fabs((b[q]+shift)-a[q])-a[3+q]-b[3+q]-pad);square+=d*d;
 }
 return square>(cutoff+margin)*(cutoff+margin);
}
// Only needed for an empty/far event candidate: materialize its port nodes,
// not all M nodes. The arithmetic order matches rpair_nodes exactly.
__device__ double rport_distance(RC& z,int i,int j,int u,int v){
 double square=0.;
 for(int q=0;q<3;++q){double point[2];int ids[2]={i,j},nodes[2]={u,v};
  for(int k=0;k<2;++k){int body=ids[k],g=z.group[body];
   if(g<0)point[k]=z.x[3*(body*z.m+nodes[k])+q];
   else{const double* y=z.nodes+3*(body*z.m+nodes[k]);const double* r=z.R+9*g;
    point[k]=r[3*q]*y[0]+r[3*q+1]*y[1]+r[3*q+2]*y[2]+z.C[3*g+q];}}
  double d=point[1]-z.box*nearbyint((z.c[3*j+q]-z.c[3*i+q])/z.box)-point[0];square+=d*d;
 }return square;
}
// Conservative displacement envelope of frozen cluster-frame nodes. The
// center/extent are exact enclosing bounds, not a fitted molecular shape.
// Include transform and subtraction roundoff explicitly; a loose envelope
// only falls back to the original all-node certificate below.
__device__ double rmove_bound(RC& z,int body,bool trial,const double* nextC,const double* nextR,
                             const double* image,const double* oldimage){
 int g=z.group[body];double square=0.;const double* local=z.local_boxes+6*body;
 for(int q=0;q<3;++q){double center=0.,extent=0.,scale=fabs(image[q])+fabs(oldimage[q]);
  if(g>=0){scale+=fabs(z.C[3*g+q]);
   for(int a=0;a<3;++a)scale+=fabs(z.R[9*g+3*q+a])*(fabs(local[a])+local[3+a]);
  }else scale+=fabs(z.c[3*body+q])+z.bounds[body];
  if(trial&&g>=0){center=nextC[3*g+q]-z.C[3*g+q];scale+=fabs(nextC[3*g+q]);
   for(int a=0;a<3;++a){double delta=nextR[9*g+3*q+a]-z.R[9*g+3*q+a];
    center+=delta*local[a];extent+=fabs(delta)*local[3+a];
    scale+=fabs(nextR[9*g+3*q+a])*(fabs(local[a])+local[3+a]);}}
  center+=image[q]-oldimage[q];
  double component=fabs(center)+extent+1.e-10+512.*2.2204460492503131e-16*scale;
  square+=component*component;
 }return sqrt(square)*(1.+32.*2.2204460492503131e-16)+1.e-10;
}
// A verified node-displacement maximum remains an upper bound after adding
// a conservative rigid-motion envelope. The frozen local AABB encloses all
// nodes; abs(deltaR)*extent does not assume perfectly orthogonal rotations.
// This only avoids checks CERTAIN to pass the original 2 nm skin criterion.
// Failure/borderline/unsupported geometry runs the original node reduction.
__device__ double rguard_motion(RC& z,int body,bool trial,const double* saved,
                               const double* shift,const double* oldshift){
 int g=z.group[body];const double* c=(trial?z.nextC:z.C)+3*g;
 const double* r=(trial?z.nextR:z.R)+9*g;const double* local=z.local_boxes+6*body;
 double square=0.;
 for(int q=0;q<3;++q){
  double center=c[q]-saved[q],extent=0.;
  double scale=4.+fabs(c[q])+fabs(saved[q])+fabs(shift[q])+fabs(oldshift[q]);
  for(int a=0;a<3;++a){double delta=r[3*q+a]-saved[3+3*q+a];
   center+=delta*local[a];extent+=fabs(delta)*local[3+a];
   scale+=(fabs(r[3*q+a])+fabs(saved[3+3*q+a]))*(fabs(local[a])+local[3+a]);}
  center+=shift[q]-oldshift[q];
  double component=fabs(center)+extent+1.e-10+512.*2.2204460492503131e-16*scale;
  square+=component*component;
 }
 return sqrt(square)*(1.+32.*2.2204460492503131e-16)+1.e-10;
}
__device__ void rguard_save(RC& z,int slot,int i,int j,bool aa,bool bb,
                           const double* shift,double am,double bm){
 if(!USE_VERLET_GUARD)return;
 if(z.group[i]<0||z.group[j]<0||!isfinite(am)||!isfinite(bm)){z.guard_valid[slot]=0;return;}
 double* meta=z.guard_meta+(long long)slot*32;meta[0]=am;meta[1]=bm;
 int ids[2]={i,j};bool trials[2]={aa,bb};
 for(int k=0;k<2;++k){int g=z.group[ids[k]];double* out=meta+2+12*k;
  const double* c=(trials[k]?z.nextC:z.C)+3*g;const double* r=(trials[k]?z.nextR:z.R)+9*g;
  for(int q=0;q<3;++q)out[q]=c[q];for(int q=0;q<9;++q)out[3+q]=r[q];}
 for(int q=0;q<3;++q)meta[26+q]=shift[q];z.guard_valid[slot]=1;
}
__device__ bool rguard_safe(RC& z,int slot,int i,int j,bool aa,bool bb,const double* shift){
 if(!USE_VERLET_GUARD||!z.guard_valid[slot]||z.group[i]<0||z.group[j]<0)return false;
 const double* meta=z.guard_meta+(long long)slot*32;double zero[3]={0.,0.,0.};
 double a=meta[0]*(1.+32.*2.2204460492503131e-16)+rguard_motion(z,i,aa,meta+2,zero,zero);
 double b=meta[1]*(1.+32.*2.2204460492503131e-16)+rguard_motion(z,j,bb,meta+14,shift,meta+26);
 return isfinite(a)&&isfinite(b)&&a+b<2.-1.e-10;
}
__device__ double rport_choice(RC& z,int i,int j,int u,int v,bool aa,bool bb,
                              const double* nextC,const double* nextR,const double* image){
 double square=0.;
 for(int q=0;q<3;++q){double point[2];int ids[2]={i,j},nodes[2]={u,v};bool trials[2]={aa,bb};
  for(int k=0;k<2;++k){int body=ids[k],g=z.group[body];
   if(g<0)point[k]=z.x[3*(body*z.m+nodes[k])+q];
   else{const double* y=z.nodes+3*(body*z.m+nodes[k]);
    const double* r=(trials[k]?nextR:z.R)+9*g;const double* c=(trials[k]?nextC:z.C)+3*g;
    point[k]=r[3*q]*y[0]+r[3*q+1]*y[1]+r[3*q+2]*y[2]+c[q];}}
  double d=point[1]+image[q]-point[0];square+=d*d;
 }return square;
}
__device__ void rbody(RC& z,int body,const double* cc,const double* rr,bool trial){
 double* c=(trial?z.tc:z.c)+3*body;double* r=(trial?z.tr:z.br)+9*body;
 const double* o=z.offsets+3*body;const double* t=z.orient+9*body;
 for(int a=0;a<3;++a){
  c[a]=cc[a]+rr[3*a]*o[0]+rr[3*a+1]*o[1]+rr[3*a+2]*o[2];
  for(int b=0;b<3;++b)r[3*a+b]=rr[3*a]*t[b]+rr[3*a+1]*t[3+b]+rr[3*a+2]*t[6+b];
 }
 if(USE_GEOMETRY_BOUNDS)rbox(z,body,cc,rr,trial);
}
__device__ void rnodes(RC& z,int moved,const double* cc,const double* rr,bool trial){
 int begin=z.starts[moved],num=z.starts[moved+1]-begin;
 for(int k=threadIdx.x;k<num*z.m;k+=RT){
  int i=z.members[begin+k/z.m],node=k%z.m;const double* y=z.nodes+3*(i*z.m+node);
  double* out=(trial?z.tx:z.x)+3*(i*z.m+node);
  for(int a=0;a<3;++a)out[a]=rr[3*a]*y[0]+rr[3*a+1]*y[1]+rr[3*a+2]*y[2]+cc[a];
 }
 for(int k=threadIdx.x;k<num;k+=RT)rbody(z,z.members[begin+k],cc,rr,trial);
 __syncthreads();
}
__device__ void rpair_nodes(RC& z,int i,int j,const double* cc,const double* rr,bool trial){
 int* valid=trial?z.trial_valid:z.current_valid;
 // Snapshot flags before any thread can mark the completed transform valid.
 bool need_i=z.group[i]>=0&&!valid[i],need_j=z.group[j]>=0&&!valid[j];
 for(int k=threadIdx.x;k<2*z.m;k+=RT){int body=k<z.m?i:j,node=k%z.m;
  if(!(k<z.m?need_i:need_j))continue;int moved=z.group[body];
  const double* y=z.nodes+3*(body*z.m+node);const double* r=rr+9*moved;double* out=(trial?z.tx:z.x)+3*(body*z.m+node);
  for(int q=0;q<3;++q)out[q]=r[3*q]*y[0]+r[3*q+1]*y[1]+r[3*q+2]*y[2]+cc[3*moved+q];}
 __syncthreads();
 if(threadIdx.x==0){if(need_i)valid[i]=1;if(need_j)valid[j]=1;}
 __syncthreads();
}
__device__ double rdist(RC& z,int i,int j,int u,int v,int moved){
 bool aa=z.group[i]==moved&&moved>=0,bb=z.group[j]==moved&&moved>=0;
 const double* a=(aa?z.tx:z.x)+3*(i*z.m+u);const double* b=(bb?z.tx:z.x)+3*(j*z.m+v);
 const double* ca=(aa?z.tc:z.c)+3*i;const double* cb=(bb?z.tc:z.c)+3*j;
 double d2=0.;for(int q=0;q<3;++q){double d=b[q]-z.box*nearbyint((cb[q]-ca[q])/z.box)-a[q];d2+=d*d;}return d2;
}
__device__ unsigned int rcell_hash(int x,int y,int z){
 return ((unsigned int)x*73856093u)^((unsigned int)y*19349663u)^((unsigned int)z*83492791u);
}
// A trial rebuild must not change either the in-flight MH state or its
// summation order. A cell hash discovers exact candidates; a transposed
// bitmap emits precisely the original k=tid,tid+256,... list ordering.
// The bitmap costs m*m/8 bytes once per MC engine, not a dense FP64 tensor.
__device__ __noinline__ bool rbuild_cells(RC& z,const double* xa,const double* xb,
                                         const double* shift,int slot,int* list,double* ref){
 int tid=threadIdx.x,invalid=0;
 for(int v=tid;v<z.m;v+=RT)for(int q=0;q<3;++q){
  double b=(xb[3*v+q]+shift[q])/10.5,a=xa[3*v+q]/10.5;
  if(!isfinite(a)||!isfinite(b)||fabs(a)>=536870910.||fabs(b)>=536870910.)invalid=1;
  else z.hash_cells[3*v+q]=(int)floor(b);
 }
 // Unencodable shapes use the original builder, never an aliased cell key.
 if(__syncthreads_or(invalid))return false;
 for(int k=tid;k<z.hash_size;k+=RT)z.hash_heads[k]=0;
 for(int k=tid;k<RT*z.bitmap_words;k+=RT)z.trial_bitmap[k]=0u;
 __syncthreads();
 for(int v=tid;v<z.m;v+=RT){const int* c=z.hash_cells+3*v;
  unsigned int bucket=rcell_hash(c[0],c[1],c[2])&(z.hash_size-1);
  atomicAdd(z.hash_heads+bucket,1);
 }__syncthreads();
 // Contiguous bucket storage avoids a dependent global pointer chase for
 // every candidate. Atomics may permute nodes, but bitmap emission below
 // restores the exact original list order independently of insertion order.
 __shared__ int prefix[RT];
 int chunk=(z.hash_size+RT-1)/RT,begin=tid*chunk,end=min(z.hash_size,begin+chunk),count=0;
 for(int k=begin;k<end;++k)count+=z.hash_heads[k];prefix[tid]=count;__syncthreads();
 if(tid==0){int total=0;for(int q=0;q<RT;++q){int value=prefix[q];prefix[q]=total;total+=value;}}__syncthreads();
 int offset=prefix[tid];for(int k=begin;k<end;++k){int value=z.hash_heads[k];z.hash_heads[k]=offset;z.hash_ends[k]=offset;offset+=value;}
 __syncthreads();
 for(int v=tid;v<z.m;v+=RT){const int* c=z.hash_cells+3*v;
  unsigned int bucket=rcell_hash(c[0],c[1],c[2])&(z.hash_size-1);
  z.hash_next[atomicAdd(z.hash_ends+bucket,1)]=v;
 }__syncthreads();
 for(int u=tid;u<z.m;u+=RT){int low[3],high[3];
  for(int q=0;q<3;++q){double a=xa[3*u+q];
   double pad=1.e-9+128.*2.2204460492503131e-16*(fabs(a)+10.5);
   low[q]=(int)floor((a-10.5-pad)/10.5);high[q]=(int)floor((a+10.5+pad)/10.5);}
  for(int cx=low[0];cx<=high[0];++cx)for(int cy=low[1];cy<=high[1];++cy)for(int cz=low[2];cz<=high[2];++cz){
   unsigned int bucket=rcell_hash(cx,cy,cz)&(z.hash_size-1);
   for(int at=z.hash_heads[bucket];at<z.hash_ends[bucket];++at){int v=z.hash_next[at];
    const int* c=z.hash_cells+3*v;if(c[0]!=cx||c[1]!=cy||c[2]!=cz)continue;
    double square=0.;for(int q=0;q<3;++q){double d=xb[3*v+q]+shift[q]-xa[3*u+q];square+=d*d;}
    if(square<=110.25){int pair=u*z.m+v,owner=pair%RT,column=pair/RT;
     atomicOr(z.trial_bitmap+(column/32)*RT+owner,1u<<(column%32));}
   }
  }
 }__syncthreads();
 count=0;
 for(int word=0;word<z.bitmap_words;++word)count+=__popc(z.trial_bitmap[word*RT+tid]);
 prefix[tid]=count;__syncthreads();
 if(tid==0){int total=0;for(int q=0;q<RT;++q){int value=prefix[q];prefix[q]=total;total+=value;}
  if(total>z.L){*z.error=3;z.request[0]=total;}else z.counts[slot]=total;
 }__syncthreads();if(*z.error)return true;
 int pos=prefix[tid];
 for(int word=0;word<z.bitmap_words;++word){unsigned int bits=z.trial_bitmap[word*RT+tid];
  while(bits){int bit=__ffs(bits)-1;list[pos++]=(word*32+bit)*RT+tid;bits&=bits-1u;}}
 for(int k=tid;k<3*z.m;k+=RT){ref[k]=xa[k];ref[3*z.m+k]=xb[k]+shift[k%3];}
 __syncthreads();return true;
}
__device__ double rpair(RC& z,int i,int j,int moved,bool energy,double* minimum){
 int tid=threadIdx.x;rpair_nodes(z,i,j,z.C,z.R,false);bool aa=z.group[i]==moved&&moved>=0,bb=z.group[j]==moved&&moved>=0;
 const double* xa=(aa?z.tx:z.x)+3*i*z.m;const double* xb=(bb?z.tx:z.x)+3*j*z.m;
 const double* ca=(aa?z.tc:z.c)+3*i;const double* cb=(bb?z.tc:z.c)+3*j;
 double shift[3],image[3];for(int q=0;q<3;++q){image[q]=z.box*nearbyint((cb[q]-ca[q])/z.box);shift[q]=-image[q];}
 if(energy){double d2=0.;for(int q=0;q<3;++q){double d=cb[q]+shift[q]-ca[q];d2+=d*d;}
  double reach=(aa?z.tb:z.bounds)[i]+(bb?z.tb:z.bounds)[j]+6.;
  reach+=rmargin(reach,z.box,ca,cb);
  if(d2>reach*reach){*minimum=RINF;return 0.;}}
 __shared__ int slot,build,guard_skip,prefix[RT];
 if(tid==0){slot=z.slots[i*z.n+j];build=0;
  if(slot<0){if(*z.used>=z.E){*z.error=1;}else{slot=(*z.used)++;z.slots[i*z.n+j]=slot;build=1;}}}
 __syncthreads();if(*z.error)return RNAN;
 double* ref=z.refs+(long long)slot*6*z.m;
 if(!build){
  if(tid==0){guard_skip=rguard_safe(z,slot,i,j,aa,bb,shift);++z.guard_stats[guard_skip?0:1];}__syncthreads();
  if(!guard_skip){double ma=0.,mb=0.;for(int k=tid;k<z.m;k+=RT){double a=0.,b=0.;
   for(int q=0;q<3;++q){double u=xa[3*k+q]-ref[3*k+q],v=xb[3*k+q]+shift[q]-ref[3*z.m+3*k+q];a+=u*u;b+=v*v;}
   ma=fmax(ma,a);mb=fmax(mb,b);}
  double am=rmax(ma,z.scratch),bm=rmax(mb,z.scratch);
  if(tid==0){double a=sqrt(am),b=sqrt(bm);build=a+b>2.;
   if(!build)rguard_save(z,slot,i,j,aa,bb,shift,a,b);
   else if(USE_VERLET_GUARD)z.guard_valid[slot]=0;
  }__syncthreads();}}
 if(build&&moved<0){if(tid==0){*z.error=2;z.request[0]=i;z.request[1]=j;z.request[2]=slot;}__syncthreads();return RNAN;}
 int* list=z.lists+(long long)slot*z.L;
#if USE_TRIAL_CELLS
 if(build&&z.hash_size){bool built=rbuild_cells(z,xa,xb,shift,slot,list,ref);
  if(tid==0&&built){++z.trial_stats[0];build=0;if(!*z.error)rguard_save(z,slot,i,j,aa,bb,shift,0.,0.);}
  __syncthreads();if(*z.error)return RNAN;}
#endif
 if(build){int count=0;for(int k=tid;k<z.m*z.m;k+=RT)if(rdist(z,i,j,k/z.m,k%z.m,moved)<=110.25)++count;
  prefix[tid]=count;__syncthreads();if(tid==0){++z.trial_stats[1];int sum=0;for(int q=0;q<RT;++q){int v=prefix[q];prefix[q]=sum;sum+=v;}if(sum>z.L){*z.error=3;z.request[0]=sum;}else z.counts[slot]=sum;}__syncthreads();
  if(*z.error)return RNAN;
  int pos=prefix[tid];for(int k=tid;k<z.m*z.m;k+=RT)if(rdist(z,i,j,k/z.m,k%z.m,moved)<=110.25)list[pos++]=k;
  for(int k=tid;k<3*z.m;k+=RT){ref[k]=xa[k];ref[3*z.m+k]=xb[k]+shift[k%3];}__syncthreads();
  if(tid==0)rguard_save(z,slot,i,j,aa,bb,shift,0.,0.);__syncthreads();}
 double value=0.,near=RINF;
 const unsigned char* allowed=z.allowed+BP*(i*z.n+j);
 for(int k=tid;k<z.counts[slot];k+=RT){int pair=list[k],u=pair/z.m,v=pair%z.m;
  double square=0.;for(int q=0;q<3;++q){double d=xb[3*v+q]-image[q]-xa[3*u+q];square+=d*d;}
  double d=sqrt(square);near=fmin(near,d);
  if(energy&&d<=z.p[0]){int b=z.port_index[u];bool excluded=b>=0&&allowed[b]&&v==z.bp[2*b+1];
   if(b==-2)for(int k=0;k<BP;++k)if(allowed[k]&&u==z.bp[2*k]&&v==z.bp[2*k+1])excluded=true;
   if(!excluded){double r=fmax(d,z.p[1]);value+=(z.p[2]*exp(-z.p[3]*r)/r-z.p[4]+z.p[5]*fmax(z.p[1]-d,0.))/z.p[6];}}}
 if(energy&&tid<BP&&allowed[tid]){double d=sqrt(rdist(z,i,j,z.bp[2*tid],z.bp[2*tid+1],moved));const double* b=z.bind+4*(tid%HP);
  value-=log1p(z.p[7]*exp(-.5*(d-b[0])*(d-b[0]))*rswitch(d,4.,6.));
  double e=exp(-b[3]*(d-b[1]));value+=b[2]*(e*e-2.*e)*rswitch(d,1.,2.);}
 double result=energy?rsum(value,z.scratch):0.;double md=rmin(near,z.scratch);
 *minimum=z.counts[slot]?md:10.5;return result;
}
extern "C" __global__ void cluster_packet(
 double* C,double* R,const double* B,const int* group,const int* starts,const int* members,
 const double* nodes,const double* offsets,const double* orient,const double* body_radius,
 const double* cluster_radius,double* c,double* br,double* x,double* tc,double* tr,double* tx,
 double* bounds,double* tb,const int* bp,const unsigned char* allowed,const unsigned char* freeports,
 const double* bind,const double* p,int* slots,int* counts,int* lists,double* refs,int* used,int* request,
 double* energies,double* proposed,double* lower,int* candidates,double* backup,
 double* trialC,double* trialR,int* pairflags,
 const double* noise,const double* keys,const double* logu,int K,int N,int M,int G,int E,int L,
 double box,double begin,double end,double output_at,double handoff,double fixed_h,int events,
 double* result,double* traces,int trace,const double* local_boxes,double* boxes,double* trial_boxes,const int* port_index,double* swept_bounds,
 int hash_size,int bitmap_words,int* hash_heads,int* hash_ends,int* hash_next,int* hash_cells,unsigned int* trial_bitmap,
 double* guard_meta,int* guard_valid,
 const double* domain_anchors,const double* domain_envelopes,const int* domain_mask,
 const int* domain_pairs,const int* domain_count,int* screen_flags){
 int tid=threadIdx.x;
 __shared__ double scratch[RT],clock,h,gap,minport,protection,oldtotal,newtotal;
 __shared__ double body_centers[3*RG],cluster_centers[3*RG],sphere_radius[RG],frozen_radius[RG];
 __shared__ double old_image[3],choice_image[12];
 __shared__ unsigned long long stamp,cycles[4];
 // Validity is kernel-local; every launch starts cold, including external pose/shape updates.
 __shared__ int current_valid[RG],trial_valid[RG];
 __shared__ int witness,full_fpt;
 __shared__ int trial_stats[2];
 __shared__ int guard_stats[2];
 __shared__ int domain_valid,domain_sparse_screens,domain_fallbacks;
 __shared__ int error,completed,attempts,accepted,buffer,reason,ncandidate,permutation[RG],interacting[RG],accept,box_skip;
 if(tid==0){error=completed=attempts=accepted=buffer=reason=0;witness=-1;clock=begin;gap=minport=protection=RINF;stamp=clock64();for(int k=0;k<4;++k)cycles[k]=0;}
 RC z={N,M,G,E,L,box,C,R,B,group,nodes,offsets,orient,starts,members,c,br,x,tc,tr,tx,bounds,tb,bp,allowed,freeports,bind,p,slots,counts,lists,refs,used,&error,request,scratch,current_valid,trial_valid,local_boxes,boxes,trial_boxes,port_index};
 z.hash_size=hash_size;z.bitmap_words=bitmap_words;z.hash_heads=hash_heads;z.hash_ends=hash_ends;z.hash_next=hash_next;z.hash_cells=hash_cells;z.trial_bitmap=trial_bitmap;z.trial_stats=trial_stats;
 z.nextC=trialC;z.nextR=trialR;z.guard_meta=guard_meta;z.guard_valid=guard_valid;z.guard_stats=guard_stats;
 if(tid<2){trial_stats[tid]=0;guard_stats[tid]=0;}
 if(tid==0){domain_valid=USE_PACKET_DOMAINS;domain_sparse_screens=domain_fallbacks=0;}
 // Validity is launch-local. External/FPT/MC-mirror updates or a host-side
 // neighbor rebuild cannot leave a certificate for a different reference.
 for(int k=tid;k<E;k+=RT)guard_valid[k]=0;
 for(int i=tid;i<N;i+=RT)current_valid[i]=trial_valid[i]=0;
 __syncthreads();
 for(int i=tid;i<N;i+=RT)bounds[i]=radius_bound(br+9*i,body_radius[i]);__syncthreads();
 if(USE_GEOMETRY_BOUNDS)for(int i=tid;i<N;i+=RT){int g=group[i];rbox(z,i,g<0?c+3*i:C+3*g,g<0?br+9*i:R+9*g,false);}__syncthreads();
 for(int step=0;step<=K;++step){
  if(trace)for(int k=tid;k<12*G;k+=RT)traces[(long long)completed*12*G+k]=k<3*G?C[k]:R[k-3*G];
  // Current minimum distances are reusable only inside this sweep, before any pose commit.
  if(!events){for(int k=tid;k<N*N;k+=RT)lower[k]=RNAN;__syncthreads();}
  if(events){
   for(int i=tid;i<N;i+=RT)bounds[i]=radius_bound(br+9*i,body_radius[i]);__syncthreads();
   if(domain_valid){bool escaped=false;
    for(int i=tid;i<N;i+=RT)escaped|=!rdomain_inside(c+3*i,bounds[i],domain_anchors+3*i,domain_envelopes[i],box);
    if(__syncthreads_or(escaped)){if(tid==0){domain_valid=0;++domain_fallbacks;}}__syncthreads();}
   // Public endpoints retain the exact original diagnostic minimum. Inside
   // a packet, every omitted pair is beyond both 8.5 nm and dt saturation.
   bool sparse=domain_valid&&completed<K&&clock<end&&clock<output_at;
   int pair_count=sparse?domain_count[0]:N*N;
   if(tid==0)domain_sparse_screens+=sparse;__syncthreads();
   for(int k=tid;k<3*N;k+=RT)body_centers[k]=c[k];
   for(int k=tid;k<3*G;k+=RT)cluster_centers[k]=C[k];
   for(int i=tid;i<N;i+=RT)sphere_radius[i]=bounds[i];
   for(int i=tid;i<G;i+=RT)frozen_radius[i]=cluster_radius[i];
   __syncthreads();
   double best=RINF;
   for(int index=tid;index<pair_count;index+=RT){int k=sparse?domain_pairs[index]:index;int i=k/N,j=k%N;double lo=RINF;
    if(i<j){double d2=0.;for(int q=0;q<3;++q){double d=body_centers[3*j+q]-body_centers[3*i+q];d-=box*nearbyint(d/box);d2+=d*d;}
     proposed[k]=d2; // MH overwrites this workspace only after all screens.
     lo=sqrt(d2)-sphere_radius[i]-sphere_radius[j];if(group[i]!=group[j]&&lo>8.5)best=fmin(best,lo);}
    lower[k]=RNAN;screen_flags[index]=i<j&&lo<=8.5;
   }
   double far=rmin(best,scratch);
   int count=rcompact(screen_flags,candidates,pair_count,sparse?domain_pairs:nullptr);if(tid==0){gap=far;minport=RINF;ncandidate=count;}
   __syncthreads();
   for(int v=0;v<ncandidate;++v){int i=candidates[v]/N,j=candidates[v]%N;
    // An unallocated/empty list returns the original 10.5 nm sentinel. Do
    // not replace a nonempty list's minimum: that could alter adaptive dt.
    if(tid==0){int slot=slots[i*N+j];box_skip=USE_GEOMETRY_BOUNDS&&(slot<0||counts[slot]==0)&&rbox_far(z,i,j,false,false,10.5);}__syncthreads();
    if(!box_skip)rpair_nodes(z,i,j,C,R,false);
    if(group[i]!=group[j]){double minimum=10.5;if(!box_skip)rpair(z,i,j,-1,false,&minimum);if(tid==0){gap=fmin(gap,minimum);if(!error)lower[i*N+j]=minimum;}__syncthreads();if(error)break;}
    double d=RINF;if(tid<BP&&freeports[BP*(i*N+j)+tid])d=sqrt(box_skip?rport_distance(z,i,j,bp[2*tid],bp[2*tid+1]):rdist(z,i,j,bp[2*tid],bp[2*tid+1],-1));
    double md=rmin(d,scratch);if(tid==0)minport=fmin(minport,md);__syncthreads();
   }
   if(error){if(tid==0)reason=error==1?4:(error==3?8:6);break;}
   // One real ordered pair below the unchanged FPT threshold proves that
   // the global minimum is also below it. Recheck that witness at every
   // new pose. A failed certificate always triggers a full scan, and every
   // externally visible exit recomputes the exact diagnostic minimum.
   if(tid==0){full_fpt=1;
    if(USE_FPT_WITNESS&&G>=8&&witness>=0&&completed<K&&minport>handoff+1.e-9&&clock<end&&clock<output_at){
     int i=witness/G,j=witness%G;double d2=0.;for(int q=0;q<3;++q){double d=cluster_centers[3*i+q]-cluster_centers[3*j+q];d-=box*nearbyint(d/box);d2+=d*d;}
     double upper=.5*(sqrt(d2)-frozen_radius[i]-frozen_radius[j]-7.);
     if(upper<110.-1.e-9){full_fpt=0;protection=upper;}
    }
   }__syncthreads();
   if(full_fpt){double near=RINF;int near_pair=-1;
   // Assign individual ordered pairs, rather than one serial G-element row
   // per thread. Keep both directions and the original subtraction order:
   // unequal radii can round differently, so symmetry must not drop one.
   if(G==1)near=box*.25;
   else for(int k=tid;k<G*G;k+=RT){int i=k/G,j=k%G;if(i!=j){double d2=0.;
    for(int q=0;q<3;++q){double d=cluster_centers[3*i+q]-cluster_centers[3*j+q];d-=box*nearbyint(d/box);d2+=d*d;}
    double value=.5*(sqrt(d2)-frozen_radius[i]-frozen_radius[j]-7.);if(value<near){near=value;near_pair=k;}}}
   double radius=rmin(near,scratch);
   if(tid==0){protection=radius;witness=G*G;}__syncthreads();
   if(near_pair>=0&&near==radius)atomicMin(&witness,near_pair);__syncthreads();
   if(tid==0&&witness==G*G)witness=-1;__syncthreads();
   }
   if(tid==0){if(minport<handoff-1.e-9)reason=1;else if(minport<=handoff+1.e-9)reason=7;else if(gap>8.5&&protection>=110.-1.e-9)reason=2;}__syncthreads();
   if(reason&&sparse){double far=RINF;
    for(int k=tid;k<N*N;k+=RT){int i=k/N,j=k%N;if(i<j&&!domain_mask[k]&&group[i]!=group[j]){double d2=0.;
     for(int q=0;q<3;++q){double d=body_centers[3*j+q]-body_centers[3*i+q];d-=box*nearbyint(d/box);d2+=d*d;}
     double lo=sqrt(d2)-sphere_radius[i]-sphere_radius[j];if(lo>8.5)far=fmin(far,lo);}}
    double exact_far=rmin(far,scratch);if(tid==0)gap=fmin(gap,exact_far);__syncthreads();}
   if(reason)break;
  }
  if(tid==0){if(clock>=end)reason=3;else if(clock>=output_at)reason=5;}__syncthreads();if(reason)break;
  if(tid==0){unsigned long long t=clock64();cycles[0]+=t-stamp;stamp=t;}__syncthreads();
  if(completed==K)break;
  if(tid==0){h=fixed_h>0.?fixed_h:(gap<=8.5?1.e-5:fmin(.001,fmax(1.e-5,pow(.1*fmax(.05,gap-6.),2.)/(4.*p[8]))));
   h=fmin(h,fmax(0.,(end-clock)/1.e6));if(h<=0.)reason=3;}
  __syncthreads();if(reason)break;

  for(int k=tid;k<12*G;k+=RT)backup[k]=k<3*G?C[k]:R[k-3*G];
  if(tid<G){
   int moved=tid,rank=0;double key=keys[step*G+tid];for(int j=0;j<G;++j)rank+=(keys[step*G+j]<key||(keys[step*G+j]==key&&j<tid));permutation[rank]=tid;
   interacting[tid]=0;double ee[6],half[9],full[9],u[3];
   for(int q=0;q<6;++q){ee[q]=0.;for(int j=0;j<6;++j)ee[q]+=B[36*moved+6*q+j]*noise[(step*G+moved)*6+j];ee[q]*=sqrt(h);}
   exponential(.5*ee[3],.5*ee[4],.5*ee[5],half);exponential(ee[3],ee[4],ee[5],full);
   for(int q=0;q<3;++q)u[q]=half[3*q]*ee[0]+half[3*q+1]*ee[1]+half[3*q+2]*ee[2];
   const double* rr=R+9*moved;for(int q=0;q<3;++q){trialC[3*moved+q]=C[3*moved+q]+rr[3*q]*u[0]+rr[3*q+1]*u[1]+rr[3*q+2]*u[2];
    for(int b=0;b<3;++b)trialR[9*moved+3*q+b]=rr[3*q]*full[b]+rr[3*q+1]*full[3+b]+rr[3*q+2]*full[6+b];}
  }
  __syncthreads();
  for(int i=tid;i<N;i+=RT){trial_valid[i]=0;int moved=group[i];if(moved>=0)rbody(z,i,trialC+3*moved,trialR+9*moved,true);
   else{for(int q=0;q<3;++q)tc[3*i+q]=c[3*i+q];for(int q=0;q<9;++q)tr[9*i+q]=br[9*i+q];}
   tb[i]=radius_bound(tr+9*i,body_radius[i]);if(USE_GEOMETRY_BOUNDS&&moved<0)rbox(z,i,c+3*i,br+9*i,true);
   double shift2=0.;for(int q=0;q<3;++q){double d=tc[3*i+q]-c[3*i+q];shift2+=d*d;}
   swept_bounds[i]=fmax(bounds[i],tb[i]+sqrt(shift2));}
  __syncthreads();
  if(domain_valid){bool escaped=false;
   for(int i=tid;i<N;i+=RT)escaped|=!rdomain_inside(c+3*i,bounds[i],domain_anchors+3*i,domain_envelopes[i],box)||
                                  !rdomain_inside(tc+3*i,tb[i],domain_anchors+3*i,domain_envelopes[i],box);
   if(__syncthreads_or(escaped)){
    // The sparse current screen did not initialize omitted workspaces.
    // Populate them before evaluating this unchanged proposal densely.
    for(int k=tid;k<N*N;k+=RT)if(!domain_mask[k]){lower[k]=RNAN;
     if(events){int i=k/N,j=k%N;double d2=0.;for(int q=0;q<3;++q){double d=c[3*j+q]-c[3*i+q];d-=box*nearbyint(d/box);d2+=d*d;}proposed[k]=d2;}}
    if(tid==0){domain_valid=0;++domain_fallbacks;}
   }__syncthreads();}
  // Screen all four old/trial choices before any sequential MH decision.
  bool sparse_mh=domain_valid;int mh_pair_count=sparse_mh?domain_count[0]:N*N;
  for(int index=tid;index<mh_pair_count;index+=RT){int k=sparse_mh?domain_pairs[index]:index;int i=k/N,j=k%N;bool hit=false;
   bool possible=i<j&&group[i]!=group[j]&&(group[i]>=0||group[j]>=0);
   // One enclosing old-center sphere contains both poses. The periodic
   // minimum-image metric obeys the triangle inequality; unwrapped motion
   // only enlarges this bound. Most pairs avoid all four detailed screens.
   if(USE_GEOMETRY_BOUNDS&&possible){double d2=events?proposed[k]:0.;if(!events)for(int q=0;q<3;++q){double d=c[3*j+q]-c[3*i+q];d-=box*nearbyint(d/box);d2+=d*d;}
    double reach=swept_bounds[i]+swept_bounds[j]+fmax(6.,p[0]);
    reach+=rmargin(reach,box,c+3*i,c+3*j)+512.*2.2204460492503131e-16*reach;
    possible=d2<=reach*reach;}
   if(possible)
    for(int aa=0;aa<2;++aa)for(int bb=0;bb<2;++bb){double d2=0.;const double* ca=(aa?tc:c)+3*i;const double* cb=(bb?tc:c)+3*j;
     for(int q=0;q<3;++q){double d=cb[q]-ca[q];d-=box*nearbyint(d/box);d2+=d*d;}
     double reach=(aa?tb:bounds)[i]+(bb?tb:bounds)[j]+fmax(6.,p[0]);reach+=rmargin(reach,box,ca,cb);hit|=d2<=reach*reach;}
   pairflags[k]=hit;screen_flags[index]=hit;
  }
  __syncthreads();int count=rcompact(screen_flags,candidates,mh_pair_count,sparse_mh?domain_pairs:nullptr);if(tid==0)ncandidate=count;__syncthreads();
  if(tid==0){unsigned long long t=clock64();cycles[1]+=t-stamp;stamp=t;}__syncthreads();
  // A node-distance certificate proves zero DH and capture energy for all
  // four choices. Omitted Verlet entries are at least 8.5 nm away now.
  for(int v=0;v<ncandidate;++v){int i=candidates[v]/N,j=candidates[v]%N;double minimum=lower[i*N+j];
   if(tid==0){box_skip=USE_GEOMETRY_BOUNDS;for(int aa=0;aa<2&&box_skip;++aa)for(int bb=0;bb<2;++bb)
     box_skip&=rbox_far(z,i,j,aa,bb,fmax(6.,p[0])+1.e-8);
    if(box_skip){pairflags[i*N+j]=0;energies[i*N+j]=0.;}}__syncthreads();
   if(box_skip)continue;
   if(isnan(minimum)){rpair(z,i,j,-1,false,&minimum);if(error)break;}
   // Every node and port uses the same four center-image shifts. Compute
   // them once per body pair, not twelve FP64 divisions per node.
   if(tid<3)old_image[tid]=-box*nearbyint((c[3*j+tid]-c[3*i+tid])/box);
   if(tid<12){int choice=tid/3,q=tid%3,aa=choice/2,bb=choice%2;
    choice_image[tid]=-box*nearbyint(((bb?tc:c)[3*j+q]-(aa?tc:c)[3*i+q])/box);}
   __syncthreads();
   if(USE_DISPLACEMENT_BOUNDS){
    if(tid==0){double zero[3]={0.,0.,0.};double a=rmove_bound(z,i,true,trialC,trialR,zero,zero),b=0.;
     for(int choice=0;choice<4;++choice)b=fmax(b,rmove_bound(z,j,choice%2,trialC,trialR,choice_image+3*choice,old_image));
     box_skip=fmin(minimum,8.5)-a-b>p[0]+1.e-8;}
    __syncthreads();
    if(box_skip){double capture=0.;if(tid<BP&&allowed[BP*(i*N+j)+tid])
      for(int choice=0;choice<4;++choice){double d2=rport_choice(z,i,j,bp[2*tid],bp[2*tid+1],choice/2,choice%2,trialC,trialR,choice_image+3*choice);
       capture=fmax(capture,d2<=(6.+1.e-8)*(6.+1.e-8)?1.:0.);}
     double cap=rmax(capture,scratch);if(tid==0){box_skip=cap==0.;if(box_skip){pairflags[i*N+j]=0;energies[i*N+j]=0.;}}__syncthreads();}
    if(box_skip)continue;
   }
   rpair_nodes(z,i,j,trialC,trialR,true);
   double ma=0.,mb=0.;
   for(int k=tid;k<M;k+=RT){double da=0.;for(int q=0;q<3;++q){double d=tx[3*(i*M+k)+q]-x[3*(i*M+k)+q];da+=d*d;}ma=fmax(ma,da);
    for(int aa=0;aa<2;++aa)for(int bb=0;bb<2;++bb){double db=0.;for(int q=0;q<3;++q){
     double sh=choice_image[3*(2*aa+bb)+q];
     double d=(bb?tx:x)[3*(j*M+k)+q]+sh-x[3*(j*M+k)+q]-old_image[q];db+=d*d;}mb=fmax(mb,db);}}
   double am=rmax(ma,scratch),bm=rmax(mb,scratch);double capture=0.;
   if(tid<BP&&allowed[BP*(i*N+j)+tid])for(int aa=0;aa<2;++aa)for(int bb=0;bb<2;++bb){double d2=0.;for(int q=0;q<3;++q){
    double sh=choice_image[3*(2*aa+bb)+q];
    double d=(bb?tx:x)[3*(j*M+bp[2*tid+1])+q]+sh-(aa?tx:x)[3*(i*M+bp[2*tid])+q];d2+=d*d;}capture=fmax(capture,d2<=(6.+1.e-8)*(6.+1.e-8)?1.:0.);}
   double cap=rmax(capture,scratch);
   if(tid==0&&fmin(minimum,8.5)-sqrt(am)-sqrt(bm)>p[0]+1.e-8&&cap==0.){pairflags[i*N+j]=0;energies[i*N+j]=0.;}__syncthreads();
  }
  __syncthreads();
  if(tid==0){unsigned long long t=clock64();cycles[2]+=t-stamp;stamp=t;}__syncthreads();
  if(!error){
   if(tid==0){int count=0;for(int v=0;v<ncandidate;++v){int pair=candidates[v];if(pairflags[pair]){candidates[count++]=pair;int i=pair/N,j=pair%N;if(group[i]>=0)interacting[group[i]]=1;if(group[j]>=0)interacting[group[j]]=1;}}ncandidate=count;}
   __syncthreads();
   if(tid<G&&!interacting[tid]){for(int q=0;q<3;++q)C[3*tid+q]=trialC[3*tid+q];for(int q=0;q<9;++q)R[9*tid+q]=trialR[9*tid+q];}
   for(int i=tid;i<N;i+=RT)if(group[i]>=0&&!interacting[group[i]]){for(int q=0;q<3;++q)c[3*i+q]=tc[3*i+q];for(int q=0;q<9;++q)br[9*i+q]=tr[9*i+q];if(USE_GEOMETRY_BOUNDS)for(int q=0;q<6;++q)boxes[6*i+q]=trial_boxes[6*i+q];bounds[i]=tb[i];current_valid[i]=0;}
  }
  __syncthreads();int saved_attempts=attempts,saved_accepted=accepted;
  if(tid==0){attempts+=G;for(int k=0;k<G;++k)accepted+=!interacting[k];}__syncthreads();
  for(int position=0;position<G&&!error;++position){int moved=permutation[position];if(!interacting[moved])continue;
   if(tid==0)oldtotal=newtotal=0.;__syncthreads();
   for(int v=0;v<ncandidate;++v){int i=candidates[v]/N,j=candidates[v]%N;if(group[i]!=moved&&group[j]!=moved)continue;
    double minimum;double old=energies[i*N+j];
    if(isnan(old)){old=rpair(z,i,j,-1,true,&minimum);if(tid==0)energies[i*N+j]=old;__syncthreads();if(error)break;}
    double next=rpair(z,i,j,moved,true,&minimum);if(tid==0){oldtotal+=old;newtotal+=next;proposed[i*N+j]=next;}__syncthreads();if(error)break;
   }
   if(error)break;
   if(tid==0){double du=newtotal-oldtotal;accept=isfinite(du)&&(du<=0.||logu[step*G+moved]<-du);accepted+=accept;
    if(accept){for(int q=0;q<3;++q)C[3*moved+q]=trialC[3*moved+q];for(int q=0;q<9;++q)R[9*moved+q]=trialR[9*moved+q];
     for(int v=0;v<ncandidate;++v){int pair=candidates[v];if(group[pair/N]==moved||group[pair%N]==moved)energies[pair]=proposed[pair];}}}
   __syncthreads();if(accept){int num=starts[moved+1]-starts[moved];
    for(int k=tid;k<num;k+=RT){int i=members[starts[moved]+k];for(int q=0;q<3;++q)c[3*i+q]=tc[3*i+q];for(int q=0;q<9;++q)br[9*i+q]=tr[9*i+q];if(USE_GEOMETRY_BOUNDS)for(int q=0;q<6;++q)boxes[6*i+q]=trial_boxes[6*i+q];bounds[i]=tb[i];current_valid[i]=0;}}
   __syncthreads();
  }
  if(error){for(int k=tid;k<12*G;k+=RT){if(k<3*G)C[k]=backup[k];else R[k-3*G]=backup[k];}__syncthreads();
   for(int moved=0;moved<G;++moved)rnodes(z,moved,C+3*moved,R+9*moved,false);
   for(int k=tid;k<N*N;k+=RT)energies[k]=RNAN;
   for(int i=tid;i<N;i+=RT)current_valid[i]=trial_valid[i]=0;
   if(tid==0){attempts=saved_attempts;accepted=saved_accepted;reason=error==1?4:(error==3?8:6);}__syncthreads();break;}
  if(tid==0){unsigned long long t=clock64();cycles[3]+=t-stamp;stamp=t;}__syncthreads();
  if(tid==0){++completed;clock+=h*1.e6;buffer+=h>1.e-5;}
  __syncthreads();
 }
 if(tid==0){result[0]=reason;result[1]=completed;result[2]=clock;result[3]=attempts;result[4]=accepted;result[5]=buffer;result[6]=gap;result[7]=minport;result[8]=protection;result[9]=error;result[10]=*used;for(int k=0;k<4;++k)result[11+k]=cycles[k];for(int k=0;k<3;++k)result[15+k]=request[k];result[18]=trial_stats[0];result[19]=trial_stats[1];result[20]=guard_stats[0];result[21]=guard_stats[1];result[22]=domain_sparse_screens;result[23]=domain_fallbacks;result[24]=USE_PACKET_DOMAINS?domain_count[0]:N*N;}
}
// Packed geometry: body center (3), enclosing radius (1), node-AABB center
// and extent (6). Its transform order is identical to rbody/rbox.
__device__ void rfree_geometry(const double* C,const double* R,const int* groups,
 const double* offsets,const double* orient,const double* body_radius,const double* local_boxes,
 const double* initialc,const double* initialbr,double* geometry,int i,int initial){
 int g=groups[i];const double* rr=R+9*g;const double* o=offsets+3*i;const double* t=orient+9*i;
 const double* local=local_boxes+6*i;double* out=geometry+10*i;double br[9];
 for(int q=0;q<3;++q){out[q]=initial?initialc[3*i+q]:C[3*g+q]+rr[3*q]*o[0]+rr[3*q+1]*o[1]+rr[3*q+2]*o[2];
  for(int b=0;b<3;++b)br[3*q+b]=initial?initialbr[9*i+3*q+b]:rr[3*q]*t[b]+rr[3*q+1]*t[3+b]+rr[3*q+2]*t[6+b];
  out[4+q]=rr[3*q]*local[0]+rr[3*q+1]*local[1]+rr[3*q+2]*local[2]+C[3*g+q];
  out[7+q]=fabs(rr[3*q])*local[3]+fabs(rr[3*q+1])*local[4]+fabs(rr[3*q+2])*local[5];}
 out[3]=radius_bound(br,body_radius[i]);
}
__device__ double rfree_d2(const double* a,const double* b,double box){
 double d2=0.;for(int q=0;q<3;++q){double d=b[q]-a[q];d-=box*nearbyint(d/box);d2+=d*d;}return d2;
}
__device__ bool rfree_box_far(const double* a,const double* b,double box,double cutoff){
 double margin=rmargin(cutoff,box,a,b),square=0.;
 for(int q=0;q<3;++q){double shift=-box*nearbyint((b[q]-a[q])/box);
  double pad=margin+128.*2.2204460492503131e-16*(fabs(a[4+q])+fabs(b[4+q])+a[7+q]+b[7+q]);
  double d=fmax(0.,fabs(b[4+q]+shift-a[4+q])-a[7+q]-b[7+q]-pad);square+=d*d;}
 return square>(cutoff+margin)*(cutoff+margin);
}
__device__ double rfree_point(const double* C,const double* R,const int* groups,
 const double* nodes,int body,int node,int q,int M){
 int g=groups[body];const double* r=R+9*g;const double* y=nodes+3*(body*M+node);
 return r[3*q]*y[0]+r[3*q+1]*y[1]+r[3*q+2]*y[2]+C[3*g+q];
}
__device__ double rfree_cached_point(const double* C,const double* R,const int* groups,
 const double* nodes,int body,int node,int q,int M,const double* cache){
 return cache?cache[3*node+q]:rfree_point(C,R,groups,nodes,body,node,q,M);
}
// Disposable coordinates for domain-pair endpoints only. No proposal, list,
// energy, reference, owner clock or canonical body position is changed here.
extern "C" __global__ void cache_pair_pose_nodes(
 const double* poses,const double* clock_info,const int* initial_ok,const int* pairs,
 const int* groups,const double* nodes,double* output,int N,int G,int M,int P){
 int step=blockIdx.y;long long item=(long long)blockIdx.x*RT+threadIdx.x;
 if(!initial_ok[0]||step>(int)clock_info[0]||item>=(long long)P*6*M)return;
 int v=item/(6*M),within=item%(6*M),side=within/(3*M),node=(within%(3*M))/3,q=within%3;
 int pair=pairs[v],body=side?pair%N:pair/N;
 const double* C=poses+(long long)step*12*G;const double* R=C+3*G;
 output[(long long)step*P*6*M+item]=rfree_point(C,R,groups,nodes,body,node,q,M);
}
// Internal pairs retain all original handoff checks in the FULL domain
// verifier. They are not inter-cluster MC energies and must not exhaust an
// external-energy work/memory guard merely because a rigid aggregate grows.
extern "C" __global__ void prepare_energy_pairs(
 const int* domain_pairs,const int* domain_count,const int* groups,int* flags,
 int* pairs,int* index,int* counts,int N){
 int tid=threadIdx.x,size=domain_count[0];
 for(int k=tid;k<N*N;k+=RT)index[k]=-1;
 for(int v=tid;v<size;v+=RT){int pair=domain_pairs[v];flags[v]=groups[pair/N]!=groups[pair%N];}
 __syncthreads();int kept=rcompact(flags,pairs,size,domain_pairs);
 for(int v=tid;v<kept;v+=RT)index[pairs[v]]=v;
 if(tid==0){counts[0]=kept;counts[1]=size;}
}
__device__ double rfree_minimum(const double* C,const double* R,const int* groups,const double* nodes,
 const int* list,int count,int i,int j,int M,const double* shift,double* scratch,
 const double* ca=nullptr,const double* cb=nullptr){
 double md=RINF;
 for(int k=threadIdx.x;k<count;k+=RT){int pair=list[k];double square=0.;
  for(int q=0;q<3;++q){double a=rfree_cached_point(C,R,groups,nodes,i,pair/M,q,M,ca),b=rfree_cached_point(C,R,groups,nodes,j,pair%M,q,M,cb);
   double d=b+shift[q]-a;square+=d*d;}md=fmin(md,square);}
 double value=rmin(md,scratch);return count?sqrt(value):10.5;
}
__device__ bool rfree_internal_port_bad(const double* C,const double* R,const int* groups,
 const double* nodes,const int* bp,const unsigned char* freeports,const double* a,const double* b,
 int pair,int i,int j,int M,double box,double handoff){
 int port=threadIdx.x;if(port>=BP||!freeports[BP*pair+port])return false;
 double square=0.;for(int q=0;q<3;++q){double shift=-box*nearbyint((b[q]-a[q])/box);
  double d=rfree_point(C,R,groups,nodes,j,bp[2*port+1],q,M)+shift-rfree_point(C,R,groups,nodes,i,bp[2*port],q,M);square+=d*d;}
 return !(square>(handoff+1.e-8)*(handoff+1.e-8));
}
extern "C" __global__ void free_initial_screen(
 const double* C,const double* R,const int* groups,const double* offsets,const double* orient,
 const double* body_radius,const double* local_boxes,const double* c,const double* br,
 const int* pairs,const int* count,const int* slots,const int* counts,
 const double* nodes,const double* refs,const int* lists,const double* energies,
 const int* bp,const unsigned char* allowed,const unsigned char* freeports,
 double* geometry,int* initial_ok,int* zero_energy,double* clock_info,
 int N,int G,int M,int L,double box,double cutoff,double handoff,double fixed_h,int events,int energy_mode){
 int tid=threadIdx.x;
 __shared__ double scratch[RT],shift[3];__shared__ int bad,short_step,need,slot;
 if(tid==0){bad=short_step=0;}__syncthreads();
 for(int i=tid;i<N;i+=RT)rfree_geometry(C,R,groups,offsets,orient,body_radius,local_boxes,c,br,geometry,i,1);
 for(int k=tid;k<N*N;k+=RT)zero_energy[k]=0;__syncthreads();
 for(int v=0;v<count[0];++v){int pair=pairs[v],i=pair/N,j=pair%N;
  const double* a=geometry+10*i;const double* b=geometry+10*j;
  if(groups[i]==groups[j]){int port_bad=__syncthreads_or(events&&rfree_internal_port_bad(C,R,groups,nodes,bp,freeports,a,b,pair,i,j,M,box,handoff));
   if(tid==0)bad|=port_bad;__syncthreads();if(bad)break;continue;}
  if(tid==0){double lo=sqrt(rfree_d2(a,b,box))-a[3]-b[3];slot=slots[pair];
   need=lo<=8.5&&!((slot<0||counts[slot]==0)&&rfree_box_far(a,b,box,10.5));
   if(need&&slot<0)bad=1;}
  __syncthreads();int failed_pair=bad,check_nodes=need;__syncthreads();if(failed_pair)break;if(!check_nodes)continue;
  if(tid<3)shift[tid]=-box*nearbyint((b[tid]-a[tid])/box);__syncthreads();
  const double* ref=refs+(long long)slot*6*M;double ma=0.,mb=0.;
  for(int k=tid;k<M;k+=RT){double da=0.,db=0.;for(int q=0;q<3;++q){
   double x=rfree_point(C,R,groups,nodes,i,k,q,M)-ref[3*k+q];
   double y=rfree_point(C,R,groups,nodes,j,k,q,M)+shift[q]-ref[3*M+3*k+q];da+=x*x;db+=y*y;}
   ma=fmax(ma,da);mb=fmax(mb,db);}
  double am=rmax(ma,scratch),bm=rmax(mb,scratch);
  double md=rfree_minimum(C,R,groups,nodes,lists+(long long)slot*L,counts[slot],i,j,M,shift,scratch);
  bool port_bad=false;if(tid<BP&&allowed[BP*pair+tid]){double square=0.;
   for(int q=0;q<3;++q){double d=rfree_point(C,R,groups,nodes,j,bp[2*tid+1],q,M)+shift[q]-rfree_point(C,R,groups,nodes,i,bp[2*tid],q,M);square+=d*d;}
   port_bad=!(square>(6.+1.e-8)*(6.+1.e-8));}
  int capture_bad=__syncthreads_or(port_bad);
  int handoff_bad=__syncthreads_or(events&&rfree_internal_port_bad(C,R,groups,nodes,bp,freeports,a,b,pair,i,j,M,box,handoff));
  if(tid==0){bad|=!(sqrt(am)+sqrt(bm)<2.-1.e-8)||handoff_bad;
   if(!energy_mode){bad|=capture_bad||!(md>cutoff+1.e-8);bad|=isfinite(energies[pair])&&energies[pair]!=0.;}
   short_step|=events&&md<=8.5;}
  __syncthreads();if(bad)break;
 }
 if(tid==0){initial_ok[0]=!bad;clock_info[3]=fixed_h>0.?fixed_h:(short_step?1.e-5:.001);}
}
// Free-path predictions are uncommitted. One warp per cluster places the
// original sequential midpoint recurrence on different SMs, not a larger
// Brownian step. Independent certification decides whether it may be used.
extern "C" __global__ void predict_free_packet(
 const double* initialC,const double* initialR,const double* B,const double* noise,
 double* poses,double* clock_info,const int* initial_ok,int G,int K,double h0,double begin,double end,double output_at){
 int g=blockIdx.x;if(threadIdx.x||g>=G)return;
 if(!initial_ok[0]){if(g==0)for(int q=0;q<3;++q)clock_info[q]=0.;return;}
 h0=clock_info[3];
 double C[3],R[9],clock=begin;int buffer=0,completed=0;
 for(int q=0;q<3;++q)C[q]=initialC[3*g+q];for(int q=0;q<9;++q)R[q]=initialR[9*g+q];
 for(int step=0;step<=K;++step){
  for(int q=0;q<3;++q)poses[(long long)step*12*G+3*g+q]=C[q];
  for(int q=0;q<9;++q)poses[(long long)step*12*G+3*G+9*g+q]=R[q];
  if(step==K||clock>=end||clock>=output_at)break;
  double h=fmin(h0,fmax(0.,(end-clock)/1.e6));if(h<=0.)break;
  double ee[6],half[9],full[9],u[3],nextR[9];
  for(int q=0;q<6;++q){ee[q]=0.;for(int j=0;j<6;++j)ee[q]+=B[36*g+6*q+j]*noise[(step*G+g)*6+j];ee[q]*=sqrt(h);}
  exponential(.5*ee[3],.5*ee[4],.5*ee[5],half);exponential(ee[3],ee[4],ee[5],full);
  for(int q=0;q<3;++q)u[q]=half[3*q]*ee[0]+half[3*q+1]*ee[1]+half[3*q+2]*ee[2];
  for(int q=0;q<3;++q){
   C[q]=C[q]+R[3*q]*u[0]+R[3*q+1]*u[1]+R[3*q+2]*u[2];
   for(int b=0;b<3;++b)nextR[3*q+b]=R[3*q]*full[b]+R[3*q+1]*full[3+b]+R[3*q+2]*full[6+b];}
  for(int q=0;q<9;++q)R[q]=nextR[q];clock+=h*1.e6;++completed;buffer+=h>1.e-5;
 }
 if(g==0){clock_info[0]=completed;clock_info[1]=clock;clock_info[2]=buffer;}
}
extern "C" __global__ void verify_free_packet(
 const double* poses,const double* clock_info,const int* groups,const double* offsets,
 const double* orient,const double* initialc,const double* initialbr,const double* body_radius,
 const double* cluster_radius,const double* anchors,const double* envelopes,
 const double* local_boxes,const int* initial_ok,double* geometry,int* valid,int N,int G,double box,int events,int* geometry_valid){
 int step=blockIdx.x,tid=threadIdx.x,J=(int)clock_info[0];
 if(!initial_ok[0]){if(tid==0)valid[step]=geometry_valid[step]=0;return;}
 if(step>J){if(tid==0)valid[step]=geometry_valid[step]=1;return;}
 const double* C=poses+(long long)step*12*G;const double* R=C+3*G;
 bool escaped=false;double* geom=geometry+(long long)step*10*N;
 for(int i=tid;i<N;i+=RT){rfree_geometry(C,R,groups,offsets,orient,body_radius,local_boxes,initialc,initialbr,geom,i,step==0);
  escaped|=!rdomain_inside(geom+10*i,geom[10*i+3],anchors+3*i,envelopes[i],box);
  for(int q=0;q<9;++q)escaped|=!isfinite(R[9*groups[i]+q]);
 }
 int bad=__syncthreads_or(escaped);
 // The exact existing FPT gate must remain blocked BEFORE every proposal.
 // A failed/borderline witness prevents certifying its next proposal.
 bool witness=!events||step==J;
 if(!witness)for(int k=tid;k<G*G;k+=RT){int i=k/G,j=k%G;if(i!=j){double d2=0.;
  for(int q=0;q<3;++q){double d=C[3*i+q]-C[3*j+q];d-=box*nearbyint(d/box);d2+=d*d;}
  double rho=.5*(sqrt(d2)-cluster_radius[i]-cluster_radius[j]-7.);
  witness|=rho<110.-1.e-9;}}
 int protected_walk=__syncthreads_or(witness);
 if(tid==0){geometry_valid[step]=!bad;valid[step]=!bad&&protected_walk;}
}
extern "C" __global__ void verify_free_pairs(
 const double* geometry,const double* clock_info,const int* initial_ok,const int* pairs,const int* count,
 const int* slots,const int* counts,const int* lists,const double* refs,const double* energies,
 const double* poses,const int* groups,const double* nodes,
 const int* bp,const unsigned char* allowed,const unsigned char* freeports,
 int* zero_energy,int* valid,int* hit_flags,int N,int G,int M,int L,double box,double cutoff,double handoff,double fixed_h,int events,int energy_mode,
 const double* cached_nodes,int use_cache,int P,const int* energy_index,int record_zero){
 int step=blockIdx.x,tid=threadIdx.x,J=(int)clock_info[0];
 if(!initial_ok[0]||step>=J)return;
 const double* old=geometry+(long long)step*10*N;const double* next=old+10*N;
 const double* C=poses+(long long)step*12*G;const double* R=C+3*G;
 const double* nC=C+12*G;const double* nR=nC+3*G;
 __shared__ double scratch[RT],images[12];__shared__ int bad,short_step,need,hit,slot,current;
 if(energy_mode||record_zero)for(int v=tid;v<count[0];v+=RT)hit_flags[(long long)step*N*N+pairs[v]]=0;
 if(tid==0){bad=short_step=0;}__syncthreads();
 for(int v=0;v<count[0];++v){int pair=pairs[v],i=pair/N,j=pair%N;
  const double* a=old+10*i;const double* b=old+10*j;
  if(energy_mode){int port_bad=__syncthreads_or(events&&rfree_internal_port_bad(C,R,groups,nodes,bp,freeports,a,b,pair,i,j,M,box,handoff));
   if(tid==0)bad|=port_bad;__syncthreads();if(bad)break;}
  if(groups[i]==groups[j]){int port_bad=__syncthreads_or(events&&rfree_internal_port_bad(C,R,groups,nodes,bp,freeports,a,b,pair,i,j,M,box,handoff));
   if(tid==0)bad|=port_bad;__syncthreads();if(bad)break;continue;}
  const double* aa=next+10*i;const double* bb=next+10*j;double d2=rfree_d2(a,b,box);
  if(tid==0){slot=slots[pair];current=events&&(sqrt(d2)-a[3]-b[3]<=8.5)&&
    !((slot<0||counts[slot]==0)&&rfree_box_far(a,b,box,10.5));
  double da=0.,db=0.;for(int q=0;q<3;++q){double x=aa[q]-a[q],y=bb[q]-b[q];da+=x*x;db+=y*y;}
  double reach=fmax(a[3],aa[3]+sqrt(da))+fmax(b[3],bb[3]+sqrt(db))+fmax(6.,cutoff);
  reach+=rmargin(reach,box,a,b)+512.*2.2204460492503131e-16*reach;
  bool possible=d2<=reach*reach,far=true;hit=false;
  if(possible)for(int u=0;u<2;++u)for(int w=0;w<2;++w){const double* ca=u?aa:a;const double* cb=w?bb:b;
   double r=ca[3]+cb[3]+fmax(6.,cutoff);r+=rmargin(r,box,ca,cb);hit|=rfree_d2(ca,cb,box)<=r*r;
   far&=rfree_box_far(ca,cb,box,fmax(6.,cutoff)+1.e-8);}
  need=current||(hit&&!far);if(need&&slot<0)bad=1;
  if(hit&&far)atomicExch(zero_energy+pair,1);
  if(energy_mode||record_zero)hit_flags[(long long)step*N*N+pair]=hit?(far?1:2):0;
  }__syncthreads();int failed_pair=bad,check_nodes=need;__syncthreads();if(failed_pair)break;if(!check_nodes)continue;
  if(tid<12){int u=tid/6,w=(tid/3)%2,q=tid%3;images[tid]=-box*nearbyint(((w?bb:b)[q]-(u?aa:a)[q])/box);}__syncthreads();
  const double* ref=refs+(long long)slot*6*M;double ma[2]={0.,0.},mb[4]={0.,0.,0.,0.},movea=0.,moveb=0.;
  int work=use_cache?energy_index[pair]:0;
  const double* ca=use_cache?cached_nodes+((long long)step*P+work)*6*M:nullptr;
  const double* cb=ca?ca+3*M:nullptr;const double* na=ca?ca+(long long)P*6*M:nullptr;const double* nb=na?na+3*M:nullptr;
  for(int k=tid;k<M;k+=RT){double xa[2][3],xb[2][3];
   for(int q=0;q<3;++q){xa[0][q]=rfree_cached_point(C,R,groups,nodes,i,k,q,M,ca);xa[1][q]=rfree_cached_point(nC,nR,groups,nodes,i,k,q,M,na);
    xb[0][q]=rfree_cached_point(C,R,groups,nodes,j,k,q,M,cb);xb[1][q]=rfree_cached_point(nC,nR,groups,nodes,j,k,q,M,nb);}
   for(int u=0;u<2;++u){double square=0.;for(int q=0;q<3;++q){double d=xa[u][q]-ref[3*k+q];square+=d*d;}ma[u]=fmax(ma[u],square);}
   double sqmove=0.;for(int q=0;q<3;++q){double d=xa[1][q]-xa[0][q];sqmove+=d*d;}movea=fmax(movea,sqmove);
   for(int choice=0;choice<4;++choice){double square=0.,shiftmove=0.;for(int q=0;q<3;++q){
    double p=xb[choice%2][q]+images[3*choice+q];double d=p-ref[3*M+3*k+q];square+=d*d;
    double dd=p-xb[0][q]-images[q];shiftmove+=dd*dd;}
    mb[choice]=fmax(mb[choice],square);moveb=fmax(moveb,shiftmove);}
  }
  double am[2],bm[4];for(int u=0;u<2;++u)am[u]=sqrt(rmax(ma[u],scratch));
  for(int choice=0;choice<4;++choice)bm[choice]=sqrt(rmax(mb[choice],scratch));
  double da_move=sqrt(rmax(movea,scratch)),db_move=sqrt(rmax(moveb,scratch));
  double md=rfree_minimum(C,R,groups,nodes,lists+(long long)slot*L,counts[slot],i,j,M,images,scratch,ca,cb);
  bool port_bad=false;if(tid<BP&&allowed[BP*pair+tid])for(int choice=0;choice<4;++choice){double square=0.;
   const double* ac=choice/2?nC:C;const double* ar=choice/2?nR:R;
   const double* bc=choice%2?nC:C;const double* br=choice%2?nR:R;
   for(int q=0;q<3;++q){double d=rfree_point(bc,br,groups,nodes,j,bp[2*tid+1],q,M)+images[3*choice+q]-rfree_point(ac,ar,groups,nodes,i,bp[2*tid],q,M);square+=d*d;}
   port_bad|=!(square>(6.+1.e-8)*(6.+1.e-8));}
  int capture_bad=__syncthreads_or(port_bad);
  if(tid==0){for(int choice=0;choice<4;++choice)bad|=!(am[choice/2]+bm[choice]<2.-1.e-8);
   bool zero=!capture_bad&&(fmin(md,8.5)-da_move-db_move>cutoff+1.e-8);
   if(!energy_mode){bad|=!zero;if(hit)bad|=isfinite(energies[pair])&&energies[pair]!=0.;}
   if(hit&&zero&&!bad){atomicExch(zero_energy+pair,1);if(energy_mode||record_zero)hit_flags[(long long)step*N*N+pair]=1;}
   short_step|=current&&md<=8.5;}
  __syncthreads();if(bad)break;
 }
 if(tid==0){if(events&&fixed_h<=0.)bad|=clock_info[3]!=(short_step?1.e-5:.001);valid[step]&=!bad;}
}
extern "C" __global__ void free_packet_summary(
 const int* valid,const double* clock_info,double* summary,int K,const int* mh_info,int energy_mode,double begin,double end,
 const int* geometry_valid,int free_prefix){
 if(threadIdx.x)return;
 if(energy_mode||free_prefix){int J=0,buffer=0;double clock=begin;
  if(energy_mode)J=mh_info[0];
  else{int count=(int)clock_info[0];for(;J<count;++J)if(!valid[J]||!geometry_valid[J+1])break;}
  if(J>0&&J==(int)clock_info[0]){summary[0]=2.;for(int q=0;q<3;++q)summary[1+q]=clock_info[q];return;}
  for(int step=0;step<J;++step){double h=fmin(clock_info[3],fmax(0.,(end-clock)/1.e6));clock+=h*1.e6;buffer+=h>1.e-5;}
  summary[0]=J>0;summary[1]=J;summary[2]=clock;summary[3]=buffer;
 }else{int ok=1;for(int k=0;k<=K;++k)ok&=valid[k];
  summary[0]=ok;for(int q=0;q<3;++q)summary[1+q]=clock_info[q];}
}
// Each block evaluates exactly one pair/old-trial choice, retaining the
// original 256-thread strided list and FP64 reduction order of rpair.
extern "C" __global__ void speculative_pair_energies(
 const double* poses,const double* geometry,const double* clock_info,const int* initial_ok,
 const int* valid,const int* hit_flags,const int* pairs,const int* slots,const int* counts,
 const int* lists,const int* groups,const double* nodes,const int* port_index,
 const int* bp,const unsigned char* all_allowed,const double* bind,const double* p,
 double* output,int N,int G,int M,int L,int P,double box,const double* cached_nodes,int use_cache,int reuse_endpoints){
 int step=blockIdx.x,v=blockIdx.y/4,choice=blockIdx.y%4,tid=threadIdx.x;
 int at=(step*P+v)*4+choice,J=(int)clock_info[0];
 if(!initial_ok[0]||step>=J||!valid[step]){if(tid==0)output[at]=RNAN;return;}
 // With unchanged lists/ports and an all-accepted prefix, old/old(step)
 // is exactly trial/trial(step-1): same pose, image and reduction order.
 // Keep an explicit NaN here so an accidental read cannot pass silently.
 if(reuse_endpoints&&choice==0&&step>0){if(tid==0)output[at]=RNAN;return;}
 int pair=pairs[v],flag=hit_flags[(long long)step*N*N+pair];
 if(flag<2){if(tid==0)output[at]=0.;return;}
 int i=pair/N,j=pair%N,slot=slots[pair];
 if(slot<0){if(tid==0)output[at]=RNAN;return;}
 const double* old=poses+(long long)step*12*G;const double* next=old+12*G;
 const double* ac=choice/2?next:old;const double* ar=ac+3*G;
 const double* bc=choice%2?next:old;const double* br=bc+3*G;
 const double* ca=use_cache?cached_nodes+((long long)(step+choice/2)*P+v)*6*M:nullptr;
 const double* cb=use_cache?cached_nodes+((long long)(step+choice%2)*P+v)*6*M+3*M:nullptr;
 const double* ga=geometry+((long long)step+choice/2)*10*N+10*i;
 const double* gb=geometry+((long long)step+choice%2)*10*N+10*j;
 double image[3],shift[3],d2=0.;for(int q=0;q<3;++q){image[q]=box*nearbyint((gb[q]-ga[q])/box);shift[q]=-image[q];
  double d=gb[q]+shift[q]-ga[q];d2+=d*d;}
 double reach=ga[3]+gb[3]+6.;reach+=rmargin(reach,box,ga,gb);
 if(d2>reach*reach){if(tid==0)output[at]=0.;return;}
 const unsigned char* allowed=all_allowed+BP*pair;const int* list=lists+(long long)slot*L;
 double value=0.;
 for(int k=tid;k<counts[slot];k+=RT){int item=list[k],u=item/M,vv=item%M;double square=0.;
  for(int q=0;q<3;++q){double xa=rfree_cached_point(ac,ar,groups,nodes,i,u,q,M,ca),xb=rfree_cached_point(bc,br,groups,nodes,j,vv,q,M,cb);
   double d=xb-image[q]-xa;square+=d*d;}
  double d=sqrt(square);
  if(d<=p[0]){int b=port_index[u];bool excluded=b>=0&&allowed[b]&&vv==bp[2*b+1];
   if(b==-2)for(int k=0;k<BP;++k)if(allowed[k]&&u==bp[2*k]&&vv==bp[2*k+1])excluded=true;
   if(!excluded){double r=fmax(d,p[1]);value+=(p[2]*exp(-p[3]*r)/r-p[4]+p[5]*fmax(p[1]-d,0.))/p[6];}}
 }
 if(tid<BP&&allowed[tid]){double square=0.;for(int q=0;q<3;++q){
   double xa=rfree_cached_point(ac,ar,groups,nodes,i,bp[2*tid],q,M,ca),xb=rfree_cached_point(bc,br,groups,nodes,j,bp[2*tid+1],q,M,cb);
   double d=xb-image[q]-xa;square+=d*d;}
  double d=sqrt(square);const double* b=bind+4*(tid%HP);
  value-=log1p(p[7]*exp(-.5*(d-b[0])*(d-b[0]))*rswitch(d,4.,6.));
  double e=exp(-b[3]*(d-b[1]));value+=b[2]*(e*e-2.*e)*rswitch(d,1.,2.);}
 __shared__ double scratch[RT];double result=rsum(value,scratch);if(tid==0)output[at]=result;
}
extern "C" __global__ void verify_speculative_mh(
 const double* values,const double* initial_energy,const int* hit_flags,const int* pairs,
 const int* groups,const double* keys,const double* logu,const int* valid,
 const double* clock_info,double* cache_history,int* dirty_history,int* info,int N,int G,int K,int P,const int* geometry_valid,int reuse_endpoints){
 int tid=threadIdx.x;__shared__ int bad,permutation[RG],processed[RG],interacting[RG];
 if(tid==0){bad=0;info[0]=0;info[1]=info[2]=-1;info[3]=1;}
 for(int v=tid;v<P;v+=RT){cache_history[v]=initial_energy[pairs[v]];dirty_history[v]=0;}__syncthreads();
 int J=(int)clock_info[0];
 for(int step=0;step<J;++step){
  // A failed later prediction must not discard earlier verified sweeps.
  // Certify this sweep's checks and its trial geometry, not the FOLLOWING
  // sweep's timestep/reference/event conditions. Those get their own gate.
  if(tid==0){bad=!valid[step]||!geometry_valid[step+1];if(bad){info[1]=step;info[3]=1;}}
  __syncthreads();if(bad)return;
  double* cache=cache_history+(long long)(step+1)*P;
  int* dirty=dirty_history+(long long)(step+1)*P;
  for(int v=tid;v<P;v+=RT){cache[v]=cache[v-P];dirty[v]=dirty[v-P];}
  if(tid<G){int rank=0;double key=keys[step*G+tid];
   for(int g=0;g<G;++g)rank+=keys[step*G+g]<key||(keys[step*G+g]==key&&g<tid);
   permutation[rank]=tid;processed[tid]=interacting[tid]=0;}
  __syncthreads();
  if(tid==0){
   for(int v=0;v<P;++v){int pair=pairs[v],flag=hit_flags[(long long)step*N*N+pair];
    if(flag==1){cache[v]=0.;dirty[v]=1;}
    else if(flag==2){interacting[groups[pair/N]]=interacting[groups[pair%N]]=1;
     double exact=values[((reuse_endpoints&&step>0?(step-1):step)*P+v)*4+(reuse_endpoints&&step>0?3:0)];
     if(!isfinite(exact)){bad=1;info[3]=4;break;}
     if(isnan(cache[v]))cache[v]=exact;
     else if(__double_as_longlong(cache[v])!=__double_as_longlong(exact)){bad=1;info[3]=2;break;}}
   }
   for(int position=0;position<G&&!bad;++position){int moved=permutation[position];
    if(!interacting[moved]){processed[moved]=1;continue;}double oldtotal=0.,newtotal=0.;
    for(int v=0;v<P;++v){int pair=pairs[v];if(hit_flags[(long long)step*N*N+pair]!=2)continue;
     int i=groups[pair/N],j=groups[pair%N];if(i!=moved&&j!=moved)continue;
     int a=processed[i]||(i==moved),b=processed[j]||(j==moved);
     oldtotal+=cache[v];newtotal+=values[(step*P+v)*4+2*a+b];}
    double du=newtotal-oldtotal;
    if(!isfinite(du)||!(du<=0.||logu[step*G+moved]<-du)){bad=1;info[1]=step;info[2]=moved;info[3]=3;break;}
    processed[moved]=1;
    for(int v=0;v<P;++v){int pair=pairs[v];if(hit_flags[(long long)step*N*N+pair]!=2)continue;
     int i=groups[pair/N],j=groups[pair%N];if(i==moved||j==moved){cache[v]=values[(step*P+v)*4+2*processed[i]+processed[j]];dirty[v]=1;}}
   }
   if(bad&&info[1]<0)info[1]=step;
   if(!bad)info[0]=step+1;
  }__syncthreads();if(bad)return;
 }
 if(tid==0)info[3]=0;
}
extern "C" __global__ void commit_speculative_energies(
 const int* pairs,const double* cache,const int* dirty,double* energies,int P){
 int v=blockIdx.x*blockDim.x+threadIdx.x;if(v<P&&dirty[v])energies[pairs[v]]=cache[v];
}
extern "C" __global__ void commit_zero_prefix_energies(
 const int* hit_flags,double* energies,int N,int J,const int* pairs,const int* count){
 int v=blockIdx.x*blockDim.x+threadIdx.x;if(v>=count[0])return;int pair=pairs[v];
 bool changed=false;for(int step=0;step<J;++step)changed|=hit_flags[(long long)step*N*N+pair]==1;
 if(changed)energies[pair]=0.;
}
extern "C" __global__ void commit_free_packet(
 const double* poses,const int* groups,const double* offsets,const double* orient,
 double* C,double* R,double* c,double* br,double* energies,const int* zero_energy,int N,int G,int J,int write_zero){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(write_zero)for(int k=i;k<N*N;k+=gridDim.x*blockDim.x)if(zero_energy[k])energies[k]=0.;
 const double* pc=poses+(long long)J*12*G;const double* pr=pc+3*G;
 if(i<G){for(int q=0;q<3;++q)C[3*i+q]=pc[3*i+q];for(int q=0;q<9;++q)R[9*i+q]=pr[9*i+q];}
 if(i>=N)return;int g=groups[i];const double* rr=pr+9*g;const double* o=offsets+3*i;const double* t=orient+9*i;
 for(int q=0;q<3;++q){c[3*i+q]=pc[3*g+q]+rr[3*q]*o[0]+rr[3*q+1]*o[1]+rr[3*q+2]*o[2];
  for(int b=0;b<3;++b)br[9*i+3*q+b]=rr[3*q]*t[b]+rr[3*q+1]*t[3+b]+rr[3*q+2]*t[6+b];}
}
'''


class ResidentClusterMC:
    """Reusable packet state for up to 128 heterogeneous bodies/MC clusters.

    Reasons: 0 packet complete, 1 handoff, 2 FPT opportunity, 3 physical
    end, 4 capacity retry, 5 output time, 6 neighbor rebuild, 7 handoff
    boundary requiring the original reduction. Reasons 4/6 are internal.
    Geometry and energy kernels run on the world stream shared with Torch.
    """
    def __init__(self, world, pose_cuda, *, geometry_bounds=True, fpt_witness=True,
                 displacement_bounds=True, trial_cells=None, verlet_guard=None,
                 packet_domains=None, domain_padding_nm=8.,free_packets=None,energy_packets=None,
                 energy_node_cache=True,energy_node_cache_max_bytes=256*1024*1024,free_prefix_packets=None,
                 energy_endpoint_reuse=None):
        self.w = world
        self.pose_cuda = pose_cuda
        if not 2<=world.n<=128:
            raise ValueError('Resident cluster MC requires 2..128 bodies')
        # Preserve the existing compiled layout for <=64 bodies. The four
        # RG-sized shared arrays need a larger bound for the 94-body cohort;
        # pair workspaces already use the actual dynamic body count.
        self.body_capacity=64 if world.n<=64 else 128
        h=getattr(world,'port_size',6)
        self.geometry_bounds = bool(geometry_bounds)
        self.fpt_witness = bool(fpt_witness)
        self.displacement_bounds = bool(displacement_bounds)
        self.trial_cells = bool(world.model.n_node>=4096 if trial_cells is None else trial_cells)
        self.verlet_guard = bool(world.model.n_node>=4096 if verlet_guard is None else verlet_guard)
        self.packet_domains = bool(world.n>=16 if packet_domains is None else packet_domains)
        self.free_packets = bool(world.n>=16 if free_packets is None else free_packets)
        self.energy_packets=bool(world.n>=16 if energy_packets is None else energy_packets)
        self.energy_node_cache=bool(energy_node_cache)
        self.energy_endpoint_reuse=bool(world.n>=16 if energy_endpoint_reuse is None else energy_endpoint_reuse)
        self.free_prefix_packets=bool(world.n>=16 if free_prefix_packets is None else free_prefix_packets)
        self.energy_node_cache_max_bytes=int(energy_node_cache_max_bytes)
        if self.energy_node_cache_max_bytes<0:raise ValueError('Energy node cache budget must be nonnegative')
        self.domain_padding_nm = float(domain_padding_nm)
        if not math.isfinite(self.domain_padding_nm) or self.domain_padding_nm<0.:
            raise ValueError('Packet domain padding must be finite and nonnegative')
        code=(f'#define HP {h}\n#define BP {2*h}\n#define USE_GEOMETRY_BOUNDS {int(self.geometry_bounds)}\n'
              +f'#define USE_FPT_WITNESS {int(self.fpt_witness)}\n'
              +f'#define USE_DISPLACEMENT_BOUNDS {int(self.displacement_bounds)}\n'
              +f'#define USE_TRIAL_CELLS {int(self.trial_cells)}\n'
              +f'#define USE_VERLET_GUARD {int(self.verlet_guard)}\n'
              +f'#define USE_PACKET_DOMAINS {int(self.packet_domains)}\n'
              +CUDA.replace('#define RG 64',f'#define RG {self.body_capacity}'))
        self.module = cp.RawModule(code=pose_cuda+code, options=('--std=c++11', '--fmad=false'))
        self.kernel = self.module.get_function('cluster_packet')
        self.prepare_domains = self.module.get_function('prepare_packet_domains')
        self.has_cached_energy = self.module.get_function('packet_has_cached_energy')
        self.shared_memory_bytes=int(self.kernel.attributes['shared_size_bytes'])
        shared_limit=int(cp.cuda.runtime.getDeviceProperties(world.device)['sharedMemPerBlock'])
        if self.shared_memory_bytes>shared_limit:
            raise ValueError(f'Resident cluster MC needs {self.shared_memory_bytes} shared bytes; device allows {shared_limit}')
        self.signature = None
        self.counters = dict(packets=0, sweeps=0, capacity_retries=0, list_rebuilds=0, layout_rebuilds=0)
        self.neighbor_builder = PreallocatedNeighborBuilder(self)

    def layout(self):
        w = self.w
        inactive = [cl for cl in w.clusters.values() if not any(i in w.active for i in cl.members)]
        if not inactive:return False
        if not hasattr(w, '_batched_mc'):w._batched_mc = BatchedRigidMC(w, self.pose_cuda)
        engine = w._batched_mc
        engine.layout(inactive)
        if w.n>self.body_capacity or engine.g>self.body_capacity:
            raise ValueError(f'Resident cluster MC exceeds its {self.body_capacity}-body/cluster workspace')
        if self.signature == engine.signature:return True
        self.engine = engine
        n, m = w.n, w.model.n_node
        self.group = engine.groups
        starts, members = [0], []
        for cl in inactive:members.extend(cl.members);starts.append(len(members))
        self.starts, self.members = cp.asarray(starts, dtype=cp.int32), cp.asarray(members, dtype=cp.int32)
        self.cluster_radius = cp.asarray([cl.radius for cl in inactive])
        allowed = np.zeros((n, n, len(w.energy.pairs)), dtype=np.uint8)
        free = np.zeros_like(allowed)
        for i in range(n):
            for j in range(i+1,n):
                allowed[i,j,w.energy.allowed(i,j)] = 1
                for port, _, _ in w.eligible_ports(i,j):free[i,j,port*getattr(w,"port_size",6):(port+1)*getattr(w,"port_size",6)] = 1
        self.allowed, self.free = cp.asarray(allowed), cp.asarray(free)
        self.bp = w.energy.pairs.astype(cp.int32)
        # Validated L/R topology has at most one candidate per source node.
        # Keep an explicit fallback for custom diagnostic worlds with repeats.
        port_index=np.full(m,-1,dtype=np.int32)
        for b,(u,_) in enumerate(cp.asnumpy(self.bp)):
            port_index[u]=b if port_index[u]==-1 else -2
        self.port_index=cp.asarray(port_index)
        self.bind = cp.stack((w.energy.rest,w.energy.dock_rest,w.energy.depth,w.energy.alpha),axis=1)
        self.params = cp.asarray([w.energy.cutoff,w.energy.rmin,w.energy.prefactor,w.energy.kappa,
                                  w.energy.shift,w.energy.cap,.013806504*300.,math.expm1(8.),
                                  w.mc_diffusion_bound() if hasattr(w,"mc_diffusion_bound") else 154.4038628574113])
        self.slots = cp.full((n,n),-1,dtype=cp.int32)
        self.used = cp.zeros(1,dtype=cp.int32)
        self.energies = cp.full((n,n),cp.nan,dtype=cp.float64)
        self.proposed = cp.empty_like(self.energies)
        self.lower = cp.empty_like(self.energies)
        self.candidates = cp.empty(n*n,dtype=cp.int32)
        self.backup = cp.empty(12*engine.g,dtype=cp.float64)
        self.trialC,self.trialR=cp.empty_like(engine.C),cp.empty_like(engine.R)
        self.pairflags=cp.empty((n,n),dtype=cp.int32)
        self.tc,self.tr = cp.empty_like(w.c),cp.empty_like(w.R)
        self.tx = cp.empty_like(w.xyz)
        self.bounds,self.tb = cp.empty(n),cp.empty(n)
        lo,hi=engine.nodes.min(axis=1),engine.nodes.max(axis=1)
        self.local_boxes=cp.ascontiguousarray(cp.concatenate(((lo+hi)*.5,(hi-lo)*.5),axis=1))
        self.boxes,self.trial_boxes=cp.empty((n,6)),cp.empty((n,6))
        self.swept_bounds=cp.empty(n)
        self.result = cp.empty(25)
        self.domain_anchors=cp.empty_like(w.c)
        self.domain_envelopes=cp.empty(n)
        self.domain_mask=cp.empty(n*n,dtype=cp.int32)
        self.domain_pairs=cp.empty(n*n,dtype=cp.int32)
        self.domain_count=cp.zeros(1,dtype=cp.int32)
        self.cached_energy_flag=cp.empty(1,dtype=cp.int32)
        self.screen_flags=cp.empty(n*n,dtype=cp.int32)
        # Omitted coarse gaps must also saturate the original adaptive dt.
        # Their exact minimum is restored at externally visible endpoints.
        self.domain_support=max(8.5,6.,float(w.energy.cutoff),
            6.+math.sqrt(.4*float(self.params[8].get())))+1.e-8
        self.trial_hash_size=(1 << (4*m-1).bit_length()) if self.trial_cells and 1<=m<=16384 else 0
        self.trial_bitmap_words=((m*m+255)//256+31)//32 if self.trial_hash_size else 0
        self.trial_hash_heads=cp.empty(max(1,self.trial_hash_size),dtype=cp.int32)
        self.trial_hash_ends=cp.empty_like(self.trial_hash_heads)
        self.trial_hash_next=cp.empty(m if self.trial_hash_size else 1,dtype=cp.int32)
        self.trial_hash_cells=cp.empty((m,3) if self.trial_hash_size else (1,),dtype=cp.int32)
        self.trial_bitmap=cp.empty((self.trial_bitmap_words,256) if self.trial_hash_size else (1,),dtype=cp.uint32)
        self.request=cp.zeros(3,dtype=cp.int32)
        self.list_stride=min(m*m, max(4096,m*64))
        self.allocate(max(1,min(16,n*(n-1)//2)), preserve=False)
        self.signature = engine.signature
        self.counters['layout_rebuilds'] += 1
        return True

    def invalidate(self):
        """External FPT/FMBD/pose updates leave geometry-valid lists reusable."""
        if hasattr(self,'energies'):self.energies.fill(cp.nan)

    def allocate(self, capacity, preserve=True):
        m = self.w.model.n_node
        counts = cp.empty(capacity,dtype=cp.int32)
        lists = cp.empty((capacity,self.list_stride),dtype=cp.int32)
        refs = cp.empty((capacity,6*m),dtype=cp.float64)
        if preserve and hasattr(self,'lists') and self.signature is not None:
            counts[:self.capacity] = self.counts
            lists[:self.capacity,:self.lists.shape[1]] = self.lists
            refs[:self.capacity] = self.refs
        self.counts,self.lists,self.refs = counts,lists,refs
        # Certificates are reset by each launch, so no stale reference state
        # is preserved across capacity growth or external neighbor rebuilds.
        self.guard_meta=cp.empty((capacity,32),dtype=cp.float64)
        self.guard_valid=cp.empty(capacity,dtype=cp.int32)
        self.capacity = capacity

    def resize_lists(self, required):
        required=int(required)
        if required<=self.list_stride:return
        self.list_stride=min(self.w.model.n_node**2,max(required,self.list_stride*2))
        self.allocate(self.capacity)
        self.counters['list_capacity_retries']=self.counters.get('list_capacity_retries',0)+1

    def run_tape(self, noise, keys, uniform, *, end_ps=math.inf, output_at=math.inf,
                 fixed_h=0., events=True, trace=False):
        options=dict(end_ps=end_ps,output_at=output_at,fixed_h=fixed_h,events=events,trace=trace)
        if not (self.energy_packets or self.free_prefix_packets) or self.w.active:
            return self._run_tape_piece(noise,keys,uniform,**options)
        # Consume one supplied tape without recursive prediction calls or any
        # RNG redraw. The owner alone advances the externally visible clock.
        w=self.w;begin=w.t_ps;K=len(noise);at=0;parts=[]
        try:
            while True:
                out=self._run_tape_piece(noise[at:],keys[at:],uniform[at:],**options)
                if out['steps'] or out['reason'] or not K:parts.append(out)
                at+=out['steps'];w.t_ps=out['time_ps']
                if out['reason'] or at>=K:break
                if not (out.get('energy_prefix_stop') or out.get('free_prefix_stop')):
                    raise RuntimeError('Incomplete resident packet without a recovery boundary')
                recovery_kind='free' if out.get('free_prefix_stop') else 'energy'
                # Replay only the first unverified sweep (including a real
                # rejection/reference rebuild) before predicting its suffix.
                out=self._run_tape_piece(noise[at:at+1],keys[at:at+1],uniform[at:at+1],
                    _use_prediction=False,**options)
                parts.append(out);at+=out['steps'];w.t_ps=out['time_ps']
                counter=recovery_kind+'_recovery_sweeps'
                self.counters[counter]=self.counters.get(counter,0)+out['steps']
                if out['reason'] or at>=K:break
                if not out['steps']:raise RuntimeError('Resident recovery made no progress')
        finally:
            w.t_ps=begin
        if len(parts)==1:return parts[0]
        result=dict(parts[-1])
        for key in ('steps','attempts','accepted','buffer','trial_cell_rebuilds','trial_dense_rebuilds',
                    'trial_list_rebuilds','verlet_guard_skips','verlet_full_checks',
                    'domain_sparse_screens','domain_fallbacks','free_packet_steps','energy_packet_steps'):
            result[key]=sum(part.get(key,0) for part in parts)
        result['stage_cycles']=np.sum([part.get('stage_cycles',[0.]*4) for part in parts],axis=0).tolist()
        result['stage_cycles_scope']='sequential kernels only; excludes all prediction/energy/verification/commit kernels'
        result['speculative_energy_packet']=any(part.get('speculative_energy_packet',False) for part in parts)
        result['energy_prefix_stop']=False
        result['free_prefix_stop']=False
        if trace:
            result['trace']=cp.concatenate([parts[0]['trace']]+[part['trace'][1:] for part in parts[1:]],axis=0)
        return result

    def _run_tape_piece(self, noise, keys, uniform, *, end_ps=math.inf, output_at=math.inf,
                 fixed_h=0., events=True, trace=False,_use_prediction=True):
        if not self.layout():return dict(reason=0,steps=0,time_ps=self.w.t_ps,attempts=0,accepted=0,buffer=0)
        w,e = self.w,self.engine
        n,m,g = w.n,w.model.n_node,e.g
        K = len(noise)
        noise=cp.ascontiguousarray(noise,dtype=cp.float64)
        keys=cp.ascontiguousarray(keys,dtype=cp.float64)
        logu=cp.ascontiguousarray(cp.log(cp.maximum(uniform,1.e-300)))
        if noise.shape!=(K,g,6) or keys.shape!=(K,g) or logu.shape!=(K,g):raise ValueError('Unexpected resident noise tape')
        traces=cp.empty((K+1,12*g) if trace else (1,),dtype=cp.float64)
        if w.active:self.energies.fill(cp.nan)
        if events and w.active:raise ValueError('Event packets require the pure-MC state')
        if not events and fixed_h<=0.:raise ValueError('A fixed MC interval is required without event screening')
        domains_ready=False
        if (_use_prediction and self.free_packets and self.packet_domains and self.geometry_bounds and
                not w.active and K>=(4 if self.energy_packets else 16) and
                (fixed_h>0. or float(self.params[8].get())<=15.625)):
            self._prepare_packet_domains()
            domains_ready=True
            self.counters['free_packet_screens']=self.counters.get('free_packet_screens',0)+1
            skip_free=False
            if self.energy_packets:
                self.has_cached_energy((1,),(256,),(
                    self.domain_pairs,self.domain_count,self.energies,self.cached_energy_flag))
                skip_free=bool(self.cached_energy_flag.get()[0])
            if not skip_free and K>=16:
                if not hasattr(self,'_free_packet'):
                    from .free_mc import CertifiedFreeMC
                    self._free_packet=CertifiedFreeMC(self)
                out=self._free_packet.try_run(noise,keys,uniform,end_ps=end_ps,
                    output_at=output_at,fixed_h=fixed_h,events=events,trace=trace)
                if out is not None:return out
            if self.energy_packets and skip_free:
                if not hasattr(self,'_energy_packet'):
                    from .free_mc import CertifiedFreeMC
                    self._energy_packet=CertifiedFreeMC(self,energy=True)
                out=self._energy_packet.try_run(noise,keys,uniform,logu=logu,end_ps=end_ps,
                    output_at=output_at,fixed_h=fixed_h,events=events,trace=trace)
                if out is not None:return out
        total=dict(reason=0,steps=0,time_ps=w.t_ps,attempts=0,accepted=0,buffer=0,
                   trial_cell_rebuilds=0,trial_dense_rebuilds=0,trial_list_rebuilds=0,
                   verlet_guard_skips=0,verlet_full_checks=0,
                   domain_sparse_screens=0,domain_fallbacks=0)
        while True:
            used_steps=total['steps']
            if self.packet_domains and not domains_ready:self._prepare_packet_domains()
            domains_ready=False
            self.kernel((1,),(256,),(
                e.C,e.R,e.B,self.group,self.starts,self.members,e.nodes,e.offsets,e.orientations,w.body_radii,
                self.cluster_radius,w.c,w.R,w.xyz,self.tc,self.tr,self.tx,self.bounds,self.tb,self.bp,self.allowed,
                self.free,self.bind,self.params,self.slots,self.counts,self.lists,self.refs,self.used,self.request,
                self.energies,self.proposed,self.lower,self.candidates,self.backup,self.trialC,self.trialR,self.pairflags,
                noise[used_steps:],keys[used_steps:],logu[used_steps:],np.int32(K-used_steps),np.int32(n),
                np.int32(m),np.int32(g),np.int32(self.capacity),np.int32(self.list_stride),np.float64(w.box),np.float64(total['time_ps']),
                np.float64(end_ps),np.float64(output_at),np.float64(w.cfg['handoff_nm']),np.float64(fixed_h),
                np.int32(events),self.result,traces[used_steps:] if trace else traces,np.int32(trace),
                self.local_boxes,self.boxes,self.trial_boxes,self.port_index,self.swept_bounds,
                np.int32(self.trial_hash_size),np.int32(self.trial_bitmap_words),
                self.trial_hash_heads,self.trial_hash_ends,self.trial_hash_next,self.trial_hash_cells,self.trial_bitmap,
                self.guard_meta,self.guard_valid,self.domain_anchors,self.domain_envelopes,
                self.domain_mask,self.domain_pairs,self.domain_count,self.screen_flags))
            out=cp.asnumpy(self.result)
            total['reason']=int(out[0]);total['steps']+=int(out[1]);total['time_ps']=float(out[2])
            total['attempts']+=int(out[3]);total['accepted']+=int(out[4]);total['buffer']+=int(out[5])
            total['stage_cycles']=out[11:15].tolist()
            total['trial_cell_rebuilds']+=int(out[18]);total['trial_dense_rebuilds']+=int(out[19])
            total['trial_list_rebuilds']+=int(out[18]+out[19])
            total['verlet_guard_skips']+=int(out[20]);total['verlet_full_checks']+=int(out[21])
            total['domain_sparse_screens']+=int(out[22]);total['domain_fallbacks']+=int(out[23])
            total['domain_candidate_pairs']=int(out[24])
            total['gap']=float(out[6]);total['minimum_binding']=float(out[7]);total['protection_radius']=float(out[8])
            if total['reason']==8:
                self.resize_lists(int(out[15]));continue
            if total['reason']==6:
                i,j,slot=map(int,out[15:18])
                # Dense neighbor discovery uses all SMs between packets. The
                # incomplete sweep was rolled back and reuses its noise row.
                self.neighbor_builder.rebuild(i,j,slot)
                self.counters['list_rebuilds']+=1
                continue
            if total['reason']!=4:break
            maximum=n*(n-1)//2
            if self.capacity>=maximum:raise RuntimeError('Resident pair capacity exhausted')
            self.allocate(min(maximum,self.capacity*2));self.counters['capacity_retries']+=1
        # Materialize all accepted rigid poses in a separate, multi-block launch.
        e.trial_nodes(((n*m+127)//128,),(128,),
            (e.C,e.R,e.groups,e.nodes,w.xyz,w.xyz,np.int32(n),np.int32(m)))
        e.current_energy.clear()
        self.counters['packets']+=1;self.counters['sweeps']+=total['steps']
        for key in ('trial_cell_rebuilds','trial_dense_rebuilds','verlet_guard_skips','verlet_full_checks',
                    'domain_sparse_screens','domain_fallbacks'):
            self.counters[key]=self.counters.get(key,0)+total[key]
        if trace:total['trace']=traces[:total['steps']+1]
        return total

    def _prepare_packet_domains(self):
        w=self.w
        self.prepare_domains((1,),(256,),(
            w.c,w.R,w.body_radii,np.int32(w.n),np.float64(w.box),
            np.float64(self.domain_support),np.float64(self.domain_padding_nm),
            self.domain_anchors,self.domain_envelopes,self.domain_mask,
            self.domain_pairs,self.domain_count))

    def advance(self, *, steps=64, end_ps=math.inf, output_at=math.inf, fixed_h=0., events=True):
        if not 1<=steps<=256:raise ValueError('MC packet steps must be in [1, 256]')
        if not self.layout():return dict(reason=0,steps=0,time_ps=self.w.t_ps,attempts=0,accepted=0,buffer=0)
        g=self.engine.g
        noise=self.w.rng.standard_normal((steps,g,6),dtype=cp.float64)
        keys=self.w.rng.random_sample((steps,g),dtype=cp.float64)
        uniform=self.w.rng.random_sample((steps,g),dtype=cp.float64)
        return self.run_tape(noise,keys,uniform,end_ps=end_ps,output_at=output_at,fixed_h=fixed_h,events=events)
