"""Float64 force-only helpers for the optional PySNUPI constitutive backend.

No CUDA package is imported here. Beam forces themselves use PySNUPI's
unmodified force-only kernel; these helpers only batch geometry, SS rigidity,
fixed-pair Soft-DH, and the SO(3) cotangent pullback.
"""

CUDA_SOURCE = r'''
extern "C" __global__ void fmbd_positions(
    const double* reference, const double* displacement, int n, int count,
    double* positions) {
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=3*count)return;
    int node=item/3,axis=item%3;
    positions[item]=reference[3*(node%n)+axis]+displacement[6*node+axis];
}

extern "C" __global__ void fmbd_endpoint_triads(
    const double* displacement, const long long* connectivity,
    const double* reference, int elements, int count, double* endpoint) {
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=2*count)return;
    int element=item/2,end=item%2;
    long long node=connectivity[2*element+end];
    double x=displacement[6*node+3],y=displacement[6*node+4],z=displacement[6*node+5];
    // Identical quaternion-first rotation formula to PySNUPI gpu.geometry.
    double angle=sqrt(x*x+y*y+z*z),a2=angle*angle;
    double scale=angle<=1.e-3 ? .5-a2/48.+a2*a2/3840. : sin(.5*angle)/angle;
    double qx=x*scale,qy=y*scale,qz=z*scale,qw=cos(.5*angle);
    double r[9];
    r[0]=qx*qx-qy*qy-qz*qz+qw*qw;r[1]=2.*(qx*qy-qz*qw);r[2]=2.*(qx*qz+qy*qw);
    r[3]=2.*(qx*qy+qz*qw);r[4]=-qx*qx+qy*qy-qz*qz+qw*qw;r[5]=2.*(qy*qz-qx*qw);
    r[6]=2.*(qx*qz-qy*qw);r[7]=2.*(qy*qz+qx*qw);r[8]=-qx*qx-qy*qy+qz*qz+qw*qw;
    const double* base=reference+18*(element%elements)+9*end;
    double* out=endpoint+9*item;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        double value=0.;for(int k=0;k<3;k++)value+=r[3*i+k]*base[3*k+j];
        out[3*i+j]=value;
    }
}

extern "C" __global__ void fmbd_ss_rigidity(
    const double* positions, const long long* connectivity,
    const long long* indices, const double* parameters,
    int elements, int ss_count, int count, double* properties, int* error) {
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    if(item>=count)return;
    int local=item%ss_count,body=item/ss_count;
    long long element=body*elements+indices[local];
    long long i=connectivity[2*element],j=connectivity[2*element+1];
    double dx=positions[3*j]-positions[3*i];
    double dy=positions[3*j+1]-positions[3*i+1];
    double dz=positions[3*j+2]-positions[3*i+2];
    double length=sqrt(dx*dx+dy*dy+dz*dz);
    if(!(length>0.)||!isfinite(length)){atomicOr(error,1);return;}
    const double* p=parameters+4*local;
    double argument=p[3]*(1.-length/p[0]);
    double tail=exp(-fabs(argument)),denominator=1.+tail;
    double low_fraction=argument>=0.?1./denominator:tail/denominator;
    double high_fraction=argument>=0.?tail/denominator:1./denominator;
    properties[30*element+12]=p[1]*low_fraction+p[2]*high_fraction;
}

extern "C" __global__ void fmbd_soft_dh_pairs(
    const double* positions,const long long* pairs,int count,
    double strength,double debye,double switch_on,double cutoff,double core,
    int zero_interaction,int* error,double* gradient) {
    int pair=blockIdx.x*blockDim.x+threadIdx.x;
    if(pair>=count)return;
    double* out=gradient+3*pair;out[0]=out[1]=out[2]=0.;
    if(zero_interaction)return;
    long long i=pairs[2*pair],j=pairs[2*pair+1];
    double dx=positions[3*j]-positions[3*i];
    double dy=positions[3*j+1]-positions[3*i+1];
    double dz=positions[3*j+2]-positions[3*i+2];
    double distance=sqrt(dx*dx+dy*dy+dz*dz);
    if(!(distance>0.)||!isfinite(distance)){atomicOr(error,16);return;}
    if(!(distance<cutoff))return;
    double effective=sqrt(distance*distance+core*core);
    double first=-strength*exp(-effective/debye)*
        (1./(debye*effective)+1./(effective*effective))*(distance/effective);
    if(distance>switch_on){
        double t=fmin(1.,fmax(0.,(distance-switch_on)/(cutoff-switch_on)));
        double t2=t*t,t3=t2*t,t4=t2*t2,t5=t4*t,t6=t3*t3,t7=t6*t;
        first*=1.-35.*t4+84.*t5-70.*t6+20.*t7;
    }
    double coefficient=-first/distance;
    out[0]=coefficient*dx;out[1]=coefficient*dy;out[2]=coefficient*dz;
}

extern "C" __global__ void fmbd_gather_pullback(
    const double* displacement,const double* mechanical,
    const long long* pointers,const long long* order,const double* pair_gradient,
    const double* reference_force,int n,int count,int subtract_reference,int pullback,
    int* error,double* output) {
    int node=blockIdx.x*blockDim.x+threadIdx.x;
    if(node>=count)return;
    int base=6*node;
    if(error[0]){for(int a=0;a<6;a++)output[base+a]=0.;return;}
    double value[6];for(int a=0;a<6;a++)value[a]=mechanical[base+a];
    double electrostatic[3]={0.,0.,0.};
    for(long long k=pointers[node];k<pointers[node+1];++k){
        long long end=order[k];double sign=(end%2==0)?1.:-1.;
        for(int a=0;a<3;a++)electrostatic[a]+=sign*pair_gradient[3*(end/2)+a];
    }
    for(int a=0;a<3;a++)value[a]+=electrostatic[a];
    if(subtract_reference)for(int a=0;a<6;a++)value[a]-=reference_force[6*(node%n)+a];
    double x=displacement[base+3],y=displacement[base+4],z=displacement[base+5];
    bool finite=isfinite(x)&&isfinite(y)&&isfinite(z);
    for(int a=0;a<6;a++)finite=finite&&isfinite(value[a]);
    if(!finite){atomicOr(error,32);for(int a=0;a<6;a++)output[base+a]=0.;return;}
    output[base]=value[0];output[base+1]=value[1];output[base+2]=value[2];
    if(!pullback){for(int a=3;a<6;a++)output[base+a]=value[a];return;}
    double square=x*x+y*y+z*z,a,b;
    if(square<1.e-6){a=.5-square/24.+square*square/720.;b=1./6.-square/120.+square*square/5040.;}
    else{double safe=fmax(square,1.e-30),angle=sqrt(safe);
        a=(1.-cos(angle))/safe;b=(angle-sin(angle))/(safe*angle);}
    double tx=value[3],ty=value[4],tz=value[5];
    double cx=y*tz-z*ty,cy=z*tx-x*tz,cz=x*ty-y*tx;
    double dx=y*cz-z*cy,dy=z*cx-x*cz,dz=x*cy-y*cx;
    output[base+3]=tx-a*cx+b*dx;
    output[base+4]=ty-a*cy+b*dy;
    output[base+5]=tz-a*cz+b*dz;
}
'''

KERNEL_NAMES = (
    "fmbd_positions", "fmbd_endpoint_triads", "fmbd_ss_rigidity",
    "fmbd_soft_dh_pairs", "fmbd_gather_pullback",
)
