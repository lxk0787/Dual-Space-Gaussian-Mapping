// Batched FP64 bounded-Minkowski contact for A=aI. No fast math.
// B=V diag(e) V^T is diagonalized once on the CPU. Same bounds, reductions
// and endpoint checks as contact_native.cpp. This is not a voxel checker.
#include <cuda_runtime.h>
#include <cmath>
__device__ double value(double g,double a,const double *e,const double *z) {
    double x=exp(g),y=exp(-g),v=0.;
    for(int k=0;k<3;k++)v+=z[k]*z[k]/((1+x)*a+(1+y)*e[k]);
    return v;
}
__device__ double contact(double a,const double *e,const double *z) {
    double lo=.5*log(e[0]/a),hi=.5*log(e[2]/a),g=(lo+hi)/2;
    if(hi-lo>=1e-12) {
        double l=lo,h=hi,k=(sqrt(5.)-1)/2;
        double x=h-k*(h-l),y=l+k*(h-l),fx=value(x,a,e,z),fy=value(y,a,e,z);
        for(int i=0;i<100 && h-l>1e-12;i++) {
            if(fx<fy){l=x;x=y;fx=fy;y=l+k*(h-l);fy=value(y,a,e,z);}
            else{h=y;y=x;fy=fx;x=h-k*(h-l);fx=value(x,a,e,z);}
        }
        g=fx>=fy?x:y;
        if(value(lo,a,e,z)>value(g,a,e,z))g=lo;
        if(value(hi,a,e,z)>value(g,a,e,z))g=hi;
    }
    return value(g,a,e,z);
}
__global__ void batch(int n,const long long *ids,const double *means,
                      const double *e,const double *V,double x,double y,double z,
                      double envelope,double body,double *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    long long j=ids[i];double d[3]={x-means[3*j],y-means[3*j+1],z-means[3*j+2]},q[3]={0,0,0};
    for(int k=0;k<3;k++)for(int r=0;r<3;r++)q[k]+=V[9*j+3*r+k]*d[r];
    out[2*i]=contact(envelope,e+3*j,q);out[2*i+1]=contact(body,e+3*j,q);
}
extern "C" int gmmap_cuda_contact(int n,const long long *ids,const double *means,
        const double *e,const double *V,double x,double y,double z,
        double envelope,double body,double *out,void *stream) {
    if(n<=0)return 0;
    batch<<<(n+127)/128,128,0,(cudaStream_t)stream>>>(n,ids,means,e,V,x,y,z,envelope,body,out);
    cudaError_t s=cudaGetLastError();if(s!=cudaSuccess)return (int)s;
    return (int)cudaStreamSynchronize((cudaStream_t)stream);
}
