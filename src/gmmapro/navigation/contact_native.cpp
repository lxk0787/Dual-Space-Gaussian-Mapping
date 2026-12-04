// Native evaluation of the same bounded-Minkowski contact functional as
// ellipsoid_constraints.py. No geometry inflation, rasterization or margin change.
#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
using Mat=Eigen::Matrix<double,3,3,Eigen::RowMajor>;
using Vec=Eigen::Vector3d;
extern "C" int gmmap_contact(const double *dp,const double *ap,const double *bp,double *out) {
    Eigen::Map<const Vec> d(dp); Eigen::Map<const Mat> a(ap),b(bp);
    if(!d.allFinite() || !a.allFinite() || !b.allFinite()) return 1;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)
        if(std::abs(a(i,j)-a(j,i))>1e-8+1e-5*std::abs(a(j,i)) ||
           std::abs(b(i,j)-b(j,i))>1e-8+1e-5*std::abs(b(j,i)))return 4;
    Eigen::SelfAdjointEigenSolver<Mat> ea(a), eb(b);
    if(ea.info()!=Eigen::Success || eb.info()!=Eigen::Success || ea.eigenvalues()[0]<=0 || eb.eigenvalues()[0]<=0) return 2;
    double lo=.5*std::log(eb.eigenvalues()[0]/ea.eigenvalues()[2]);
    double hi=.5*std::log(eb.eigenvalues()[2]/ea.eigenvalues()[0]);
    auto val=[&](double g) {
        Mat q=(1+std::exp(g))*a+(1+std::exp(-g))*b;
        Vec u=q.ldlt().solve(d);
        return d.dot(u);
    };
    double g=(lo+hi)/2;
    if(hi-lo>=1e-12) {
        // Unimodal contact objective on the same paper-derived bounds.
        // Fixed 100 golden reductions is far tighter than the Python xatol=1e-11.
        double l=lo,h=hi,k=(std::sqrt(5.)-1)/2;
        double x=h-k*(h-l),y=l+k*(h-l),fx=val(x),fy=val(y);
        for(int i=0;i<100 && h-l>1e-12;i++) {
            if(fx<fy) {l=x;x=y;fx=fy;y=l+k*(h-l);fy=val(y);}
            else {h=y;y=x;fy=fx;x=h-k*(h-l);fx=val(x);}
        }
        g=fx>=fy?x:y;
        if(val(lo)>val(g)) g=lo;
        if(val(hi)>val(g)) g=hi;
    }
    Mat q=(1+std::exp(g))*a+(1+std::exp(-g))*b;
    Vec u=q.ldlt().solve(d);out[0]=d.dot(u);out[1]=g;
    for(int i=0;i<3;i++)out[2+i]=2*u[i];
    return std::isfinite(out[0])?0:3;
}
