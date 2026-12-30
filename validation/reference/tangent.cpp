#include "input.hpp"
// Native implementation of the tangent and fallback comparison in villa #3213.
void Data::run(){
 V mid{},inv{},error{},coincident{};
 for(int j=0;j<3;++j){
    inv[j]=stride[j]/a[0];
    mid[j]=xyz[j]+stride[j]*0.5*((j==0?nx:j==1?ny:nz)-1);
 }
 const V centre=unit(mid);
 V base=offset(mid,centre);M grad{};
 for(int h=0;h<3;++h)for(int j=0;j<3;++j)
    grad[h][j]=a[4+4*h+j]*a[0]+a[19+3*j+h];
 for(int t=0;t<n;++t){
    const double* q=a+28+6*t;
    V v=difference(centre,q);const double d=std::sqrt(sq(v));
    for(int h=0;h<3;++h){
        const double w=q[h+3];
        base[h]-=w*d;
        if(d>0){
            error[h]+=std::abs(w)/(2*d);
            for(int j=0;j<3;++j)grad[h][j]-=w*v[j]/d;
        }else coincident[h]+=std::abs(w);
    }
 }
 for(int k=0;k<nz;++k)for(int j=0;j<ny;++j)for(int i=0;i<nx;++i){
    V r{(i-0.5*(nx-1))*inv[0],(j-0.5*(ny-1))*inv[1],(k-0.5*(nz-1))*inv[2]},y=base,e{};
    const double s=sq(r);
    for(int h=0;h<3;++h){
        for(int l=0;l<3;++l)y[h]+=grad[h][l]*r[l];
        e[h]=error[h]*s+coincident[h]*std::sqrt(s);
    }
    address(index(i,j,k),y,e);
 }
}
