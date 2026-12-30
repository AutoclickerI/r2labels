#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using V = std::array<double,3>;
using M = std::array<V,3>;

struct Data {
    const double* a;
    int n;
    V xyz, stride;
    int nx,ny,nz;
    long long* result;
    long long* todo;
    long long count=0;
    V position(int i,int j,int k) const {
        return {xyz[0]+stride[0]*i,xyz[1]+stride[1]*j,xyz[2]+stride[2]*k};
    }
    int index(int i,int j,int k) const {return (k*ny+j)*nx+i;}
    V unit(V x) const {
        for(int j=0;j<3;++j)x[j]=(x[j]-a[j+1])/a[0];
        return x;
    }
    V offset(V x,V u) const {
        V out{};
        for(int j=0;j<3;++j){
            const double* m=a+4+4*j;
            const double* b=a+16;
            out[j]=((m[0]*x[0]+m[1]*x[1]+m[2]*x[2])+m[3])
                    +(b[j]+b[3+j]*u[0]+b[6+j]*u[1]+b[9+j]*u[2]);
        }
        return out;
    }
    static inline V difference(V u,const double* a) {
        return {u[0]-a[0],u[1]-a[1],u[2]-a[2]};
    }
    static inline double sq(V v) {
        return v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
    }
    void address(int i,V y,V eps){
        bool ambiguous=false;
        for(int k=0;k<3;++k){
            const double r=std::floor(y[k]+0.5);
            ambiguous |= std::abs(y[k]-r) >= 0.5 - eps[k] - 1e-7;
            result[3*i+k]=static_cast<long long>(r);
        }
        if(ambiguous)todo[count++]=i;
    }
    void run();
};
extern "C" long long sample(const double* input,int n,const double* start,const double* spacing,
                          int nx,int ny,int nz,long long* output,long long* uncertain){
    Data d{input,n,{start[0],start[1],start[2]},{spacing[0],spacing[1],spacing[2]},nx,ny,nz,output,uncertain};
    d.run();
    return d.count;
}
