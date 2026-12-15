#pragma once
#include "image.hpp"

namespace eonmed {
using Triangle = std::array<Vec,3>;
inline Vec cross(Vec a, Vec b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
inline bool contact(Triangle a,Triangle b,double tolerance) {
    Triangle u,v;
    Vec origin=a[0];
    for(int k=0;k<3;++k) {
        u[k]=subtract(a[(k+1)%3],a[k]);
        v[k]=subtract(b[(k+1)%3],b[k]);
    }
    for(int k=0;k<3;++k) {
        a[k]=subtract(a[k],origin);
        b[k]=subtract(b[k],origin);
    }
    auto separates=[&](Vec axis) {
        auto x=std::minmax({dot(a[0],axis),dot(a[1],axis),dot(a[2],axis)});
        auto y=std::minmax({dot(b[0],axis),dot(b[1],axis),dot(b[2],axis)});
        double gap=std::max(x.first-y.second,y.first-x.second);
        double limit=tolerance*std::sqrt(dot(axis,axis));
        if(!std::isfinite(gap)||!std::isfinite(limit))
            throw std::invalid_argument("triangle projection overflow");
        return gap>limit;
    };
    Vec n=cross(u[0],u[1]),m=cross(v[0],v[1]);
    if(separates(n)||separates(m)) return false;
    for(auto x:u) for(auto y:v) if(separates(cross(x,y))) return false;
    // Coplanar triangles and the opposite-edge segment tests need in-plane axes.
    for(auto normal:{n,m}) for(int i=0;i<3;++i)
        if(separates(cross(normal,u[i]))||separates(cross(normal,v[i]))) return false;
    return true;
}

inline std::size_t align_ring(std::span<const double> a,std::span<const double> b,
                              std::size_t dim) {
    if((dim!=2 && dim!=3)||a.size()!=b.size()||a.size()%dim)
        throw std::invalid_argument("invalid ring dimensions");
    auto count=a.size()/dim;
    if(count<3 || count>4096) throw std::invalid_argument("invalid ring size");
    double best=std::numeric_limits<double>::infinity();
    std::size_t shift=0;
    for(std::size_t k=0;k<count;++k) {
        double score=0;
        for(std::size_t i=0;i<a.size();++i) {
            double delta=a[i]-b[(i+a.size()-k*dim)%a.size()];
            score+=delta*delta;
        }
        if(score<best) { best=score; shift=k; }
    }
    if(!std::isfinite(best)) throw std::invalid_argument("nonfinite ring alignment");
    return shift;
}
} // namespace eonmed
