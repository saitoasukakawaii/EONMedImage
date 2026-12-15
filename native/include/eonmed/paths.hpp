#pragma once
#include "image.hpp"
#include <cstdint>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace eonmed {
using Mask = std::span<const std::uint8_t>;

// Lower envelope of squared-distance parabolas. The two virtual sites at
// -1 and n give the same exterior background as padding each face by one.
inline void clearance(Mask mask,Shape shape,Vec spacing,std::span<double> d) {
    const auto size=volume_size(shape);
    if(size!=d.size() || size!=mask.size() || !finite(spacing))
        throw std::invalid_argument("invalid mask or spacing");
    for(int k=0;k<3;++k) {
        const double extent=spacing[k]*(shape[k]+1.);
        if(!(spacing[k]>0) || !std::isfinite(1./(spacing[k]*spacing[k])) ||
           !std::isfinite(extent*extent*4))
            throw std::invalid_argument("invalid physical scale");
    }
    const double inf=std::numeric_limits<double>::infinity();
    for(std::size_t i=0;i<size;++i) d[i]=mask[i]?inf:0.;
    struct Site { double pos,value,start; };
    std::vector<Site> hull;
    std::size_t stride=1;
    for(int k=2;k>=0;--k) {
        const auto n=shape[k], block=n*stride;
        const double weight=spacing[k]*spacing[k];
        for(std::size_t b=0;b<size;b+=block) for(std::size_t j=0;j<stride;++j) {
            auto at=[&](std::size_t i)->double& { return d[b+j+i*stride]; };
            hull.clear();
            hull.push_back({-1.,0.,-inf});
            for(std::size_t i=0;i<=n;++i) {
                const double v=i<n ? at(i) : 0.;
                if(!std::isfinite(v)) continue;
                double split;
                for(;;) {
                    auto s=hull.back();
                    split=(double(i)+s.pos)*.5+(v-s.value)/(2*weight*(double(i)-s.pos));
                    if(hull.size()==1 || split>s.start) break;
                    hull.pop_back();
                }
                hull.push_back({double(i),v,split});
            }
            std::size_t a=0;
            for(std::size_t i=0;i<n;++i) {
                while(a+1<hull.size() && hull[a+1].start<=double(i)) ++a;
                const double delta=(double(i)-hull[a].pos)*spacing[k];
                at(i)=hull[a].value+delta*delta;
            }
        }
        stride=block;
    }
    for(double& x:d) x=std::sqrt(x);
}

// A single predecessor field gives all selected targets the same trunk.
// Ties are resolved by flat XYZ index. All returned routes run source first.
inline std::vector<std::vector<std::size_t>> shortest_paths(
        std::span<const double> radius,Shape shape,Vec spacing,
        std::size_t source,std::span<const std::size_t> targets) {
    const auto n=volume_size(shape);
    if(radius.size()!=n || source>=n || !(radius[source]>0) || targets.empty())
        throw std::invalid_argument("invalid source or targets");
    for(auto step:spacing) if(!std::isfinite(step)||step<=0)
        throw std::invalid_argument("invalid spacing");
    std::vector<std::uint8_t> pending(n,0);
    for(auto t:targets) {
        if(t>=n || t==source || pending[t] || !(radius[t]>0))
            throw std::invalid_argument("invalid or duplicate target");
        pending[t]=1;
    }
    std::vector<double> dist(n,std::numeric_limits<double>::infinity());
    std::vector<std::int8_t> back(n,0);
    const Shape strides{shape[1]*shape[2],shape[2],1};
    using Item=std::pair<double,std::size_t>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
    heap.emplace(0.,source);
    dist[source]=0;
    auto left=targets.size();
    while(!heap.empty()) {
        auto [cost,i]=heap.top();
        heap.pop();
        if(cost!=dist[i]) continue;
        if(pending[i] && --left==0) break;
        const double w=1./(radius[i]*radius[i]);
        for(int k=0;k<3;++k) {
            const auto stride=strides[k], pos=(i/stride)%shape[k];
            for(int sign:{-1,1}) {
                if(sign<0 ? pos==0 : pos+1==shape[k]) continue;
                const auto j=sign<0 ? i-stride : i+stride;
                if(radius[j]==0 || dist[j]<=cost) continue;
                const double next=cost+spacing[k]*(.5*w+.5/(radius[j]*radius[j]));
                if(!std::isfinite(next)) throw std::invalid_argument("nonfinite path cost");
                if(next<dist[j]) {
                    dist[j]=next;
                    back[j]=std::int8_t(-sign*(k+1));
                    heap.emplace(next,j);
                }
            }
        }
    }
    if(left) throw std::invalid_argument("disconnected target");
    std::vector<std::vector<std::size_t>> result;
    for(auto t:targets) {
        auto& path=result.emplace_back();
        while(t!=source) {
            path.push_back(t);
            int step=back[t];
            if(!step || path.size()>=n) throw std::logic_error("invalid predecessor");
            auto delta=strides[std::abs(step)-1];
            t=step<0 ? t-delta : t+delta;
        }
        path.push_back(source);
        std::reverse(path.begin(),path.end());
    }
    return result;
}
} // namespace eonmed
