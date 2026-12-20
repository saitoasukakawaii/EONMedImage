#pragma once
#include "distance.hpp"
#include <cstdint>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace eonmed {
// Vessel radii historically treat any nonzero byte as lumen and assume
// one layer of exterior background around all six faces.
inline void clearance(Mask mask, Shape shape, Vec spacing, std::span<double> d) {
    distance_detail::transform(mask, shape, spacing, d, false, true);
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
