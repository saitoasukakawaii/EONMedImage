#pragma once
#include "paths.hpp"

namespace eonmed {
// On a thinned mask, ignore diagonal shortcuts across an occupied corner.
// IDs are dense in C-order foreground voxel order.
inline std::vector<std::array<int,2>> skeleton_edges(Mask mask,Shape dims) {
    if(volume_size(dims)!=mask.size() || mask.size()>8000000)
        throw std::invalid_argument("invalid skeleton size");
    std::vector<int> ids(mask.size(),-1);
    int count=0;
    for(std::size_t i=0;i<mask.size();++i)
        if(mask[i]) ids[i]=count++;
    if(count>100000) throw std::invalid_argument("skeleton exceeds point limit");
    std::vector<std::array<int,2>> links;
    const auto stride=dims[1]*dims[2];
    for(std::size_t i=0;i<mask.size();++i) {
        if(ids[i]<0) continue;
        int x=int(i/stride), y=int((i%stride)/dims[2]), z=int(i%dims[2]);
        for(int dx=0;dx<=1;++dx) for(int dy=-1;dy<=1;++dy) for(int dz=-1;dz<=1;++dz) {
            if(!dx && (dy<0 || (!dy && dz<=0))) continue;
            if(x+dx>=int(dims[0]) || y+dy<0 || y+dy>=int(dims[1]) ||
               z+dz<0 || z+dz>=int(dims[2])) continue;
            auto id=[&](int flags) {
                return (x+((flags&1)?dx:0))*stride+(y+((flags&2)?dy:0))*dims[2]
                       +z+((flags&4)?dz:0);
            };
            auto j=id(7);
            if(ids[j]<0) continue;
            bool skip=false;
            for(int flags=1;flags<7;++flags) {
                auto k=id(flags);
                if(k!=i && k!=j && mask[k]) { skip=true; break; }
            }
            if(!skip) links.push_back({ids[i],ids[j]});
        }
    }
    return links;
}
} // namespace eonmed
