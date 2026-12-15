#pragma once
#include "paths.hpp"

namespace eonmed {
// Binary 0.5 contour on doubled coordinates. The foreground has
// four-connectivity at diagonal ambiguities, matching the reference tracer.
inline std::vector<std::array<double,2>> trace_boundary(Mask region,int rows,int cols) {
    if(rows<3 || rows>513 || cols<3 || cols>513 || region.size()!=std::size_t(rows*cols))
        throw std::invalid_argument("invalid section dimensions");
    const int width=2*cols;
    std::vector<std::array<int,2>> edges(2*rows*width,{-1,-1});
    std::size_t count=0;
    auto link=[&](int a,int b) {
        for(auto id:{a,b}) {
            auto& pair=edges[id];
            if(pair[1]!=-1) throw std::invalid_argument("ambiguous contour");
            pair[pair[0]!=-1]=id==a ? b : a;
        }
        ++count;
    };
    int start=-1;
    for(int r=0;r<rows;++r) for(int c=0;c<cols;++c) {
        const int id=r*cols+c;
        const bool tl=region[id]!=0;
        if(tl && (r==0 || r+1==rows || c==0 || c+1==cols))
            throw std::invalid_argument("clipped contour");
        if(r+1==rows || c+1==cols) continue;
        const int origin=2*r*width+2*c;
        if(tl) start=origin+width;
        const bool tr=region[id+1]!=0, bl=region[id+cols]!=0, br=region[id+cols+1]!=0;
        const int top=origin+1,right=origin+width+2,bottom=origin+2*width+1,left=origin+width;
        int crossing[4], n=0;
        if(tl!=tr) crossing[n++]=top;
        if(tr!=br) crossing[n++]=right;
        if(br!=bl) crossing[n++]=bottom;
        if(bl!=tl) crossing[n++]=left;
        if(n==2) link(crossing[0],crossing[1]);
        if(n==4) {
            link(top,tl?left:right);
            link(bottom,tl?right:left);
        }
    }
    if(start<0) throw std::invalid_argument("empty contour");
    // Start below the last occupied pixel and follow its left neighbour.
    std::vector<std::array<double,2>> result;
    int previous=-1,current=start;
    do {
        result.push_back({.5*(current/width),.5*(current%width)});
        auto [a,b]=edges[current];
        if(a<0 || b<0 || result.size()>count) throw std::invalid_argument("open contour");
        int next=previous<0 ? (a%width<b%width ? a : b) : (a==previous ? b : a);
        previous=current;
        current=next;
    } while(current!=start);
    if(result.size()!=count) throw std::invalid_argument("multiple contours");
    result.push_back(result.front());
    return result;
}
} // namespace eonmed
