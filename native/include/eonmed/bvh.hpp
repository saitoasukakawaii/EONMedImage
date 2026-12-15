#pragma once
#include "image.hpp"
#include <numeric>
#include <vector>

namespace eonmed {
struct Box {
    Vec lo,hi;
    bool overlaps(const Box& b) const {
        for(int i=0;i<3;++i) if(lo[i]>b.hi[i] || hi[i]<b.lo[i]) return false;
        return true;
    }
    void extend(const Box& b) {
        for(int i=0;i<3;++i) {
            lo[i]=std::min(lo[i],b.lo[i]);
            hi[i]=std::max(hi[i],b.hi[i]);
        }
    }
};

// Immutable median tree. Queries return the original face order for stable ties.
class Tree {
    struct Node { Box box; std::size_t begin,end,left=0,right=0; };
    std::vector<Box> boxes;
    std::vector<std::size_t> ids;
    std::vector<Node> nodes;
    std::size_t build(std::size_t begin,std::size_t end) {
        Box box=boxes[ids[begin]];
        for (auto i=begin+1;i<end;++i) box.extend(boxes[ids[i]]);
        auto id=nodes.size();
        nodes.push_back({box,begin,end});
        if(end-begin>8) {
            Vec widths=subtract(box.hi,box.lo);
            auto k=std::max_element(widths.begin(),widths.end())-widths.begin();
            auto mid=begin+(end-begin)/2;
            auto center=[&](auto i){return std::midpoint(boxes[i].lo[k],boxes[i].hi[k]);};
            std::nth_element(ids.begin()+begin,ids.begin()+mid,ids.begin()+end,
                             [&](auto i,auto j){return center(i)<center(j);});
            auto l=build(begin,mid),r=build(mid,end);
            nodes[id].left=l;
            nodes[id].right=r;
        }
        return id;
    }
    void visit(std::size_t id,const Box& q,std::vector<std::size_t>& hits) const {
        auto& node=nodes[id];
        if(!q.overlaps(node.box)) return;
        if(node.left) {
            visit(node.left,q,hits);
            visit(node.right,q,hits);
        } else {
            for(auto i=node.begin;i<node.end;++i)
                if(q.overlaps(boxes[ids[i]])) hits.push_back(ids[i]);
        }
    }
public:
    explicit Tree(std::vector<Box> data):boxes(std::move(data)),ids(boxes.size()) {
        for(auto& box:boxes) {
            if(!finite(box.lo)||!finite(box.hi)) throw std::invalid_argument("nonfinite bounds");
            for(int k=0;k<3;++k)
                if(box.lo[k]>box.hi[k]) throw std::invalid_argument("inverted bounds");
        }
        std::iota(ids.begin(),ids.end(),std::size_t{0});
        if(!ids.empty()) build(0,ids.size());
    }
    std::vector<std::size_t> query(const Box& box) const {
        std::vector<std::size_t> hits;
        if(!nodes.empty()) visit(0,box,hits);
        std::sort(hits.begin(),hits.end());
        return hits;
    }
};
} // namespace eonmed
