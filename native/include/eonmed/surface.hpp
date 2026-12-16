#pragma once
#include "geometry.hpp"
#include <cstdint>
#include <map>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace eonmed {
using Face=std::array<std::int64_t,3>;
struct Mesh {
    std::vector<Vec> points;
    std::vector<Face> faces;

    void check() const {
        if(points.empty() || faces.empty()) throw std::invalid_argument("empty mesh");
        for(auto p:points) if(!finite(p)) throw std::invalid_argument("invalid vertex");
        for(auto f:faces) {
            for(auto i:f) if(i<0 || std::size_t(i)>=points.size())
                throw std::invalid_argument("invalid face index");
            auto n=cross(subtract(points[f[1]],points[f[0]]),subtract(points[f[2]],points[f[0]]));
            if(!finite(n) || !(dot(n,n)>1e-24)) throw std::invalid_argument("degenerate face");
        }
    }
};

// Each binary stencil is a list of triangles on the doubled unit cube.
// Emitting in traversal order also preserves the reference point numbering.
using Stencils=std::array<std::vector<int>,256>;
inline Mesh binary_surface(std::span<const std::uint8_t> field,Shape s,const Stencils& cases) {
    if(volume_size(s)!=field.size() || *std::min_element(s.begin(),s.end())<2)
        throw std::invalid_argument("invalid padded field");
    for(const auto& row:cases) {
        if(row.size()%3 || row.size()>36) throw std::invalid_argument("invalid stencil");
        for(int code:row) if(code<0 || code>26) throw std::invalid_argument("invalid cube point");
    }
    Mesh mesh;
    std::unordered_map<std::size_t,std::int64_t> ids;
    const auto row=s[2], slab=s[1]*row;
    const std::size_t offset[]={0,1,row,row+1,slab,slab+1,slab+row,slab+row+1};
    for(std::size_t x=0;x+1<s[0];++x)
    for(std::size_t y=0;y+1<s[1];++y)
    for(std::size_t z=0;z+1<s[2];++z) {
        auto base=x*slab+y*row+z;
        int pattern=0;
        for(int k=0;k<8;++k) pattern|=(field[base+offset[k]]!=0)<<k;
        if(pattern==0 || pattern==255) continue;
        const auto& stencil=cases[pattern];
        if(stencil.empty()) throw std::invalid_argument("missing stencil");
        Face face{};
        int j=0;
        for(int c:stencil) {
            auto i0=2*x+c/9, i1=2*y+(c/3)%3, i2=2*z+c%3;
            auto key=(i0*(2*s[1])+i1)*(2*s[2])+i2;
            auto [it,added]=ids.try_emplace(key,mesh.points.size());
            if(added) mesh.points.push_back({.5*i0,.5*i1,.5*i2});
            face[j++]=it->second;
            if(j==3) { mesh.faces.push_back(face); j=0; }
        }
    }
    if(mesh.faces.empty()) throw std::invalid_argument("no surface");
    return mesh;
}

using Edge=std::array<std::int64_t,2>;
inline Edge edge_key(std::int64_t a,std::int64_t b) {
    return {std::min(a,b),std::max(a,b)};
}

// Clip triangles in winding order. Adjacent faces share one intersection
// per undirected mesh edge. Vertices exactly on the plane retain their ID.
inline Mesh cut(const Mesh& mesh, Vec origin, Vec normal) {
    mesh.check();
    double norm=std::sqrt(dot(normal,normal));
    if(!finite(origin) || !std::isfinite(norm) || !(norm>0))
        throw std::invalid_argument("invalid plane");
    for(auto& v:normal) v/=norm;
    Mesh out;
    std::vector<double> dist;
    for(auto p:mesh.points) {
        double d=dot(subtract(p,origin),normal);
        if(!std::isfinite(d)) throw std::invalid_argument("projection overflow");
        dist.push_back(d);
    }
    std::map<Edge,std::int64_t> ids;
    auto vertex=[&](std::int64_t a,std::int64_t b) {
        auto [it,added]=ids.try_emplace(edge_key(a,b),out.points.size());
        if(added) {
            auto p=mesh.points[a];
            if(a!=b) {
                double t=dist[a]/(dist[a]-dist[b]);
                for(int k=0;k<3;++k) p[k]+=t*(mesh.points[b][k]-p[k]);
            }
            out.points.push_back(p);
        }
        return it->second;
    };
    for(auto f:mesh.faces) {
        if(dist[f[0]]<=0 && dist[f[1]]<=0 && dist[f[2]]<=0 &&
           (dist[f[0]]<0 || dist[f[1]]<0 || dist[f[2]]<0)) continue;
        std::array<std::int64_t,4> poly{};
        int size=0;
        for(int k=0;k<3;++k) {
            auto a=f[k],b=f[(k+1)%3];
            if(dist[a]>=0) poly[size++]=vertex(a,a);
            if((dist[a]>0 && dist[b]<0) || (dist[a]<0 && dist[b]>0))
                poly[size++]=vertex(a,b);
        }
        for(int i=2;i<size;++i) out.faces.push_back({poly[0],poly[i-1],poly[i]});
    }
    out.check();
    return out;
}

// Uniform Taubin smoothing. Boundary IDs are fixed in both substeps.
inline std::vector<Vec> smooth(const Mesh& mesh,int cycles) {
    mesh.check();
    if(cycles<1 || cycles>10) throw std::invalid_argument("invalid smoothing iterations");
    std::map<Edge,int> incidence;
    for(auto f:mesh.faces) for(int k=0;k<3;++k)
        if(++incidence[edge_key(f[k],f[(k+1)%3])]>2)
            throw std::invalid_argument("nonmanifold edge");
    auto p=mesh.points;
    std::vector<std::vector<std::size_t>> neighbors(p.size());
    std::vector<bool> pinned(p.size());
    for(auto [edge,n]:incidence) {
        auto [a,b]=edge;
        neighbors[a].push_back(b);
        neighbors[b].push_back(a);
        if(n==1) pinned[a]=pinned[b]=true;
    }
    auto next=p;
    for(int step=0;step<cycles;++step) for(double weight:{.5,-.53}) {
        for(std::size_t i=0;i<p.size();++i) {
            if(pinned[i]) continue;
            if(neighbors[i].empty()) throw std::invalid_argument("unused vertex");
            Vec delta{};
            for(auto j:neighbors[i]) for(int k=0;k<3;++k) delta[k]+=p[j][k]-p[i][k];
            for(int k=0;k<3;++k) next[i][k]=p[i][k]+weight*delta[k]/neighbors[i].size();
        }
        p.swap(next);
    }
    return p;
}

using UV=std::array<double,2>;
inline double orient(UV a,UV b,UV c) {
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
}

// Input is a validated simple polygon in the outward-facing frame.
// Test points on ear edges too, keeping collinear wall vertices in the cap.
inline std::vector<Face> triangulate(std::span<const UV> p) {
    if(p.size()<3 || p.size()>2048) throw std::invalid_argument("invalid port size");
    for(auto xy:p) if(!std::isfinite(xy[0]) || !std::isfinite(xy[1]))
        throw std::invalid_argument("nonfinite port");
    std::vector<std::int64_t> ids(p.size());
    std::iota(ids.begin(),ids.end(),0);
    std::vector<Face> triangles;
    while(ids.size()>3) {
        const auto n=ids.size();
        std::vector<std::pair<double,std::size_t>> ears;
        for(std::size_t i=0;i<n;++i) {
            double t=orient(p[ids[(i+n-1)%n]],p[ids[i]],p[ids[(i+1)%n]]);
            if(t>1e-10) ears.emplace_back(-t,i);
        }
        std::sort(ears.begin(),ears.end());
        for(auto [turn,i]:ears) {
            auto a=ids[(i+n-1)%n], b=ids[i], c=ids[(i+1)%n];
            bool blocked=false;
            for(auto j:ids) if(j!=a && j!=b && j!=c &&
                orient(p[a],p[b],p[j])>=-1e-10 && orient(p[b],p[c],p[j])>=-1e-10 &&
                orient(p[c],p[a],p[j])>=-1e-10) { blocked=true; break; }
            if(!blocked) {
                triangles.push_back({a,b,c});
                ids.erase(ids.begin()+i);
                break;
            }
        }
        if(ids.size()==n) throw std::invalid_argument("Cannot find a valid cap ear.");
    }
    if(!(orient(p[ids[0]],p[ids[1]],p[ids[2]])>1e-12))
        throw std::invalid_argument("Degenerate cap. Adjust the inset.");
    triangles.push_back({ids[0],ids[1],ids[2]});
    return triangles;
}
} // namespace eonmed
