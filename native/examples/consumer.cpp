#include <eonmed/sdk.h>
#include <eonmed/bvh.hpp>
#include <eonmed/geometry.hpp>
#include <eonmed/skeleton.hpp>
#include <eonmed/sections.hpp>
#include <array>

int main() {
    if (eonmed_abi_version()!=1) return 1;
    std::array<double,6> values{0,1,2,3,4,5};
    eonmed::Volume<double> volume(values,{3,2,1});
    if (volume.linear({1.5,.5,0})!=3.5) return 2;
    eonmed::Tree tree({{{0,0,0},{2,2,0}},{{4,4,0},{5,5,0}}});
    if (tree.query({{1,1,0},{1,1,0}})!=std::vector<std::size_t>{0}) return 3;
    eonmed::Triangle a{{{0,0,0},{2,0,0},{0,2,0}}};
    eonmed::Triangle b{{{0,0,-1},{0,0,1},{1,1,1}}};
    if (!eonmed::contact(a,b,1e-7)) return 4;
    std::array<std::uint8_t,3> line{1,1,1};
    std::array<double,3> radii{};
    eonmed::clearance(line,{1,1,3},{2,2,1},radii);
    if (radii!=std::array<double,3>{1,2,1}) return 6;
    std::array<std::size_t,1> ends{2};
    auto paths=eonmed::shortest_paths(radii,{1,1,3},{2,2,1},0,ends);
    if (paths.at(0)!=std::vector<std::size_t>{0,1,2}) return 7;
    if (eonmed::skeleton_edges(line,{1,1,3}).size()!=2) return 8;
    std::array<std::uint8_t,9> section{0,0,0,0,1,0,0,0,0};
    if (eonmed::trace_boundary(section,3,3).size()!=5) return 9;
    double xyz[]={0,0,0,2,0,0,0,2,0}, area=0;
    int64_t faces[]={0,1,2};
    return eonmed_surface_area(xyz,9,faces,3,&area)==EON_OK && area==2 ? 0 : 5;
}
