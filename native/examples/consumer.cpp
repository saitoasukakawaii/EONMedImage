#include <eonmed/sdk.h>
#include <eonmed/bvh.hpp>
#include <eonmed/geometry.hpp>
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
    double xyz[]={0,0,0,2,0,0,0,2,0}, area=0;
    int64_t faces[]={0,1,2};
    return eonmed_surface_area(xyz,9,faces,3,&area)==EON_OK && area==2 ? 0 : 5;
}
