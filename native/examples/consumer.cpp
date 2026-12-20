#include <eonmed/sdk.h>
#include <eonmed/bvh.hpp>
#include <eonmed/geometry.hpp>
#include <eonmed/skeleton.hpp>
#include <eonmed/sections.hpp>
#include <eonmed/frangi.hpp>
#include <eonmed/hysteresis.hpp>
#include <eonmed/slab.hpp>
#include <eonmed/resample.hpp>
#include <eonmed/gaussian.hpp>
#include <eonmed/region_grow.hpp>
#include <eonmed/morphology.hpp>
#include <array>

int main() {
    if (eonmed_abi_version()!=1) return 1;
    // A normalized bright line, sampled at one scale, without Python.
    std::array<double,9*9*3> tube{};
    for(int z=0; z<3; ++z) tube[(4*9+4)*3+z] = 1;
    const eonmed::Shape dims{9,9,3};
    const eonmed::Vec spacing{.5,.5,2.};
    std::array<double,9*9*3> smoothed{}, distance{};
    std::array<std::uint8_t,9*9*3> mask{}, expanded{};
    eonmed::gaussian<double>(tube, dims, {.5,.5,.125}, smoothed);
    const eonmed::Shape seeds[] = {{4,4,1}};
    eonmed::region_grow<double>(smoothed, dims, seeds, .5, 1., mask);
    eonmed::binary_morphology(mask, dims, spacing, eonmed::Morphology::dilate, .5, expanded);
    eonmed::distance_map(expanded, dims, spacing, eonmed::DistanceMode::inside, distance);
    if (std::count(expanded.begin(), expanded.end(), 1)!=15 ||
        std::abs(distance[(4*9+4)*3+1]-std::sqrt(.5)) > 1e-12) return 16;
    auto response = eonmed::frangi_block(tube,{9,9,3},{4,4,1},{1,1,1},{1,1,1},true,.1);
    if (response.size()!=1 || !(response[0]>.7f && response[0]<.9f)) return 12;
    std::array<std::uint8_t,1> candidate{};
    eonmed::candidate_mask(response, {1,1,1}, .1f, .7f, candidate);
    if (!candidate[0]) return 13;
    const eonmed::Matrix identity{{{1,0,0},{0,1,0},{0,0,1}}};
    eonmed::RaySampler<double> sampler(tube, {9,9,3}, {0,0,0}, identity, 1e-12);
    const std::array<double,5> depths{0,-1,1,-2,2};
    eonmed::SlabProjection mip(depths, eonmed::Projection::mip, 0.);
    auto peak = mip(sampler, {3,4,1}, {1,0,0});
    if (peak.intensity!=1 || peak.peak_offset_mm!=1 || peak.valid_count!=5) return 14;
    std::array<double,6> values{0,1,2,3,4,5};
    // Halve the first voxel spacing while preserving both endpoint planes.
    eonmed::AffineGrid target{{5,2,1}, identity, {0,0,0}, 1e-12};
    target.matrix[0][0] = .5;
    std::array<double,10> fine{};
    eonmed::resample_linear<double>(values, {3,2,1}, target, fine, -1000.);
    if (fine[2]!=1. || fine[9]!=5.) return 15;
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
    // Rotate the slice so columns go along +Y and rows along -X.
    const size_t shape[]={3,2,1};
    const double origin[]={0,0,0}, center[]={1,.5,0};
    const double inverse[]={1,0,0,0,1,0,0,0,1}, basis[]={0,-1,0,1,0,0,0,0,1};
    const uint64_t labels[]={0,1,2,UINT64_MAX,4,5};
    double image[9];
    uint8_t valid[9];
    uint64_t overlay[9];
    if(eonmed_mpr_f64(values.data(),values.size(),labels,6,shape,origin,inverse,
                      center,basis,1,.5,image,valid,overlay,9)!=EON_OK) return 10;
    if(!valid[4] || image[4]!=2.5 || overlay[4]!=UINT64_MAX ||
       image[0]!=3 || image[8]!=2) return 11;
    double xyz[]={0,0,0,2,0,0,0,2,0}, area=0;
    int64_t faces[]={0,1,2};
    return eonmed_surface_area(xyz,9,faces,3,&area)==EON_OK && area==2 ? 0 : 5;
}
