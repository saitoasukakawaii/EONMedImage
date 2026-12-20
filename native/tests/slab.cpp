#include <eonmed/slab.hpp>

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

int main() {
    using namespace eonmed;
    const Matrix inverse{{{-2,0,0},{0,1,0},{0,0,.5}}};
    const Vec origin{12,21,-4}, point{12,21,0}, normal{0,0,1};
    const std::array<std::int16_t,5> voxels{-8,9,2,9,-7};
    RaySampler<std::int16_t> sampler(voxels, {1,1,5}, origin, inverse, 1e-12);
    const std::array<double,5> depths{0,-2,2,-4,4};
    const SlabProjection mip(depths, Projection::mip, 8.);
    const SlabProjection minip(depths, Projection::minip, 8.);
    const SlabProjection mean(depths, Projection::mean, 0.);
    CHECK(sampler.sample(point, normal, 1.) == 5.5);
    CHECK(mip(sampler, point, normal).peak_offset_mm == -2);
    CHECK(minip(sampler, point, normal).peak_offset_mm == -4);
    auto pixel = mean(sampler, point, normal);
    CHECK(pixel.center_valid && pixel.valid_count==5 && std::isnan(pixel.peak_offset_mm));
    CHECK(std::abs(pixel.intensity-1.) < 1e-14);
    pixel = mip(sampler, {12,21,-6}, normal);
    CHECK(!pixel.center_valid && pixel.valid_count==2 && pixel.peak_offset_mm==4);
    CHECK(pixel.intensity==9);
    pixel = mip(sampler, {13,21,0}, normal);
    CHECK(!pixel.center_valid && !pixel.valid_count && std::isnan(pixel.intensity));
    CHECK(std::isnan(pixel.peak_offset_mm));

    // A genuine, nearly cancelling center prefers zero depth even when a
    // neighboring plane is a few epsilons brighter.
    const std::array<double,6> signed_data{0,-1,1e-15,0,1,1e-15};
    RaySampler<double> cancel(signed_data, {2,1,3}, origin, inverse, 0.);
    CHECK(mip(cancel, {11.75,21,-2}, normal).peak_offset_mm == 0);
    try {
        SlabProjection bad(std::array<double,3>{0,1,-1}, Projection::mip, 0.);
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    try {
        mip(sampler, {std::numeric_limits<double>::infinity(),21,0}, normal);
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    return 0;
}
