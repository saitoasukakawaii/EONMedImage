#include <eonmed/gaussian.hpp>
#include <cstdint>
#include <numeric>

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

int main() {
    using namespace eonmed;
    const Shape shape{9,9,9};
    std::vector<std::int16_t> impulse(volume_size(shape));
    const auto middle = impulse.size()/2;
    impulse[middle] = 1;
    std::vector<double> output(impulse.size());
    gaussian<std::int16_t>(impulse, shape, {1., 1., .5}, output);
    CHECK(std::abs(std::accumulate(output.begin(), output.end(), 0.)-1.) < 1e-12);
    CHECK(std::abs(output[middle+81]/output[middle]-std::exp(-.5)) < 1e-14);
    CHECK(std::abs(output[middle+1]/output[middle]-std::exp(-2.)) < 1e-14);
    CHECK(output[middle+3]==0);
    gaussian<std::int16_t>(impulse, shape, {0, 0, 0}, output);
    CHECK(std::equal(impulse.begin(), impulse.end(), output.begin()));
    // Radius one on a two-sample line duplicates the boundary voxel.
    const std::array<double,2> line{0., 1.};
    std::array<double,2> result{};
    gaussian<double>(line, {1,2,1}, {2.,.25,1.}, result);
    const double w = std::exp(-8.);
    CHECK(std::abs(result[0]-w/(1.+2.*w)) < 1e-15);
    CHECK(std::abs(result[0]+result[1]-1.) < 1e-15);
    // Long lines span several scratch blocks. A symmetric filter preserves
    // a linear ramp throughout the interior, including either side of a seam.
    std::vector<int> ramp(8193);
    std::iota(ramp.begin(), ramp.end(), -4096);
    output.resize(ramp.size());
    gaussian<int>(ramp, {1,1,ramp.size()}, {0,0,1}, output);
    for (std::size_t i=4; i+4<ramp.size(); ++i)
        CHECK(std::abs(output[i]-ramp[i]) < 1e-11);
    try {
        gaussian<double>(line, {1,2,1}, {1,-1,1}, result);
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    try {
        gaussian<double>(line, {1,2,1}, {1,1,1}, std::span(result).subspan(1));
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    return 0;
}
