#include <eonmed/resample.hpp>
#include <cstdint>
#include <vector>

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

int main() {
    using namespace eonmed;
    // A reflected permutation and a singleton axis. At exactly half a
    // voxel choose the greater source index, regardless of scan direction.
    const std::uint64_t id = (std::uint64_t{1}<<63)+19;
    const std::array<std::uint64_t,3> labels{id,id+1,id+2};
    std::array<std::uint64_t,7> mapped{};
    AffineGrid grid{{1,7,1}, {{{0,-.5,0},{0,0,1},{1,0,0}}}, {2.5-1e-14,0,0}, 1e-12};
    resample_nearest<std::uint64_t>(labels, {3,1,1}, grid, mapped, UINT64_MAX);
    const std::array<std::uint64_t,7> expected{UINT64_MAX,id+2,id+2,id+1,id+1,id,UINT64_MAX};
    CHECK(mapped==expected);

    // Oblique destination-to-source matrix. The trilinear interpolant
    // reproduces an affine intensity field exactly inside the source box.
    std::vector<std::int16_t> data;
    for (int i=0; i<4; ++i) for (int j=0; j<3; ++j) for (int k=0; k<5; ++k)
        data.push_back(static_cast<std::int16_t>(8*i-4*j+2*k));
    grid = {{4,3,9}, {{{.5,.25,0},{0,1,0},{-.5,0,.5}}}, {1,0,.25}, 1e-12};
    std::vector<double> output(grid.checked_size());
    resample_linear<std::int16_t>(data, {4,3,5}, grid, output, -1000);
    for (int i=0; i<4; ++i) for (int j=0; j<3; ++j) for (int k=0; k<9; ++k) {
        const double x=.5*i+.25*j+1, z=.25+.5*(k-i);
        const double ref = z<0 || z>4 ? -1000 : 8*x-4*j+2*z;
        CHECK(output[(i*3+j)*9+k]==ref);
    }
    try {
        resample_linear<std::int16_t>(data, {4,3,5}, grid, std::span(output).subspan(1), 0.);
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    grid.matrix[1][2] = std::numeric_limits<double>::infinity();
    try {
        resample_linear<std::int16_t>(data, {4,3,5}, grid, output, 0.);
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    return 0;
}
