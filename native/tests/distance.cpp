#include <eonmed/distance.hpp>
#include <eonmed/paths.hpp>
#include <vector>

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

namespace {
using namespace eonmed;

// Independent all-pairs reference on small grids. An exterior face is
// closest at the virtual center aligned with the query on the other axes.
bool matches(Mask mask, Shape shape, Vec spacing) {
    auto index = [&](std::size_t i) -> Shape {
        return {i/(shape[1]*shape[2]), i/shape[2]%shape[1], i%shape[2]};
    };
    std::vector<double> actual(mask.size()), legacy(mask.size());
    clearance(mask, shape, spacing, legacy);
    for (bool foreground : {false, true}) for (bool exterior : {false, true}) {
        distance_transform(mask, shape, spacing, actual, foreground, exterior);
        if (!foreground && exterior && actual!=legacy) return false;
        for (std::size_t i=0; i<mask.size(); ++i) {
            const Shape p = index(i);
            double best = std::numeric_limits<double>::infinity();
            if (exterior && !foreground)
                for (int k=0; k<3; ++k)
                    best = std::min(best, double(std::min(p[k]+1, shape[k]-p[k]))*spacing[k]);
            for (std::size_t j=0; j<mask.size(); ++j) {
                if (bool(mask[j])!=foreground) continue;
                auto q = index(j);
                Vec delta;
                for (int k=0; k<3; ++k)
                    delta[k] = (double(p[k])-double(q[k]))*spacing[k];
                best = std::min(best, std::hypot(delta[0], delta[1], delta[2]));
            }
            if (std::isinf(best)) {
                if (actual[i]!=best) return false;
            } else if (!(std::abs(actual[i]-best)<=best*1e-13)) return false;
        }
    }
    return true;
}

template<class F> bool rejects(F action) {
    try { action(); }
    catch (const std::invalid_argument&) { return true; }
    return false;
}
} // namespace

int main() {
    using namespace eonmed;
    const Vec spacing{.21, 1.7, .89};
    std::array<std::uint8_t,8> cube{};
    for (int bits=0; bits<256; ++bits) {
        for (int i=0; i<8; ++i) cube[i] = (bits >> i)&1;
        CHECK(matches(cube, {2,2,2}, spacing));
    }
    for (auto shape : {Shape{1,1,1}, Shape{1,7,5}, Shape{6,1,4}, Shape{5,8,1}, Shape{7,4,9}}) {
        std::vector<std::uint8_t> mask(volume_size(shape));
        CHECK(matches(mask, shape, spacing));
        mask.back() = 1;
        CHECK(matches(mask, shape, spacing));
        for (std::size_t i=0; i<mask.size(); ++i) mask[i] = ((i*i+7*i)%31 < 8);
        CHECK(matches(mask, shape, spacing));
        std::fill(mask.begin(), mask.end(), 1);
        CHECK(matches(mask, shape, spacing));
    }

    const Shape shape{2,2,2};
    std::array<double,8> out{};
    const double inf = std::numeric_limits<double>::infinity();
    for (auto step : {0., -1., 1e-300, 1e200, inf, std::numeric_limits<double>::quiet_NaN()})
        CHECK(rejects([&] { distance_transform(cube, shape, {step,1,1}, out, true, false); }));
    CHECK(rejects([&] { distance_transform(cube, {0,2,2}, spacing, out, true, false); }));
    CHECK(rejects([&] { distance_transform(cube, {2,2,3}, spacing, out, false, true); }));
    CHECK(rejects([&] { distance_transform(cube, shape, spacing, std::span(out).subspan(1), false, true); }));
    cube.fill(255);
    CHECK(rejects([&] { distance_transform(cube, shape, spacing, out, true, false); }));
    clearance(cube, shape, spacing, out);
    for (auto value : out) CHECK(std::abs(value-spacing[0]) < 1e-14);
    return 0;
}
