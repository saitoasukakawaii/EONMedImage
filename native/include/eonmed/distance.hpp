#pragma once
#include "image.hpp"
#include <cstdint>
#include <functional>
#include <vector>

namespace eonmed {
using Mask = std::span<const std::uint8_t>;

namespace distance_detail {
inline void check_spacing(Shape shape, Vec spacing) {
    for (int k=0; k<3; ++k) {
        const double weight = spacing[k]*spacing[k];
        const double extent = spacing[k]*(double(shape[k])+1.);
        if (!(spacing[k]>0) || !(weight>0) || !std::isfinite(1./weight) ||
            !std::isfinite(extent*extent*4))
            throw std::invalid_argument("invalid physical scale");
    }
}

// Lower envelope of equal-curvature parabolas on each axis. The output
// holds squared distances between passes. A single line of sites suffices
// to evaluate the envelope in place, including lines with no target yet.
inline void transform(Mask mask, Shape shape, Vec spacing, std::span<double> output,
                      bool to_foreground, bool exterior_background) {
    const auto size = volume_size(shape);
    if (size != mask.size() || size != output.size())
        throw std::invalid_argument("invalid distance buffers or spacing");
    const std::less<const void*> before;
    if (before(mask.data(), output.data()+size) && before(output.data(), mask.data()+size))
        throw std::invalid_argument("distance buffers must be disjoint");
    check_spacing(shape, spacing);
    const bool padded = exterior_background && !to_foreground;
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (std::size_t i=0; i<size; ++i)
        output[i] = ((mask[i]!=0) == to_foreground) ? 0. : inf;

    struct Site { double position, value, start; };
    std::vector<Site> hull;
    std::size_t stride = 1;
    for (int k=2; k>=0; --k) {
        const auto n = shape[k], block = n*stride;
        const double weight = spacing[k]*spacing[k];
        for (std::size_t b=0; b<size; b+=block) for (std::size_t j=0; j<stride; ++j) {
            auto at = [&](std::size_t i) -> double& { return output[b+j+i*stride]; };
            hull.clear();
            // Virtual sites are one voxel center beyond the first and last
            // center. They never act as foreground for a dilation.
            if (padded) hull.push_back({-1., 0., -inf});
            for (std::size_t i=0; i<n+std::size_t(padded); ++i) {
                const double value = i<n ? at(i) : 0.;
                if (!std::isfinite(value)) continue;
                const double position = double(i);
                double start = -inf;
                while (!hull.empty()) {
                    const auto& last = hull.back();
                    start = (position+last.position)*.5 +
                            (value-last.value)/(2*weight*(position-last.position));
                    if (hull.size()==1 || start>last.start) break;
                    hull.pop_back();
                }
                hull.push_back({position, value, start});
            }
            // Preserve infinity until a later axis encounters a finite site.
            if (hull.empty()) continue;
            std::size_t a = 0;
            for (std::size_t i=0; i<n; ++i) {
                while (a+1<hull.size() && hull[a+1].start<=double(i)) ++a;
                const double delta = (double(i)-hull[a].position)*spacing[k];
                at(i) = hull[a].value + delta*delta;
            }
        }
        stride = block;
    }
    for (double& value : output) value = std::sqrt(value);
}
} // namespace distance_detail

// XYZ with Z contiguous. Return the Euclidean distance in mm to the
// nearest requested voxel center, or +infinity when no target exists.
// Only background can be present outside the image.
inline void distance_transform(Mask mask, Shape shape, Vec spacing, std::span<double> output,
                               bool to_foreground, bool exterior_background) {
    if (std::any_of(mask.begin(), mask.end(), [](std::uint8_t x) { return x>1; }))
        throw std::invalid_argument("binary mask required");
    distance_detail::transform(mask, shape, spacing, output, to_foreground, exterior_background);
}
} // namespace eonmed
