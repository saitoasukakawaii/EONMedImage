#pragma once
#include "distance.hpp"
#include <vector>

namespace eonmed {
enum class Morphology { dilate, erode, open, close };
enum class DistanceMode { inside, outside, signed_distance };

// Distances between voxel centers. The exterior is background. Positive
// signed distances are inside the mask, negative distances outside.
inline void distance_map(Mask mask, Shape shape, Vec spacing, DistanceMode mode,
                         std::span<double> output) {
    if (mode == DistanceMode::inside) {
        distance_transform(mask, shape, spacing, output, false, true);
        return;
    }
    if (mode != DistanceMode::outside && mode != DistanceMode::signed_distance)
        throw std::invalid_argument("unknown distance mode");
    if (std::find(mask.begin(), mask.end(), 1) == mask.end())
        throw std::invalid_argument("outside and signed distances require foreground");
    distance_transform(mask, shape, spacing, output, true, false);
    if (mode == DistanceMode::signed_distance) {
        std::vector<double> inside(output.size());
        distance_transform(mask, shape, spacing, inside, false, true);
        for (std::size_t i=0; i<output.size(); ++i) output[i] = inside[i] - output[i];
    }
}

namespace morphology_detail {
using Delta = std::array<int,3>;

// Small balls visit only foreground centers. An erosion keeps a center
// only when every neighbor exists and is foreground. Each pass uses a
// zero exterior, including the second pass of an opening or closing.
inline void stencil(Mask src, Shape shape, const std::vector<Delta>& offsets,
                    bool dilate, std::span<std::uint8_t> out) {
    std::fill(out.begin(), out.end(), 0);
    std::size_t i = 0;
    for (std::size_t x=0; x<shape[0]; ++x)
        for (std::size_t y=0; y<shape[1]; ++y)
            for (std::size_t z=0; z<shape[2]; ++z, ++i) {
                if (!src[i]) continue;
                out[i] = 1;
                for (auto d : offsets) {
                    // An unsigned underflow also fails the upper-bound check.
                    const auto a = x+d[0], b = y+d[1], c = z+d[2];
                    if (a>=shape[0] || b>=shape[1] || c>=shape[2]) {
                        if (dilate) continue;
                        out[i] = 0;
                        break;
                    }
                    const auto j = (a*shape[1]+b)*shape[2]+c;
                    if (dilate) out[j] = 1;
                    else if (!src[j]) {
                        out[i] = 0;
                        break;
                    }
                }
            }
}
} // namespace morphology_detail

// XYZ input and output must be disjoint. The structuring element is a
// closed Euclidean ball in millimetres, including neighbors on its sphere.
inline void binary_morphology(Mask mask, Shape shape, Vec spacing, Morphology operation,
                              double radius_mm, std::span<std::uint8_t> output) {
    const auto size = volume_size(shape);
    const std::less<const void*> before;
    if (size != mask.size() || size != output.size() ||
        (before(mask.data(), output.data()+size) && before(output.data(), mask.data()+size)) ||
        !std::isfinite(radius_mm) || radius_mm < 0)
        throw std::invalid_argument("invalid morphology buffers, radius or spacing");
    distance_detail::check_spacing(shape, spacing);
    const bool first_dilates = operation==Morphology::dilate || operation==Morphology::close;
    const bool twice = operation==Morphology::open || operation==Morphology::close;
    if (!first_dilates && !twice && operation!=Morphology::erode)
        throw std::invalid_argument("unknown morphology operation");
    const double radius = std::min(std::numeric_limits<double>::max(),
        radius_mm*(1.+8*std::numeric_limits<double>::epsilon()));
    if (radius < 3*(*std::min_element(spacing.begin(), spacing.end()))) {
        if (std::any_of(mask.begin(), mask.end(), [](auto v) { return v>1; }))
            throw std::invalid_argument("binary mask required");
        std::vector<morphology_detail::Delta> offsets;
        for (int i=-2; i<=2; ++i) for (int j=-2; j<=2; ++j) for (int k=-2; k<=2; ++k) {
            if (!i && !j && !k) continue;
            Vec d{i*spacing[0],j*spacing[1],k*spacing[2]};
            if (std::sqrt(dot(d,d)) <= radius) offsets.push_back({i,j,k});
        }
        if (offsets.empty()) {
            std::copy(mask.begin(), mask.end(), output.begin());
        } else if (twice) {
            std::vector<std::uint8_t> temp(size);
            morphology_detail::stencil(mask, shape, offsets, first_dilates, temp);
            morphology_detail::stencil(temp, shape, offsets, !first_dilates, output);
        } else {
            morphology_detail::stencil(mask, shape, offsets, first_dilates, output);
        }
        return;
    }
    // Large radii use linear-time distance transforms without allocating a
    // potentially enormous ball. The second pass can reuse the output mask.
    std::vector<double> field(size);
    auto pass = [&](Mask input, bool dilate) {
        distance_transform(input, shape, spacing, field, dilate, !dilate);
        for (std::size_t i=0; i<size; ++i)
            output[i] = dilate ? field[i] <= radius : field[i] > radius;
    };
    pass(mask, first_dilates);
    if (twice) pass(output, !first_dilates);
}
} // namespace eonmed
