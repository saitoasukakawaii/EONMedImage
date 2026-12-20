#pragma once

#include "region_grow.hpp"

namespace eonmed {
// Six-connected hysteresis on a complete XYZ C-order response, including
// both thresholds. With seeds, every requested component must reach high.
// Output is also the traversal workspace. Do not alias the inputs, and
// discard the output if validation fails.
inline void candidate_mask(std::span<const float> response, Shape shape,
                           float low, float high, std::span<std::uint8_t> output,
                           std::span<const Shape> seeds = {}) {
    const auto size = volume_size(shape);
    if (size > 128000000 || response.size() != size || output.size() != size ||
        seeds.size() > 1024)
        throw std::invalid_argument("invalid candidate mask dimensions or seed count");
    if (!(std::numeric_limits<float>::min() <= low && low <= high && high <= 1))
        throw std::invalid_argument("invalid candidate thresholds");
    for (float value : response)
        if (!(0 <= value && value <= 1))
            throw std::invalid_argument("expected finite vessel responses in [0,1]");
    if (seeds.empty() && low == high) {
        for (std::size_t i=0; i<size; ++i) output[i] = response[i] >= high;
        return;
    }

    region_detail::components(shape, seeds, output,
        [&](std::size_t i) { return response[i] >= low; },
        [&](std::size_t i) { return response[i] >= high; },
        "seed outside low-threshold support");
}
} // namespace eonmed
