#pragma once

#include "image.hpp"
#include <cstdint>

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

    const Shape stride{shape[1]*shape[2], shape[2], 1};
    auto index = [&](Shape p) { return p[0]*stride[0] + p[1]*stride[1] + p[2]; };
    for (auto p : seeds) {
        for (int axis=0; axis<3; ++axis)
            if (p[axis] >= shape[axis]) throw std::invalid_argument("seed outside source grid");
        if (response[index(p)] < low) throw std::invalid_argument("seed outside low-threshold support");
    }

    // 0 is unseen, 1 finished. An active voxel stores 2 + the direction
    // back to its parent, with 6 reserved for the root. This gives each
    // arbitrarily long or branching component a non-recursive DFS without
    // allocating a queue or a second full-volume mask.
    std::fill(output.begin(), output.end(), 0);
    auto grow = [&](std::size_t i) {
        if (output[i]) return;
        Shape p{i/stride[0], i%stride[0]/stride[1], i%stride[1]};
        bool strong = response[i] >= high;
        constexpr int parent = 2, root = 6;
        output[i] = parent + root;
        // Even directions increase the axis, odd directions decrease it.
        auto neighbor = [&](int d) { return d&1 ? i-stride[d/2] : i+stride[d/2]; };
        auto move = [&](int d) {
            i = neighbor(d);
            if (d&1) --p[d/2];
            else ++p[d/2];
        };
        int d = 0;
        for (;;) {
            for (; d<6; ++d) {
                const auto axis = d/2;
                if (d&1 ? p[axis] == 0 : p[axis]+1 == shape[axis]) continue;
                const auto j = neighbor(d);
                if (!output[j] && response[j] >= low) break;
            }
            if (d < 6) {
                move(d);
                output[i] = static_cast<std::uint8_t>(parent + (d^1));
                strong |= response[i] >= high;
                d = 0;
            } else {
                const int back = output[i] - parent;
                output[i] = 1;
                if (back == root) break;
                move(back);
                d = (back^1)+1; // Resume just past the finished child.
            }
        }
        if (!strong) throw std::invalid_argument("each seed must connect to a high-threshold voxel");
    };
    if (seeds.empty()) {
        for (std::size_t i=0; i<size; ++i)
            if (response[i] >= high) grow(i);
    } else {
        for (auto p : seeds) grow(index(p));
    }
}
} // namespace eonmed
