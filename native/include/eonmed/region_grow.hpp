#pragma once

#include "image.hpp"
#include <cstdint>
#include <type_traits>

namespace eonmed {
namespace region_detail {
// With seeds grow only their components. With none grow from every strong
// voxel (used by hysteresis). Callers validate shape and buffer lengths.
template<class Allowed, class Strong>
void components(Shape shape, std::span<const Shape> seeds, std::span<std::uint8_t> output,
                Allowed allowed, Strong strong_voxel, const char* outside) {
    const auto size = output.size();
    const Shape stride{shape[1]*shape[2], shape[2], 1};
    auto index = [&](Shape p) { return p[0]*stride[0] + p[1]*stride[1] + p[2]; };
    for (auto p : seeds) {
        for (int axis=0; axis<3; ++axis)
            if (p[axis] >= shape[axis]) throw std::invalid_argument("seed outside source grid");
        if (!allowed(index(p))) throw std::invalid_argument(outside);
    }

    // 0 is unseen, 1 finished. An active voxel stores 2 + the direction
    // back to its parent, with 6 reserved for the root. This gives each
    // arbitrarily long or branching component a non-recursive DFS without
    // allocating a queue or a second full-volume mask.
    std::fill(output.begin(), output.end(), 0);
    auto grow = [&](std::size_t i) {
        if (output[i]) return;
        Shape p{i/stride[0], i%stride[0]/stride[1], i%stride[1]};
        bool strong = strong_voxel(i);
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
                if (!output[j] && allowed(j)) break;
            }
            if (d < 6) {
                move(d);
                output[i] = static_cast<std::uint8_t>(parent + (d^1));
                strong |= strong_voxel(i);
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
            if (strong_voxel(i)) grow(i);
    } else {
        for (auto p : seeds) grow(index(p));
    }
}
} // namespace region_detail

// Grow a union of face-connected components from integer XYZ seeds.
// Both endpoints are inclusive and have the source scalar type. Input
// and output buffers are disjoint, C contiguous with Z fastest.
template<class T>
void region_grow(std::span<const T> data, Shape shape, std::span<const Shape> seeds,
                 T low, T high, std::span<std::uint8_t> output) {
    if (volume_size(shape) != data.size() || data.size() != output.size())
        throw std::invalid_argument("invalid region growing dimensions");
    if (seeds.empty()) throw std::invalid_argument("at least one seed required");
    if (low > high) throw std::invalid_argument("invalid threshold interval");
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(low) || !std::isfinite(high))
            throw std::invalid_argument("invalid threshold interval");
        for (T value : data)
            if (!std::isfinite(value)) throw std::invalid_argument("nonfinite intensity");
    }
    region_detail::components(shape, seeds, output,
        [&](std::size_t i) { return low <= data[i] && data[i] <= high; },
        [](std::size_t) { return true; }, "seed outside threshold mask");
}
} // namespace eonmed
