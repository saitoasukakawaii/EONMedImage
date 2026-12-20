#pragma once
#include "image.hpp"
#include <vector>

namespace eonmed {
// Source index = matrix * destination index + offset, both in XYZ.
// The tolerance is in source voxels, never in physical millimetres.
struct AffineGrid {
    Shape shape;
    Matrix matrix;
    Vec offset;
    double tolerance;

    std::size_t checked_size() const {
        if (!finite(offset) || !(tolerance >= 0 && tolerance <= 1e-8))
            throw std::invalid_argument("invalid resampling offset or tolerance");
        for (const auto& row : matrix)
            if (!finite(row)) throw std::invalid_argument("nonfinite resampling matrix");
        return volume_size(shape);
    }
};

namespace resample_detail {
using image_detail::Axis;
constexpr std::size_t outside = std::numeric_limits<std::size_t>::max();

// Aligned, permuted or reflected axes can be tabulated independently. Do
// not approximate near-zero coefficients of an oblique transformation.
inline bool separable(const AffineGrid& grid, Shape& column) {
    bool used[3]{};
    for (int k=0; k<3; ++k) {
        int found = -1;
        for (int j=0; j<3; ++j) if (grid.matrix[k][j] != 0) {
            if (found >= 0 || used[j] || grid.shape[j] > 65536) return false;
            found = j;
        }
        if (found < 0) return false;
        column[k] = std::size_t(found);
        used[found] = true;
    }
    return true;
}

template<bool Linear, class T, class R>
void apply(std::span<const T> source, Shape shape, const AffineGrid& grid,
           std::span<R> output, R fill) {
    if (volume_size(shape) != source.size() || grid.checked_size() != output.size() ||
        !std::isfinite(double(fill)))
        throw std::invalid_argument("invalid resampling buffer or fill");
    const Shape stride{shape[1]*shape[2], shape[2], 1};
    const double tol = grid.tolerance;
    auto axis = [&](int k, double p) -> Axis {
        if (!std::isfinite(p)) throw std::invalid_argument("nonfinite resampling coordinate");
        const auto last = shape[k]-1;
        if (p < -tol || p > double(last)+tol) return {outside,0,0};
        p = std::clamp(p, 0., double(last));
        const auto i = std::min(std::size_t(p), last);
        const double t = p-double(i);
        if constexpr (Linear)
            return {i*stride[k], std::min(i+1,last)*stride[k], t};
        const bool up = t >= .5 || std::abs(t-.5) <= tol;
        return {std::min(i+std::size_t(up), last)*stride[k], 0, 0};
    };
    auto value = [&](Axis x, Axis y, Axis z) -> R {
        if (x.lo==outside || y.lo==outside || z.lo==outside) return fill;
        if constexpr (Linear) return image_detail::trilinear(source, x, y, z);
        return source[x.lo + y.lo + z.lo];
    };
    Shape column{};
    const auto& m = grid.matrix;
    const auto& b = grid.offset;
    auto out = output.data();
    if (separable(grid, column)) {
        std::array<std::vector<Axis>,3> table;
        for (int k=0; k<3; ++k) {
            const auto j = column[k];
            table[k].reserve(grid.shape[j]);
            for (std::size_t i=0; i<grid.shape[j]; ++i)
                table[k].push_back(axis(k, m[k][j]*double(i)+b[k]));
        }
        Shape index{};
        for (; index[0]<grid.shape[0]; ++index[0])
            for (index[1]=0; index[1]<grid.shape[1]; ++index[1])
                for (index[2]=0; index[2]<grid.shape[2]; ++index[2])
                    *out++ = value(table[0][index[column[0]]], table[1][index[column[1]]],
                                   table[2][index[column[2]]]);
        return;
    }
    for (std::size_t i=0; i<grid.shape[0]; ++i)
        for (std::size_t j=0; j<grid.shape[1]; ++j) {
            Vec xy;
            for (int k=0; k<3; ++k) xy[k] = m[k][0]*double(i)+m[k][1]*double(j);
            // Evaluate each location directly. Repeated increments along
            // long rows can move an exact half-voxel tie to the wrong side.
            for (std::size_t n=0; n<grid.shape[2]; ++n) {
                auto at = [&](int k) { return axis(k, xy[k]+m[k][2]*double(n)+b[k]); };
                *out++ = value(at(0), at(1), at(2));
            }
        }
}
} // namespace resample_detail

// Finite input and disjoint caller-owned XYZ buffers, with Z contiguous.
// Discard the output if a coordinate or interpolation error is raised.
template<class T>
void resample_nearest(std::span<const T> source, Shape shape, const AffineGrid& grid,
                      std::span<T> output, T fill) {
    resample_detail::apply<false>(source, shape, grid, output, fill);
}

template<class T>
void resample_linear(std::span<const T> source, Shape shape, const AffineGrid& grid,
                     std::span<double> output, double fill) {
    resample_detail::apply<true>(source, shape, grid, output, fill);
}
} // namespace eonmed
