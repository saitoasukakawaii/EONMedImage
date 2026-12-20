#pragma once
#include "image.hpp"
#include <cstdint>

namespace eonmed {

// The host owns the XYZ voxels. The inverse maps LPS displacements in mm
// to continuous indices. An unsupported sample is NaN, never background.
template<class T> class RaySampler {
    Volume<T> volume;
    Vec hi, origin;
    Matrix inverse;
    double tolerance;
public:
    RaySampler(std::span<const T> data, Shape shape, Vec origin_mm,
               Matrix inverse_matrix, double tol)
        : volume(data, shape), origin(origin_mm), inverse(inverse_matrix), tolerance(tol) {
        if (!finite(origin) || !std::isfinite(tol) || tol < 0)
            throw std::invalid_argument("invalid sampling geometry");
        for (int k=0; k<3; ++k) {
            if (!finite(inverse[k])) throw std::invalid_argument("invalid inverse matrix");
            hi[k] = double(shape[k]-1);
        }
    }

    template<bool Magnitude=false>
    double sample(Vec point, Vec normal, double offset) const {
        Vec delta;
        for (int k=0; k<3; ++k) delta[k] = point[k]+offset*normal[k]-origin[k];
        Vec p = multiply(inverse, delta);
        if (!finite(p)) throw std::invalid_argument("nonfinite reformat coordinates");
        for (int k=0; k<3; ++k) {
            if (p[k] < -tolerance || p[k] > hi[k]+tolerance)
                return std::numeric_limits<double>::quiet_NaN();
            p[k] = std::clamp(p[k], 0., hi[k]);
        }
        if constexpr (Magnitude) return volume.linear_magnitude(p);
        return volume.linear(p);
    }
};

enum class Projection { mip, minip, mean };

struct SlabPixel {
    double intensity = std::numeric_limits<double>::quiet_NaN();
    double peak_offset_mm = std::numeric_limits<double>::quiet_NaN();
    std::uint16_t valid_count = 0;
    bool center_valid = false;
};

// Validate and own the depth schedule once per batch. A ray needs at most
// 513 doubles of scratch regardless of the number of pixels in a view.
class SlabProjection {
    static constexpr std::size_t max_depth = 513;
    std::array<double, max_depth> depths{};
    std::size_t size;
    Projection mode;
    double cancellation;
public:
    // Depths in mm, ordered 0, -d1, +d1, -d2, +d2, ... with increasing radii.
    // The cancellation bound is min(max(0,-source_min), max(0,source_max)).
    SlabProjection(std::span<const double> ordered, Projection projection, double cancellation_scale)
        : size(ordered.size()), mode(projection), cancellation(cancellation_scale) {
        if (size < 3 || size > max_depth || size%2 == 0 || ordered[0] != 0 ||
            (mode != Projection::mip && mode != Projection::minip && mode != Projection::mean) ||
            !std::isfinite(cancellation) || cancellation < 0)
            throw std::invalid_argument("invalid slab projection");
        for (std::size_t j=2; j<size; j+=2)
            if (!std::isfinite(ordered[j]) || !(ordered[j] > ordered[j-2]) ||
                ordered[j-1] != -ordered[j])
                throw std::invalid_argument("invalid slab depth pairs");
        std::copy(ordered.begin(), ordered.end(), depths.begin());
    }

    template<class T>
    SlabPixel operator()(const RaySampler<T>& source, Vec point, Vec normal) const {
        std::array<double, max_depth> values;
        SlabPixel out;
        double best = 0, scale = 0;
        std::size_t winner = 0;
        const bool maximum = mode == Projection::mip;
        for (std::size_t j=0; j<size; ++j) {
            const double v = values[j] = source.sample(point, normal, depths[j]);
            if (std::isnan(v)) continue;
            if (mode == Projection::mean) scale = std::max(scale, std::abs(v));
            else if (!out.valid_count || (maximum ? v > best : v < best)) {
                best = v;
                winner = j;
            }
            ++out.valid_count;
        }
        if (!out.valid_count) return out;
        out.center_valid = !std::isnan(values[0]);
        if (mode == Projection::mean) {
            // Scale before summing. Compensate for the longer depth grids.
            double sum = 0, carry = 0;
            if (scale > 0) for (std::size_t j=0; j<size; ++j) {
                if (std::isnan(values[j])) continue;
                const double y = values[j]/scale - carry;
                const double next = sum + y;
                carry = (next - sum) - y;
                sum = next;
            }
            out.intensity = sum / out.valid_count * scale;
            return out;
        }
        // Compare to the final extremum, never a chain of nearly equal peaks.
        const auto threshold = [&](double bound) {
            const double eps = 32*std::numeric_limits<double>::epsilon()*std::max(std::abs(best), bound);
            return maximum ? best - eps : best + eps;
        };
        const double regular = threshold(0), broad = threshold(cancellation);
        double peak_magnitude = -1;
        for (std::size_t j=0; j<winner; ++j) {
            const double v = values[j];
            if (std::isnan(v) || (maximum ? v < broad : v > broad)) continue;
            if (maximum ? v < regular : v > regular) {
                // Only possible signed cancellation needs the two local
                // stencils. A distant outlier must not flatten this ray.
                if (peak_magnitude < 0)
                    peak_magnitude = source.template sample<true>(point, normal, depths[winner]);
                const double local = source.template sample<true>(point, normal, depths[j]);
                const double limit = threshold(std::max(peak_magnitude, local));
                if (maximum ? v < limit : v > limit) continue;
            }
            winner = j;
            break;
        }
        out.intensity = values[winner];
        out.peak_offset_mm = depths[winner];
        return out;
    }
};
} // namespace eonmed
