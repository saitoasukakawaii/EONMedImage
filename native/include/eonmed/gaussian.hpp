#pragma once
#include "image.hpp"
#include <vector>

namespace eonmed {
namespace gaussian_detail {

inline std::size_t reflect(std::ptrdiff_t i, std::size_t length) {
    // Half-sample reflection, including kernels that cross both ends.
    const auto period = std::ptrdiff_t(2*length);
    i %= period;
    if (i < 0) i += period;
    return std::size_t(i < std::ptrdiff_t(length) ? i : period-1-i);
}

inline void along(std::span<double> data, std::size_t length, std::size_t stride, double sigma) {
    const auto radius = std::size_t(4*sigma + .5);
    if (!radius || length == 1) return;
    std::vector<double> weight(radius+1);
    weight[0] = 1.;
    double total = 1.;
    for (std::size_t k=1; k<=radius; ++k) {
        weight[k] = std::exp(-.5/(sigma*sigma)*double(k)*double(k));
        total += 2*weight[k];
    }
    for (auto& w : weight) w /= total;

    // Filter adjacent scan lines together for strided axes. Copy only a
    // bounded segment plus its two halos, keeping the previous segment's
    // original tail before replacing those voxels in the output.
    const auto lanes = std::min({stride, std::size_t(32), std::max(std::size_t(1), 1024/radius)});
    const auto block = std::min(length, std::max(2*radius, 4096/lanes));
    std::vector<double> buffer((block+2*radius)*lanes);
    std::vector<double> sums(block*lanes);
    for (std::size_t start=0; start<data.size(); start+=length*stride) {
        for (std::size_t j=0; j<stride; j+=lanes) {
            const auto width = std::min(lanes, stride-j);
            auto* line = data.data()+start+j;
            auto* center = buffer.data()+radius*width;
            for (std::size_t k=0; k<radius; ++k) {
                const auto pos = reflect(std::ptrdiff_t(k)-std::ptrdiff_t(radius), length);
                std::copy_n(line+pos*stride, width, buffer.data()+k*width);
            }
            for (std::size_t first=0; first<length;) {
                // If another block follows, block >= 2*radius. Splitting
                // the last two chunks evenly then keeps both >= radius:
                // the left-halo copy cannot overlap and the reflected
                // right tail never reads previously filtered samples.
                const auto remaining = length-first;
                auto count = std::min(remaining, block);
                if (count<remaining && remaining-count<radius) count = remaining/2;
                if (width == stride) {
                    std::copy_n(line+first*stride, count*width, center);
                } else {
                    for (std::size_t i=0; i<count; ++i)
                        std::copy_n(line+(first+i)*stride, width, center+i*width);
                }
                for (std::size_t k=0; k<radius; ++k) {
                    const auto pos = reflect(std::ptrdiff_t(first+count+k), length);
                    std::copy_n(line+pos*stride, width, center+(count+k)*width);
                }
                const auto size = count*width;
                for (std::size_t i=0; i<size; ++i) sums[i] = weight[0]*center[i];
                for (std::size_t k=radius; k>0; --k) {
                    const auto* left = center-k*width;
                    const auto* right = center+k*width;
                    const double w = weight[k];
                    for (std::size_t i=0; i<size; ++i)
                        sums[i] += (left[i]+right[i])*w;
                }
                if (width == stride) {
                    std::copy_n(sums.data(), size, line+first*stride);
                } else {
                    for (std::size_t i=0; i<count; ++i)
                        std::copy_n(sums.data()+i*width, width, line+(first+i)*stride);
                }
                first += count;
                if (first<length)
                    std::copy_n(buffer.data()+size, radius*width, buffer.data());
            }
        }
    }
}
} // namespace gaussian_detail

// XYZ with Z contiguous. Sigma in voxels, radius = round(4*sigma).
// Only the caller's double output holds a complete intermediate volume.
template<class T>
void gaussian(std::span<const T> source, Shape shape, Vec sigma_voxels,
              std::span<double> output) {
    if (volume_size(shape) != source.size() || output.size() != source.size())
        throw std::invalid_argument("invalid Gaussian volume size");
    for (const double s : sigma_voxels)
        if (!(s >= 0 && s <= 16384))
            throw std::invalid_argument("invalid Gaussian sigma in voxels");
    for (std::size_t i=0; i<source.size(); ++i) output[i] = double(source[i]);
    const Shape stride{shape[1]*shape[2], shape[2], 1};
    for (int k=0; k<3; ++k)
        gaussian_detail::along(output, shape[k], stride[k], sigma_voxels[k]);
    for (const double value : output)
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite Gaussian result");
}
} // namespace eonmed
