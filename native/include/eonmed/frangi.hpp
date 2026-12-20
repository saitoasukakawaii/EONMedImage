#pragma once

#include "image.hpp"
#include <cstdint>
#include <vector>

namespace eonmed {
namespace frangi_detail {

constexpr double eps = std::numeric_limits<double>::epsilon();

// Cyclic Jacobi on a scaled, symmetric 3x3 matrix. The off-diagonal
// entries are xy, xz and yz. Only the eigenvalues are needed.
inline void rotate(double& x, double& y, double& xy, double& xz, double& yz) {
    if (std::abs(xy) <= eps) return;
    const double d = (y-x)*.5;
    const double t = xy / (d + std::copysign(std::sqrt(d*d + xy*xy), d));
    const double c = 1 / std::sqrt(1 + t*t);
    const double s = t*c;
    x -= t*xy;
    y += t*xy;
    xy = 0;
    const double old = xz;
    xz = c*old - s*yz;
    yz = s*old + c*yz;
}

inline float score(double x, double y, double z, double xy, double xz, double yz,
                   bool bright, double gamma) {
    // The dominant curvatures must both have the requested sign.
    if (bright ? x+y+z >= 0 : x+y+z <= 0) return 0;
    const double scale = std::max({std::abs(x), std::abs(y), std::abs(z),
                                   std::abs(xy), std::abs(xz), std::abs(yz)});
    x /= scale; y /= scale; z /= scale;
    xy /= scale; xz /= scale; yz /= scale;
    for (int sweep = 0; sweep < 8; ++sweep) {
        if (std::max({std::abs(xy), std::abs(xz), std::abs(yz)}) <= eps) break;
        rotate(x, y, xy, xz, yz);
        rotate(x, z, xz, xy, yz);
        rotate(y, z, yz, xy, xz);
    }
    if (std::abs(x) > std::abs(y)) std::swap(x, y);
    if (std::abs(y) > std::abs(z)) std::swap(y, z);
    if (std::abs(x) > std::abs(y)) std::swap(x, y);
    if (bright ? (y >= 0 || z >= 0) : (y <= 0 || z <= 0)) return 0;
    const double a = std::abs(x), b = std::abs(y), c = std::abs(z);
    // A sheet or a tie between opposite curvatures has no reliable polarity.
    const double tol = 64*eps*c;
    if (b <= tol || std::abs(x+y) <= tol) return 0;
    const double ratio = b/c;
    const double plate = -std::expm1(-2*ratio*ratio);
    const double blob = std::exp(-2*(a/b)*(a/c));
    const double strength = (scale/gamma)*std::sqrt(a*a + b*b + c*c);
    const double contrast = strength > 10 ? 1 : -std::expm1(-.5*strength*strength);
    return static_cast<float>(plate*blob*contrast);
}

// Only the center and right half of each symmetric/antisymmetric kernel
// are stored. Enforce the moments of the first and second derivative
// after truncation, including when sampling is anisotropic.
struct Kernels {
    int radius;
    std::array<std::vector<double>, 3> weights;

    explicit Kernels(double sigma) {
        if (!(sigma >= .5*(1-1e-7) && sigma <= 16*(1+1e-7)))
            throw std::invalid_argument("sigma must span 0.5 to 16 voxels on each axis");
        const double width = 4*sigma, nearest = std::round(width);
        radius = int(std::abs(width-nearest) <= 1e-7*std::max(width,nearest)
                     ? nearest : std::ceil(width));
        for (auto& w : weights) w.resize(radius+1);
        auto& g = weights[0];
        double sum = 0, m2 = 0;
        for (int k=0; k<=radius; ++k) {
            const double t = k/sigma;
            g[k] = std::exp(-.5*t*t);
            sum += (k ? 2 : 1)*g[k];
            m2 += 2*k*k*g[k];
        }
        m2 /= sum;
        double moment = 0;
        for (int k=0; k<=radius; ++k) {
            g[k] /= sum;
            weights[1][k] = g[k]*k*(sigma/m2);
            weights[2][k] = g[k]*(k*k-m2);
            moment += 2*k*k*weights[2][k];
        }
        weights[2][0] = 0;
        for (int k=1; k<=radius; ++k) {
            weights[2][k] *= 2*sigma*sigma/moment;
            weights[2][0] -= 2*weights[2][k];
        }
    }
};

// Half-sample symmetric extension, also valid when the kernel is wider
// than the entire source axis.
inline int reflect(int i, int n) {
    i %= 2*n;
    if (i < 0) i += 2*n;
    return i < n ? i : 2*n-1-i;
}

// Apply one separable pass and discard this axis's halo. The innermost
// loop follows adjacent z values even for derivatives along x and y.
inline void along(std::span<const double> src, std::vector<double>& dest,
                  Shape shape, int axis, int start, int count,
                  const Kernels& kernels, int order) {
    const int n = int(shape[axis]);
    const int stride = axis == 2 ? 1 : int(shape[2]*(axis == 0 ? shape[1] : 1));
    const int lines = int(src.size())/(stride*n);
    const auto& w = kernels.weights[order];
    const int r = kernels.radius;
    dest.resize(lines*count*stride);
    if (stride == 1) {
        std::vector<double> padded(n+2*r);
        for (int line=0; line<lines; ++line) {
            const double* in = src.data()+line*n;
            std::copy_n(in, n, padded.data()+r);
            for (int k=0; k<r; ++k) {
                padded[k] = in[reflect(k-r,n)];
                padded[n+r+k] = in[reflect(n+k,n)];
            }
            for (int j=0; j<count; ++j) {
                const double* p = padded.data()+r+start+j;
                double v = w[0]*p[0];
                if (order == 1) {
                    for (int k=r; k>0; --k) v += w[k]*(p[k]-p[-k]);
                } else {
                    for (int k=r; k>0; --k) v += w[k]*(p[k]+p[-k]);
                }
                dest[line*count+j] = v;
            }
        }
        return;
    }
    for (int line=0; line<lines; ++line) {
        const double* in = src.data()+line*n*stride;
        for (int j=0; j<count; ++j) {
            const int pos = start+j;
            double* dst = dest.data()+(line*count+j)*stride;
            for (int i=0; i<stride; ++i) dst[i] = w[0]*in[pos*stride+i];
            for (int k=r; k>0; --k) {
                const double* lo = in+reflect(pos-k,n)*stride;
                const double* hi = in+reflect(pos+k,n)*stride;
                if (order == 1) {
                    for (int i=0; i<stride; ++i) dst[i] += w[k]*(hi[i]-lo[i]);
                } else {
                    for (int i=0; i<stride; ++i) dst[i] += w[k]*(hi[i]+lo[i]);
                }
            }
        }
    }
}
} // namespace frangi_detail

// Compute a single physical scale on a normalized source block in XYZ
// C order. sigma is in voxels on each axis; gamma uses the normalized
// intensity units. The optional ROI has output shape and gates scores
// only. Include a full four-sigma halo except at true image boundaries.
inline std::vector<float> frangi_block(
        std::span<const double> data, Shape shape, Shape start, Shape extent,
        Vec sigma, bool bright, double gamma, std::span<const std::uint8_t> roi = {}) {
    using namespace frangi_detail;
    const auto size = volume_size(extent);
    if (size > 524288 || volume_size(shape) != data.size() ||
            (!roi.empty() && roi.size() != size) || !std::isfinite(gamma) || gamma <= 0)
        throw std::invalid_argument("invalid Frangi block, ROI or gamma");
    for (int i=0; i<3; ++i) {
        if (shape[i] > 258 || extent[i] > 128 || extent[i] > shape[i] ||
                start[i] > shape[i]-extent[i])
            throw std::invalid_argument("invalid Frangi block dimensions");
    }
    const Kernels kx(sigma[0]), ky(sigma[1]), kz(sigma[2]);
    for (double value : data)
        if (!(std::abs(value) <= 1)) throw std::invalid_argument("expected finite normalized intensities");
    for (auto flag : roi)
        if (flag > 1) throw std::invalid_argument("expected a binary ROI");

    // Share the three x passes and reuse workspace across the six
    // components. The response never requires a [voxel,3,3] allocation.
    std::vector<double> x, xy;
    std::array<std::vector<double>, 6> h;
    const Shape xs{extent[0],shape[1],shape[2]}, xys{extent[0],extent[1],shape[2]};
    int component = 0;
    for (int dx=0; dx<=2; ++dx) {
        along(data,x,shape,0,int(start[0]),int(extent[0]),kx,dx);
        for (int dy=0; dy<=2-dx; ++dy) {
            along(x,xy,xs,1,int(start[1]),int(extent[1]),ky,dy);
            along(xy,h[component++],xys,2,int(start[2]),int(extent[2]),kz,2-dx-dy);
        }
    }
    std::vector<float> out(size);
    std::size_t i = 0;
    for (std::size_t a=0; a<extent[0]; ++a) {
        for (std::size_t b=0; b<extent[1]; ++b) {
            auto base = ((a+start[0])*shape[1]+b+start[1])*shape[2]+start[2];
            for (std::size_t c=0; c<extent[2]; ++c, ++i) {
                if (!roi.empty() && !roi[i]) continue;
                const double floor = 64*eps*std::abs(data[base+c]);
                // The derivative loops generate zz, yz, yy, xz, xy, xx.
                auto value = [&](int j) { return std::abs(h[j][i]) < floor ? 0. : h[j][i]; };
                out[i] = score(value(5),value(2),value(0),value(4),value(3),value(1),bright,gamma);
            }
        }
    }
    return out;
}
} // namespace eonmed
