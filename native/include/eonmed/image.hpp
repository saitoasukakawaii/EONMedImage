#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace eonmed {
using Vec = std::array<double,3>;
using Shape = std::array<std::size_t,3>;
using Matrix = std::array<Vec,3>;

inline double dot(Vec a, Vec b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
inline Vec subtract(Vec a, Vec b) {
    return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}
inline Vec multiply(const Matrix& m, Vec p) {
    return {dot(m[0],p),dot(m[1],p),dot(m[2],p)};
}
inline bool finite(Vec p) {
    return std::all_of(p.begin(),p.end(),[](double x){ return std::isfinite(x); });
}
inline std::size_t volume_size(Shape shape) {
    std::size_t n=1;
    for (auto d:shape) {
        if (!d || n>std::numeric_limits<std::ptrdiff_t>::max()/sizeof(double)/d)
            throw std::invalid_argument("invalid volume dimensions");
        n*=d;
    }
    return n;
}

namespace image_detail {
// Each pair is already multiplied by its axis stride. Callers check the
// voxel-center domain before building the cell.
struct Axis {
    std::size_t lo, hi;
    double t;
};

template<bool Magnitude=false, class T>
inline double trilinear(std::span<const T> data, Axis x, Axis y, Axis z) {
    auto read=[&](std::size_t i) {
        double v=double(data[i]);
        if constexpr (Magnitude) return std::abs(v);
        return v;
    };
    auto along_z=[&](std::size_t i) {
        return read(i+z.lo)*(1-z.t) + read(i+z.hi)*z.t;
    };
    auto along_y=[&](std::size_t i) {
        return along_z(i+y.lo)*(1-y.t) + along_z(i+y.hi)*y.t;
    };
    double value=along_y(x.lo)*(1-x.t) + along_y(x.hi)*x.t;
    if (!std::isfinite(value)) throw std::invalid_argument("nonfinite sample");
    return value;
}
} // namespace image_detail

// XYZ C order. Host owns voxel memory for the entire call.
template<class T> class Volume {
    std::span<const T> data;
    Shape shape;
public:
    Volume(std::span<const T> values, Shape dims):data(values),shape(dims) {
        if (volume_size(shape)!=data.size()) throw std::invalid_argument("voxel count mismatch");
    }
    double linear(Vec p) const { return interpolate<false>(p); }
    // Weighted magnitude bounds cancellation at this position only.
    double linear_magnitude(Vec p) const { return interpolate<true>(p); }
private:
    template<bool Magnitude> double interpolate(Vec p) const {
        if (!finite(p)) throw std::invalid_argument("nonfinite coordinates");
        const Shape stride{shape[1]*shape[2], shape[2], 1};
        image_detail::Axis axis[3];
        for (int k=0;k<3;++k) {
            if (p[k]<0 || p[k]>double(shape[k]-1)) throw std::out_of_range("outside voxel centers");
            const auto base=std::min(std::size_t(p[k]),shape[k]-1);
            axis[k]={base*stride[k], std::min(base+1,shape[k]-1)*stride[k], p[k]-double(base)};
        }
        return image_detail::trilinear<Magnitude>(data, axis[0], axis[1], axis[2]);
    }
};

inline bool in_stroke(Vec delta, const Matrix& matrix, Vec segment, double radius) {
    auto p=multiply(matrix,delta);
    double length2=dot(segment,segment);
    double t=length2>0 ? std::clamp(dot(p,segment)/length2,0.,1.) : 0.;
    for (int k=0;k<3;++k) p[k]=(p[k]-segment[k]*t)/radius;
    return dot(p,p)<=1+32*std::numeric_limits<double>::epsilon();
}
} // namespace eonmed
