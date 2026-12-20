#include <eonmed/slab.hpp>
#include <eonmed/resample.hpp>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace eonmed;

namespace {
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::ssize_t;

void check_points(const Array& a) {
    if (a.ndim()!=2 || a.shape(1)!=3 || reinterpret_cast<std::uintptr_t>(a.data())%alignof(double))
        throw std::invalid_argument("expected aligned coordinate triples");
}

// Scan lines can convert uncommon scalar types to double. A nearest
// resampling must preserve every bit of an integer segmentation ID.
template<bool Exact, class F>
void visit_volume(const py::array& data, F compute) {
    if (data.ndim()!=3 || !(data.flags() & py::array::c_style))
        throw std::invalid_argument("expected contiguous xyz volume");
    Shape shape{std::size_t(data.shape(0)), std::size_t(data.shape(1)), std::size_t(data.shape(2))};
    auto run = [&]<class T>(const py::array& src) {
        const auto raw = static_cast<const T*>(src.data());
        if (reinterpret_cast<std::uintptr_t>(raw)%alignof(T))
            throw std::invalid_argument("unaligned volume");
        std::span<const T> values(raw, std::size_t(src.size()));
        compute(values, shape);
    };
    auto dtype = data.dtype();
    if (dtype.equal(py::dtype::of<double>())) run.template operator()<double>(data);
    else if (dtype.equal(py::dtype::of<float>())) run.template operator()<float>(data);
    else if (dtype.equal(py::dtype::of<std::int16_t>())) run.template operator()<std::int16_t>(data);
    else if (dtype.equal(py::dtype::of<std::uint16_t>())) run.template operator()<std::uint16_t>(data);
    else if (dtype.equal(py::dtype::of<std::uint8_t>())) run.template operator()<std::uint8_t>(data);
    else if constexpr (Exact) {
        if (dtype.equal(py::dtype::of<std::int8_t>())) run.template operator()<std::int8_t>(data);
        else if (dtype.equal(py::dtype::of<std::int32_t>())) run.template operator()<std::int32_t>(data);
        else if (dtype.equal(py::dtype::of<std::uint32_t>())) run.template operator()<std::uint32_t>(data);
        else if (dtype.equal(py::dtype::of<std::int64_t>())) run.template operator()<std::int64_t>(data);
        else if (dtype.equal(py::dtype::of<std::uint64_t>())) run.template operator()<std::uint64_t>(data);
        else throw std::invalid_argument("unsupported native resampling dtype");
    } else run.template operator()<double>(Array(data));
}

template<class F>
void with_volume(const py::array& data, F compute) {
    visit_volume<false>(data, [&](auto values, Shape shape) {
        py::gil_scoped_release release;
        compute(values, shape);
    });
}

py::array resample_affine(const py::array& data, Shape output_shape, Matrix matrix,
                          Vec offset, int order, py::object fill, double tolerance) {
    const AffineGrid grid{output_shape, matrix, offset, tolerance};
    const auto size = grid.checked_size();
    if (size > 128000000 || (order != 0 && order != 1))
        throw std::invalid_argument("invalid native resampling size or order");
    py::array result;
    visit_volume<true>(data, [&]<class T>(std::span<const T> values, Shape shape) {
        if (volume_size(shape) != values.size()) throw std::invalid_argument("invalid source size");
        if (order == 0) {
            const T background = fill.cast<T>();
            py::array_t<T> out(output_shape);
            std::span<T> dst(out.mutable_data(), size);
            {
                py::gil_scoped_release release;
                resample_nearest(values, shape, grid, dst, background);
            }
            result = std::move(out);
        } else {
            const double background = fill.cast<double>();
            py::array_t<double> out(output_shape);
            std::span<double> dst(out.mutable_data(), size);
            {
                py::gil_scoped_release release;
                resample_linear(values, shape, grid, dst, background);
            }
            result = std::move(out);
        }
    });
    return result;
}

py::array_t<double> linear(const py::array& data, const Array& coordinates) {
    check_points(coordinates);
    auto p = coordinates.unchecked<2>();
    py::array_t<double> result(p.shape(0));
    auto out = result.mutable_data();
    with_volume(data, [&](auto values, Shape shape) {
        Volume volume(values, shape);
        for (Index i=0; i<p.shape(0); ++i) out[i] = volume.linear({p(i,0), p(i,1), p(i,2)});
    });
    return result;
}

struct Rays {
    const double *points, *directions;
    Index count;
    std::span<const double> offsets;
    Rays(const Array& a, const Array& d, const Array& t)
        : points(a.data()), directions(d.data()), count(a.shape(0)) {
        if (count!=d.shape(0) || t.ndim()!=1 || t.size()<1 || count>4000000/t.size() ||
            reinterpret_cast<std::uintptr_t>(t.data())%alignof(double))
            throw std::invalid_argument("invalid scan lines");
        offsets = {t.data(), std::size_t(t.size())};
    }
    Vec point(Index i) const { return {points[3*i], points[3*i+1], points[3*i+2]}; }
    Vec direction(Index i) const { return {directions[3*i], directions[3*i+1], directions[3*i+2]}; }
};

py::tuple scan(const py::array& data, const Array& a, const Array& d, const Array& t,
               Vec origin, Matrix inverse, double tol) {
    check_points(a);
    check_points(d);
    const Rays rays(a, d, t);
    py::array_t<double> samples({rays.count, t.size()});
    py::array_t<bool> valid({rays.count, t.size()});
    auto out = samples.mutable_data();
    auto keep = valid.mutable_data();
    with_volume(data, [&](auto values, Shape shape) {
        RaySampler sampler(values, shape, origin, inverse, tol);
        for (Index i=0; i<rays.count; ++i) {
            const Vec point = rays.point(i), direction = rays.direction(i);
            for (double offset : rays.offsets) {
                const double v = sampler.sample(point, direction, offset);
                *out++ = v;
                *keep++ = !std::isnan(v);
            }
        }
    });
    return py::make_tuple(samples, valid);
}

py::tuple project_slab(const py::array& data, const Array& a, const Array& d, const Array& t,
                       Vec origin, Matrix inverse, double tol, const std::string& name,
                       double cancellation_scale) {
    check_points(a);
    check_points(d);
    const Rays rays(a, d, t);
    const auto mode = name=="mip" ? Projection::mip : name=="minip" ? Projection::minip :
                      name=="mean" ? Projection::mean : throw std::invalid_argument("invalid projection");
    const SlabProjection project(rays.offsets, mode, cancellation_scale);
    py::array_t<double> samples(rays.count), peaks(mode==Projection::mean ? 0 : rays.count);
    py::array_t<std::uint16_t> counts(rays.count);
    py::array_t<bool> center(rays.count);
    auto out = samples.mutable_data();
    auto peak = peaks.mutable_data();
    auto count = counts.mutable_data();
    auto inside = center.mutable_data();
    with_volume(data, [&](auto values, Shape shape) {
        RaySampler sampler(values, shape, origin, inverse, tol);
        for (Index i=0; i<rays.count; ++i) {
            const auto pixel = project(sampler, rays.point(i), rays.direction(i));
            out[i] = pixel.intensity;
            count[i] = pixel.valid_count;
            inside[i] = pixel.center_valid;
            if (mode!=Projection::mean) peak[i] = pixel.peak_offset_mm;
        }
    });
    if (mode==Projection::mean) return py::make_tuple(samples, counts, center, py::none());
    return py::make_tuple(samples, counts, center, peaks);
}
} // namespace

void bind_sampling(py::module_& m) {
    m.def("resample_affine", &resample_affine, py::arg("data").noconvert(),
          py::arg("shape"), py::arg("matrix"), py::arg("offset"), py::arg("order"),
          py::arg("fill"), py::arg("tolerance"));
    m.def("linear", &linear);
    m.def("scan", &scan);
    m.def("project_slab", &project_slab);
}
