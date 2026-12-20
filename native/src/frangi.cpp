#include <eonmed/frangi.hpp>
#include <eonmed/hysteresis.hpp>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace eonmed;

namespace {
template<class T>
std::span<const T> buffer(const py::array& a) {
    if (a.ndim() != 3 || !a.dtype().is(py::dtype::of<T>()) ||
        !(a.flags() & py::array::c_style) || reinterpret_cast<uintptr_t>(a.data())%alignof(T))
        throw std::invalid_argument("expected an aligned C-contiguous 3D array of the declared type");
    return {static_cast<const T*>(a.data()), std::size_t(a.size())};
}

Shape shape_of(const py::array& a) {
    return {std::size_t(a.shape(0)),std::size_t(a.shape(1)),std::size_t(a.shape(2))};
}

py::array_t<float> block(const py::array& data, Shape start, Shape shape, Vec sigmas,
                         bool bright, double gamma, py::object roi) {
    const auto values = buffer<double>(data);
    const auto input_shape = shape_of(data);
    std::span<const std::uint8_t> selected;
    if (!roi.is_none()) {
        if (!py::isinstance<py::array>(roi)) throw std::invalid_argument("expected ROI array");
        auto mask = py::reinterpret_borrow<py::array>(roi);
        selected = buffer<std::uint8_t>(mask);
        if (shape_of(mask) != shape) throw std::invalid_argument("ROI must match output shape");
    }
    std::vector<float> scores;
    {
        py::gil_scoped_release release;
        scores = frangi_block(values, input_shape, start, shape, sigmas, bright, gamma, selected);
    }
    py::array_t<float> out(shape);
    std::copy(scores.begin(), scores.end(), out.mutable_data());
    return out;
}

py::array candidates(const py::array& response, float low, float high, py::object seeds) {
    const auto values = buffer<float>(response);
    const auto shape = shape_of(response);
    if (volume_size(shape) > 128000000)
        throw std::invalid_argument("volume too large, crop the input");
    std::vector<Shape> indices;
    if (!seeds.is_none()) {
        if (!py::isinstance<py::sequence>(seeds) || !py::len(seeds) || py::len(seeds) > 1024)
            throw std::invalid_argument("expected one to 1024 seed triples");
        try {
            indices = seeds.cast<std::vector<Shape>>();
        } catch (const py::cast_error&) {
            throw std::invalid_argument("expected nonnegative integer seed triples");
        }
    }
    py::array_t<std::uint8_t> out(shape);
    std::span<std::uint8_t> mask(out.mutable_data(), values.size());
    {
        py::gil_scoped_release release;
        candidate_mask(values, shape, low, high, mask, indices);
    }
    return out.view("bool");
}
} // namespace

void bind_frangi(py::module_& m) {
    m.def("frangi_block", &block, py::arg("data").noconvert(), py::arg("start"),
          py::arg("shape"), py::arg("sigmas"), py::arg("bright").noconvert(),
          py::arg("gamma"), py::arg("roi")=py::none());
    m.def("candidate_mask", &candidates, py::arg("response").noconvert(),
          py::arg("low"), py::arg("high"), py::arg("seeds")=py::none());
}
