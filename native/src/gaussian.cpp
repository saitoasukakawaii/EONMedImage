#include <eonmed/gaussian.hpp>
#include "volume_dispatch.hpp"
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {
py::array_t<double> gaussian_volume(const py::array& data, eonmed::Vec sigma_voxels) {
    py::array_t<double> result;
    eonmed::visit_volume<true>(data, [&](auto values, eonmed::Shape shape) {
        const auto size = eonmed::volume_size(shape);
        if (size > 128000000 || size != values.size())
            throw std::invalid_argument("invalid Gaussian input dimensions");
        result = py::array_t<double>(shape);
        std::span<double> output(result.mutable_data(), size);
        py::gil_scoped_release release;
        eonmed::gaussian(values, shape, sigma_voxels, output);
    });
    return result;
}
} // namespace

void bind_gaussian(py::module_& m) {
    m.def("gaussian", &gaussian_volume, py::arg("data").noconvert(), py::arg("sigma_voxels"));
}
