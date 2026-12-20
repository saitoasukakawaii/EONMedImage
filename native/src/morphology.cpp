#include <eonmed/morphology.hpp>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace eonmed;

namespace {
struct BinaryVolume {
    Shape shape;
    Mask mask;
    explicit BinaryVolume(const py::array& data) {
        if (data.ndim()!=3 || !(data.flags() & py::array::c_style) ||
            !data.dtype().equal(py::dtype::of<std::uint8_t>()))
            throw std::invalid_argument("expected a C-contiguous 3D uint8 mask");
        shape = {std::size_t(data.shape(0)), std::size_t(data.shape(1)), std::size_t(data.shape(2))};
        if (volume_size(shape) > 128000000) throw std::invalid_argument("crop the input mask");
        mask = {static_cast<const std::uint8_t*>(data.data()), std::size_t(data.size())};
    }
};

py::array_t<double> distance(const py::array& data, Vec spacing, const std::string& name) {
    const BinaryVolume src(data);
    const auto mode = name=="inside" ? DistanceMode::inside :
                      name=="outside" ? DistanceMode::outside :
                      name=="signed" ? DistanceMode::signed_distance :
                      throw std::invalid_argument("unknown distance mode");
    py::array_t<double> result(src.shape);
    std::span<double> output(result.mutable_data(), src.mask.size());
    {
        py::gil_scoped_release release;
        distance_map(src.mask, src.shape, spacing, mode, output);
    }
    return result;
}

py::array morphology(const py::array& data, Vec spacing, const std::string& name, double radius) {
    const BinaryVolume src(data);
    const auto op = name=="dilate" ? Morphology::dilate : name=="erode" ? Morphology::erode :
                    name=="open" ? Morphology::open : name=="close" ? Morphology::close :
                    throw std::invalid_argument("unknown morphology operation");
    py::array_t<std::uint8_t> result(src.shape);
    std::span<std::uint8_t> output(result.mutable_data(), src.mask.size());
    {
        py::gil_scoped_release release;
        binary_morphology(src.mask, src.shape, spacing, op, radius, output);
    }
    return result.view("bool");
}
} // namespace

void bind_morphology(py::module_& m) {
    m.def("distance_transform", &distance, py::arg("mask").noconvert(), py::arg("spacing"),
          py::arg("mode")="inside");
    m.def("binary_morphology", &morphology, py::arg("mask").noconvert(), py::arg("spacing"),
          py::arg("operation"), py::arg("radius_mm"));
}
