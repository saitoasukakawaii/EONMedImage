#include "volume_dispatch.hpp"
#include <eonmed/region_grow.hpp>
#include <pybind11/stl.h>
#include <vector>

namespace py = pybind11;

namespace {
py::array grow(const py::array& data, py::object seeds, py::object low, py::object high) {
    py::array result;
    eonmed::visit_volume<true>(data, [&]<class T>(std::span<const T> values, eonmed::Shape shape) {
        constexpr std::size_t limit = 128000000;
        if (eonmed::volume_size(shape) != values.size() || values.size() > limit)
            throw std::invalid_argument("invalid source size");
        if (!py::isinstance<py::sequence>(seeds) || py::len(seeds) > limit)
            throw std::invalid_argument("expected a bounded sequence of seed triples");
        std::vector<eonmed::Shape> indices;
        try {
            indices = seeds.cast<std::vector<eonmed::Shape>>();
        } catch (const py::cast_error&) {
            throw std::invalid_argument("expected nonnegative integer seed triples");
        }
        if (indices.empty()) throw std::invalid_argument("at least one seed required");
        T lower, upper;
        try {
            lower = low.cast<T>();
            upper = high.cast<T>();
        } catch (const py::cast_error&) {
            throw std::invalid_argument("thresholds must be representable in the source type");
        }
        py::array_t<std::uint8_t> out(shape);
        std::span<std::uint8_t> mask(out.mutable_data(), values.size());
        {
            py::gil_scoped_release release;
            eonmed::region_grow(values, shape, indices, lower, upper, mask);
        }
        result = out.view("bool");
    });
    return result;
}
} // namespace

void bind_region_grow(py::module_& m) {
    m.def("region_grow", &grow, py::arg("data").noconvert(), py::arg("seeds"),
          py::arg("low"), py::arg("high"));
}
