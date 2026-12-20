#pragma once
#include <cstdint>
#include <eonmed/image.hpp>
#include <pybind11/numpy.h>

namespace eonmed {
namespace py = pybind11;

// The callback holds the GIL on entry. Borrow pointers and allocate Python
// outputs before releasing it for a numerical kernel.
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
        else throw std::invalid_argument("unsupported native volume dtype");
    } else run.template operator()<double>(py::array_t<double, py::array::c_style | py::array::forcecast>(data));
}
} // namespace eonmed
