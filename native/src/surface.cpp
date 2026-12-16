#include <eonmed/surface.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cstring>

namespace py=pybind11;
using namespace eonmed;
template<class T> using Buffer=py::array_t<T,py::array::c_style|py::array::forcecast>;

template<class T,std::size_t N>
static std::vector<std::array<T,N>> rows(const Buffer<T>& input) {
    if(input.ndim()!=2 || input.shape(1)!=N || input.shape(0)==0)
        throw std::invalid_argument("invalid mesh buffer");
    static_assert(sizeof(std::array<T,N>)==N*sizeof(T));
    std::vector<std::array<T,N>> values(input.shape(0));
    std::memcpy(values.data(),input.data(),input.nbytes());
    return values;
}

template<class T,std::size_t N>
static py::array_t<T> output(const std::vector<std::array<T,N>>& values) {
    static_assert(sizeof(std::array<T,N>)==N*sizeof(T));
    py::array_t<T> result({py::ssize_t(values.size()),py::ssize_t(N)});
    std::memcpy(result.mutable_data(),values.data(),result.nbytes());
    return result;
}

void bind_surface(py::module_& m) {
    m.def("binary_surface",[](Buffer<std::uint8_t> field,const Stencils& cases) {
        if(field.ndim()!=3) throw std::invalid_argument("expected 3D mask");
        Shape dims{std::size_t(field.shape(0)),std::size_t(field.shape(1)),std::size_t(field.shape(2))};
        std::span<const std::uint8_t> input(field.data(),field.size());
        Mesh result;
        {
            py::gil_scoped_release release;
            result=binary_surface(input,dims,cases);
        }
        return py::make_tuple(output(result.points),output(result.faces));
    });
    m.def("cut",[](Buffer<double> points,Buffer<std::int64_t> faces,Vec origin,Vec normal) {
        Mesh input{rows<double,3>(points),rows<std::int64_t,3>(faces)},result;
        {
            py::gil_scoped_release release;
            result=cut(input,origin,normal);
        }
        return py::make_tuple(output(result.points),output(result.faces));
    });
    m.def("smooth",[](Buffer<double> points,Buffer<std::int64_t> faces,int cycles) {
        Mesh input{rows<double,3>(points),rows<std::int64_t,3>(faces)};
        std::vector<Vec> p;
        {
            py::gil_scoped_release release;
            p=smooth(input,cycles);
        }
        return output(p);
    });
    m.def("cap",[](Buffer<double> xy) {
        auto points=rows<double,2>(xy);
        std::vector<Face> faces;
        {
            py::gil_scoped_release release;
            faces=triangulate(points);
        }
        return output(faces);
    });
}
