#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <eonmed/sections.hpp>
#include <eonmed/skeleton.hpp>

namespace py=pybind11;
using namespace eonmed;
using ByteArray=py::array_t<std::uint8_t,py::array::forcecast|py::array::c_style>;

static py::tuple routes(ByteArray mask,Vec spacing,Shape source,std::vector<Shape> targets) {
    if(mask.ndim()!=3) throw std::invalid_argument("expected a 3D mask");
    Shape dims{std::size_t(mask.shape(0)),std::size_t(mask.shape(1)),std::size_t(mask.shape(2))};
    auto flatten=[&](Shape p) {
        for(int k=0;k<3;++k)
            if(p[k]>=dims[k]) throw std::invalid_argument("seed outside grid");
        return (p[0]*dims[1]+p[1])*dims[2]+p[2];
    };
    const auto root=flatten(source);
    std::vector<std::size_t> ends;
    for(auto t:targets) ends.push_back(flatten(t));
    Mask bytes(mask.data(),std::size_t(mask.size()));
    py::array_t<double> field({mask.shape(0),mask.shape(1),mask.shape(2)});
    std::span<double> radius(field.mutable_data(),bytes.size());
    std::vector<std::vector<std::size_t>> lines;
    {
        py::gil_scoped_release release;
        clearance(bytes,dims,spacing,radius);
        lines=shortest_paths(radius,dims,spacing,root,ends);
    }
    py::list paths;
    for(const auto& line:lines) {
        py::array_t<py::ssize_t> ids(py::ssize_t(line.size()));
        std::copy(line.begin(),line.end(),ids.mutable_data());
        paths.append(ids);
    }
    return py::make_tuple(field,paths);
}

static py::array_t<double> boundary(ByteArray mask) {
    if(mask.ndim()!=2 || mask.shape(0)>513 || mask.shape(1)>513)
        throw std::invalid_argument("invalid section dimensions");
    auto line=trace_boundary({mask.data(),std::size_t(mask.size())},
                             int(mask.shape(0)),int(mask.shape(1)));
    py::array_t<double> result({py::ssize_t(line.size()),py::ssize_t(2)});
    auto out=result.mutable_unchecked<2>();
    for(std::size_t i=0;i<line.size();++i) {
        out(i,0)=line[i][0];
        out(i,1)=line[i][1];
    }
    return result;
}

using DoubleArray=py::array_t<double,py::array::c_style|py::array::forcecast>;

// The profile uses half-voxel support, unlike the intensity sampler.
// A partially out-of-domain plane has no valid measurements.
static py::object label_plane(ByteArray labels,DoubleArray coordinates) {
    if(labels.ndim()!=3 || coordinates.ndim()!=3 || coordinates.shape(2)!=3 ||
       coordinates.shape(0)>513 || coordinates.shape(1)>513 ||
       reinterpret_cast<std::uintptr_t>(coordinates.data())%alignof(double))
        throw std::invalid_argument("invalid section data");
    auto xyz=coordinates.unchecked<3>();
    auto data=labels.unchecked<3>();
    py::array_t<std::uint8_t> plane({xyz.shape(0),xyz.shape(1)});
    auto out=plane.mutable_unchecked<2>();
    for(int i=0;i<xyz.shape(0);++i) for(int j=0;j<xyz.shape(1);++j) {
        Shape index{};
        for(int k=0;k<3;++k) {
            double v=std::floor(xyz(i,j,k)+.5);
            if(!(v>=0 && v<data.shape(k))) return py::none();
            index[k]=std::size_t(v);
        }
        out(i,j)=data(index[0],index[1],index[2]);
    }
    return plane;
}

static py::array_t<double> propagate(DoubleArray base,DoubleArray arc,
                                      std::vector<int> keys,DoubleArray shifts) {
    if(base.ndim()!=3 || base.shape(0)<2 || base.shape(0)>64 ||
       base.shape(1)<3 || base.shape(1)>256 || base.shape(2)!=2 ||
       arc.ndim()!=1 || arc.size()!=base.shape(0) || keys.empty() ||
       shifts.ndim()!=3 || shifts.shape(0)!=py::ssize_t(keys.size()) ||
       shifts.shape(1)!=base.shape(1) || shifts.shape(2)!=2)
        throw std::invalid_argument("invalid anchor dimensions");
    for(auto a:{&arc,&base,&shifts})
        if(reinterpret_cast<std::uintptr_t>(a->data())%alignof(double))
            throw std::invalid_argument("unaligned anchor data");
    auto s=arc.unchecked<1>();
    for(int i=0;i<arc.size();++i)
        if(!std::isfinite(s(i)) || (i && !(s(i)>s(i-1))))
            throw std::invalid_argument("non-increasing path distance");
    int last=-1;
    for(int k:keys) {
        if(k<=last || k>=arc.size()) throw std::invalid_argument("invalid anchor order");
        last=k;
    }
    py::array_t<double> result({base.shape(0),base.shape(1),py::ssize_t(2)});
    const auto width=base.shape(1)*2;
    for(int i=0;i<arc.size();++i) {
        std::size_t hi=std::lower_bound(keys.begin(),keys.end(),i)-keys.begin();
        auto lo=hi==0 ? 0 : hi-1;
        hi=std::min(hi,keys.size()-1);
        double t=hi==lo ? 0. : (s(i)-s(keys[lo]))/(s(keys[hi])-s(keys[lo]));
        for(int j=0;j<width;++j) {
            auto delta=(1.-t)*shifts.data()[lo*width+j]+t*shifts.data()[hi*width+j];
            auto value=base.data()[i*width+j]+delta;
            if(!std::isfinite(value)) throw std::invalid_argument("nonfinite correction");
            result.mutable_data()[i*width+j]=value;
        }
    }
    return result;
}

void bind_vascular(py::module_& m) {
    m.def("skeleton_edges",[](ByteArray mask) {
        if(mask.ndim()!=3) throw std::invalid_argument("expected 3D skeleton");
        Shape dims{std::size_t(mask.shape(0)),std::size_t(mask.shape(1)),std::size_t(mask.shape(2))};
        Mask data(mask.data(),std::size_t(mask.size()));
        py::gil_scoped_release release;
        return skeleton_edges(data,dims);
    });
    m.def("label_plane",&label_plane);
    m.def("boundary",&boundary);
    m.def("propagate",&propagate);
    m.def("routes",&routes);
}
