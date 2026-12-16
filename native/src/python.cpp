#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <eonmed/bvh.hpp>
#include <eonmed/geometry.hpp>

namespace py=pybind11;
using namespace eonmed;
using Array=py::array_t<double,py::array::c_style|py::array::forcecast>;
using Index=py::ssize_t;

static void check_rows(const Array& a, int cols) {
    if(a.ndim()!=2 || a.shape(1)!=cols || reinterpret_cast<std::uintptr_t>(a.data())%alignof(double))
        throw std::invalid_argument("expected aligned coordinate rows");
}

template<class T> static void sample(const py::array& data,const Array& coords,double* out) {
    auto raw=static_cast<const T*>(data.data());
    if(reinterpret_cast<std::uintptr_t>(raw)%alignof(T)) throw std::invalid_argument("unaligned data");
    Volume<T> volume({raw,std::size_t(data.size())},
        {std::size_t(data.shape(0)),std::size_t(data.shape(1)),std::size_t(data.shape(2))});
    auto p=coords.unchecked<2>();
    py::gil_scoped_release release;
    for(Index i=0;i<p.shape(0);++i) out[i]=volume.linear({p(i,0),p(i,1),p(i,2)});
}

static py::array_t<double> linear(py::array data,Array coords) {
    check_rows(coords,3);
    if(data.ndim()!=3 || !(data.flags()&py::array::c_style))
        throw std::invalid_argument("expected contiguous xyz volume");
    py::array_t<double> result(coords.shape(0));
    auto out=result.mutable_data();
    auto dtype=data.dtype();
    if(dtype.is(py::dtype::of<double>())) sample<double>(data,coords,out);
    else if(dtype.is(py::dtype::of<float>())) sample<float>(data,coords,out);
    else if(dtype.is(py::dtype::of<std::int16_t>())) sample<std::int16_t>(data,coords,out);
    else if(dtype.is(py::dtype::of<std::uint16_t>())) sample<std::uint16_t>(data,coords,out);
    else if(dtype.is(py::dtype::of<std::uint8_t>())) sample<std::uint8_t>(data,coords,out);
    else {
        Array values(data);
        sample<double>(values,coords,out);
    }
    return result;
}

static py::array_t<bool> stroke(Shape shape,Vec start,Matrix matrix,Vec segment,double radius) {
    if(volume_size(shape)>16000000 || !finite(start)||!finite(segment)||!std::isfinite(radius)||radius<=0)
        throw std::invalid_argument("invalid stroke");
    for(auto row:matrix) if(!finite(row)) throw std::invalid_argument("invalid affine");
    py::array_t<bool> result({Index(shape[0]),Index(shape[1]),Index(shape[2])});
    auto out=result.mutable_data();
    {
        py::gil_scoped_release release;
        for(std::size_t x=0;x<shape[0];++x)
            for(std::size_t y=0;y<shape[1];++y)
                for(std::size_t z=0;z<shape[2];++z)
                    *out++=in_stroke({x-start[0],y-start[1],z-start[2]},matrix,segment,radius);
    }
    return result;
}

static std::vector<Box> bounds(const Array& lo,const Array& hi,int dim) {
    check_rows(lo,dim);
    check_rows(hi,dim);
    if(lo.shape(0)!=hi.shape(0)) throw std::invalid_argument("bounds mismatch");
    std::vector<Box> boxes(std::size_t(lo.shape(0)));
    for(Index i=0;i<lo.shape(0);++i) {
        std::copy_n(lo.data(i,0),dim,boxes[i].lo.begin());
        std::copy_n(hi.data(i,0),dim,boxes[i].hi.begin());
    }
    return boxes;
}

static py::array_t<Index> pairs(Array low,Array high,Array target_low,Array target_high,
                                bool same,std::size_t limit) {
    auto queries=bounds(low,high,3);
    auto boxes=bounds(target_low,target_high,3);
    std::vector<Index> indices;
    {
        py::gil_scoped_release release;
        Tree tree(std::move(boxes));
        for(std::size_t i=0;i<queries.size();++i) {
            for(auto j:tree.query(queries[i])) {
                if(same && i>=j) continue;
                if(indices.size()/2>=limit) throw std::invalid_argument("Too many candidate pairs. Shorten the station range.");
                indices.push_back(Index(i));
                indices.push_back(Index(j));
            }
        }
    }
    py::array_t<Index> result({Index(indices.size()/2),Index(2)});
    std::copy(indices.begin(),indices.end(),result.mutable_data());
    return result;
}

static std::vector<std::vector<std::size_t>> picks(Array low,Array high,Array pixels) {
    check_rows(pixels,2);
    auto p=pixels.unchecked<2>();
    auto boxes=bounds(low,high,2);
    std::vector<std::vector<std::size_t>> out;
    if(p.shape(0)>256) throw std::invalid_argument("stroke too long");
    {
        py::gil_scoped_release release;
        Tree tree(std::move(boxes));
        std::size_t total=0;
        for(Index i=0;i<p.shape(0);++i) {
            Vec q{p(i,0),p(i,1),0};
            out.push_back(tree.query({q,q}));
            total+=out.back().size();
            if(total>4000000) throw std::invalid_argument("Too many stroke candidates. Shorten the stroke.");
        }
    }
    return out;
}

static py::array_t<double> arc_length(Array points) {
    check_rows(points,3);
    auto p=points.unchecked<2>();
    py::array_t<double> result(p.shape(0));
    auto out=result.mutable_data();
    double s=0;
    for(Index i=0;i<p.shape(0);++i) {
        if(i) {
            Vec d{p(i,0)-p(i-1,0),p(i,1)-p(i-1,1),p(i,2)-p(i-1,2)};
            s+=std::sqrt(dot(d,d));
        }
        out[i]=s;
    }
    return result;
}

static py::array_t<bool> sat(Array a,Array b,double tolerance) {
    for(const auto* t:{&a,&b})
        if(t->ndim()!=3 || t->shape(1)!=3 || t->shape(2)!=3 ||
           reinterpret_cast<std::uintptr_t>(t->data())%alignof(double))
            throw std::invalid_argument("expected triangle arrays");
    if(a.shape(0)!=b.shape(0)||!std::isfinite(tolerance)||tolerance<0)
        throw std::invalid_argument("invalid contact batch");
    py::array_t<bool> result(a.shape(0));
    auto out=result.mutable_data();
    auto x=a.data(), y=b.data();
    auto count=a.shape(0);
    {
        py::gil_scoped_release release;
        for(Index i=0;i<count;++i) {
            Triangle u,v;
            for(int j=0;j<3;++j) {
                std::copy_n(x+9*i+3*j,3,u[j].begin());
                std::copy_n(y+9*i+3*j,3,v[j].begin());
                if(!finite(u[j])||!finite(v[j])) throw std::invalid_argument("nonfinite triangle");
            }
            out[i]=contact(u,v,tolerance);
        }
    }
    return result;
}

static std::size_t shift(Array a,Array b) {
    if(a.ndim()!=2 || a.shape(1)<2 || a.shape(1)>3) throw std::invalid_argument("invalid ring");
    check_rows(a,int(a.shape(1)));
    check_rows(b,int(a.shape(1)));
    return align_ring({a.data(),std::size_t(a.size())},{b.data(),std::size_t(b.size())},a.shape(1));
}

static py::array_t<Index> stitch(Index stations,Index count) {
    if(stations<2 || stations>64 || count<3 || count>256)
        throw std::invalid_argument("invalid track dimensions");
    Index half=(stations-1)*count;
    py::array_t<Index> faces({2*half,Index(3)});
    auto f=faces.mutable_unchecked<2>();
    for(Index i=0;i<half;++i) {
        Index j=(i+1)%count ? i+1 : i+1-count;
        f(i,0)=i; f(i,1)=j; f(i,2)=j+count;
        f(i+half,0)=i; f(i+half,1)=j+count; f(i+half,2)=i+count;
    }
    return faces;
}

static py::array_t<double> laplacian(Array ring,double strength) {
    check_rows(ring,2);
    auto n=ring.shape(0);
    if(n<3 || !(strength>0 && strength<=1)) throw std::invalid_argument("invalid ring smoothing");
    auto p=ring.unchecked<2>();
    py::array_t<double> result({n,Index(2)});
    auto q=result.mutable_unchecked<2>();
    for(Index i=0;i<n;++i) for(int k=0;k<2;++k) {
        double avg=.5*(p((i+n-1)%n,k)+p((i+1)%n,k));
        q(i,k)=p(i,k)+strength*(avg-p(i,k));
    }
    return result;
}

// A scan line is origin + offset * direction in LPS millimetres.
// Keep the same closed voxel-center domain and inverse-affine tolerance as Python.
template<class T> static void scan_impl(const py::array& data, const Array& origins,
        const Array& directions, const Array& offsets, Vec origin, Matrix inverse,
        double tol, double* out, bool* valid) {
    auto raw=static_cast<const T*>(data.data());
    if(reinterpret_cast<std::uintptr_t>(raw)%alignof(T)) throw std::invalid_argument("unaligned data");
    Shape shape{std::size_t(data.shape(0)),std::size_t(data.shape(1)),std::size_t(data.shape(2))};
    Volume<T> volume({raw,std::size_t(data.size())},shape);
    auto a=origins.unchecked<2>();
    auto d=directions.unchecked<2>();
    auto t=offsets.unchecked<1>();
    py::gil_scoped_release release;
    for(Index i=0;i<a.shape(0);++i) {
        for(Index j=0;j<t.shape(0);++j) {
            Vec delta;
            for(int k=0;k<3;++k) delta[k]=(a(i,k)+t(j)*d(i,k))-origin[k];
            auto p=multiply(inverse,delta);
            if(!finite(p)) throw std::invalid_argument("nonfinite reformat coordinates");
            bool keep=true;
            for(int k=0;k<3;++k) {
                double hi=double(shape[k]-1);
                if(p[k]<-tol || p[k]>hi+tol) keep=false;
                p[k]=std::clamp(p[k],0.,hi);
            }
            *valid++=keep;
            *out++=keep ? volume.linear(p) : std::numeric_limits<double>::quiet_NaN();
        }
    }
}

static py::tuple scan(py::array data, Array a, Array d, Array offsets, Vec origin,
                      Matrix inverse, double tol) {
    check_rows(a,3);
    check_rows(d,3);
    if(data.ndim()!=3 || !(data.flags()&py::array::c_style) || a.shape(0)!=d.shape(0)
       || offsets.ndim()!=1 || offsets.size()<1 || a.shape(0)>4000000/offsets.size()
       || reinterpret_cast<std::uintptr_t>(offsets.data())%alignof(double)
       || !std::isfinite(tol) || tol<0)
        throw std::invalid_argument("invalid scan lines");
    py::array_t<double> out({a.shape(0),offsets.size()});
    py::array_t<bool> valid({a.shape(0),offsets.size()});
    auto dispatch=[&]<class T>(const py::array& src) {
        scan_impl<T>(src,a,d,offsets,origin,inverse,tol,out.mutable_data(),valid.mutable_data());
    };
    auto dtype=data.dtype();
    if(dtype.is(py::dtype::of<double>())) dispatch.operator()<double>(data);
    else if(dtype.is(py::dtype::of<float>())) dispatch.operator()<float>(data);
    else if(dtype.is(py::dtype::of<std::int16_t>())) dispatch.operator()<std::int16_t>(data);
    else if(dtype.is(py::dtype::of<std::uint16_t>())) dispatch.operator()<std::uint16_t>(data);
    else if(dtype.is(py::dtype::of<std::uint8_t>())) dispatch.operator()<std::uint8_t>(data);
    else dispatch.operator()<double>(Array(data));
    return py::make_tuple(out,valid);
}

void bind_surface(py::module_&);
void bind_vascular(py::module_&);

PYBIND11_MODULE(_eonmed_native,m) {
    m.def("scan",&scan);
    m.def("sat",&sat);
    m.def("shift",&shift);
    m.def("stitch",&stitch);
    m.def("laplacian",&laplacian);
    m.attr("api_version")=3;
    bind_vascular(m);
    bind_surface(m);
    m.def("linear",&linear);
    m.def("stroke",&stroke);
    m.def("pairs",&pairs);
    m.def("picks",&picks);
    m.def("arc_length",&arc_length);
}
