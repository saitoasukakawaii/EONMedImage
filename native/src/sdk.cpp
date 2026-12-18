#include <eonmed/sdk.h>
#include <eonmed/image.hpp>
#include <vector>
using namespace eonmed;

uint32_t eonmed_abi_version() { return 1; }

int eonmed_sample_f64(const double* voxels,size_t n,const size_t* shape,
                      const double* affine,const double* xyz,size_t count,
                      double* out,size_t capacity) {
    if (!voxels || !shape || !affine || !xyz || !out || !count || count%3 || capacity<count/3)
        return EON_INVALID;
    try {
        Shape dims{shape[0],shape[1],shape[2]};
        if (volume_size(dims)!=n) return EON_INVALID;
        Volume<double> view({voxels,n},dims);
        std::vector<double> result(count/3);
        for (size_t i=0;i<count;i+=3) {
            Vec p{};
            for(int k=0;k<3;++k) {
                const auto* r=affine+4*k;
                p[k]=r[0]*xyz[i]+r[1]*xyz[i+1]+r[2]*xyz[i+2]+r[3];
            }
            result[i/3]=view.linear(p);
        }
        std::copy(result.begin(),result.end(),out);
        return EON_OK;
    } catch(const std::out_of_range&) { return EON_OUTSIDE; }
      catch(const std::invalid_argument&) { return EON_INVALID; }
      catch(...) { return EON_INTERNAL; }
}

namespace {
// Read-only inputs may alias one another. Check the spans before any
// typed access, including the fixed-size geometry arrays and shape.
struct Buffer {
    uintptr_t begin, end;
    template<class T> Buffer(const T* p, size_t count):begin(reinterpret_cast<uintptr_t>(p)) {
        if ((!p && count) || begin%alignof(T) || count>(UINTPTR_MAX-begin)/sizeof(T))
            throw std::invalid_argument("invalid buffer");
        end=begin+count*sizeof(T);
    }
    bool overlaps(Buffer b) const { return begin<b.end && b.begin<end; }
};

bool orthonormal(const Matrix& axes,double tol) {
    for(int i=0;i<3;++i) {
        if(!finite(axes[i])) return false;
        for(int j=0;j<=i;++j)
            if(std::abs(dot(axes[i],axes[j])-double(i==j))>tol) return false;
    }
    return true;
}
} // namespace

int eonmed_mpr_f64(const double* voxels,size_t n,const uint64_t* labels,size_t label_count,
                   const size_t* shape,const double* origin,const double* inverse,
                   const double* center,const double* basis,size_t half,double step,
                   double* out,uint8_t* valid,uint64_t* overlay,size_t capacity) {
    if(!n || !half || half>512 || !(step>0) || !std::isfinite(step*double(half))
       || (labels==nullptr)!=(overlay==nullptr) || label_count!=(labels?n:0))
        return EON_INVALID;
    const size_t side=2*half+1, pixels=side*side;
    if(capacity<pixels) return EON_INVALID;
    try {
        const Buffer inputs[]={{voxels,n},{labels,label_count},{shape,3},{origin,3},
                               {inverse,9},{center,3},{basis,9}};
        const Buffer outputs[]={{out,pixels},{valid,pixels},{overlay,labels?pixels:0}};
        for(int i=0;i<3;++i) {
            for(auto input:inputs) if(outputs[i].overlaps(input)) return EON_INVALID;
            for(int j=0;j<i;++j) if(outputs[i].overlaps(outputs[j])) return EON_INVALID;
        }
        Shape dims{shape[0],shape[1],shape[2]};
        if(volume_size(dims)!=n) return EON_INVALID;
        Volume<double> volume({voxels,n},dims);
        Matrix transform{}, source_axes{}, plane{};
        for(int k=0;k<3;++k) {
            if(!std::isfinite(origin[k]) || !std::isfinite(center[k])) return EON_INVALID;
            auto& r=transform[k];
            std::copy_n(inverse+3*k,3,r.begin());
            const double scale=std::hypot(r[0],r[1],r[2]);
            if(!(scale>0) || !std::isfinite(scale) || !std::isfinite(1./scale))
                return EON_INVALID;
            for(int j=0;j<3;++j) {
                source_axes[k][j]=r[j]/scale;
                plane[k][j]=basis[3*j+k];
            }
        }
        if(!orthonormal(source_axes,1e-6) || !orthonormal(plane,1e-8)) return EON_INVALID;
        const auto& [u,v,w]=plane;
        const Vec normal{u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
        if(std::abs(dot(normal,w)-1)>1e-8) return EON_INVALID;

        // Stage all outputs so even a failure on the last pixel is atomic.
        std::vector<double> samples(pixels,std::numeric_limits<double>::quiet_NaN());
        std::vector<uint8_t> inside(pixels);
        std::vector<uint64_t> ids(labels?pixels:0);
        const double tol=64*std::numeric_limits<double>::epsilon()
            *std::max(1.,double(*std::max_element(dims.begin(),dims.end())-1));
        const double tie_tol=std::min(tol,1e-8);
        for(size_t row=0;row<side;++row) {
            const double y=(double(row)-double(half))*step;
            for(size_t col=0;col<side;++col) {
                const double x=(double(col)-double(half))*step;
                Vec delta{};
                for(int k=0;k<3;++k) delta[k]=center[k]+x*u[k]+y*v[k]-origin[k];
                auto p=multiply(transform,delta);
                if(!finite(p)) return EON_INVALID;
                bool keep=true;
                for(int k=0;k<3;++k) {
                    const double hi=double(dims[k]-1);
                    if(p[k]<-tol || p[k]>hi+tol) keep=false;
                    p[k]=std::clamp(p[k],0.,hi);
                }
                if(!keep) continue;
                const auto i=row*side+col;
                samples[i]=volume.linear(p);
                inside[i]=1;
                if(labels) {
                    size_t index=0;
                    for(int k=0;k<3;++k) {
                        const size_t base=size_t(p[k]);  // Already clipped to the voxel-center box.
                        double fraction=p[k]-double(base);
                        if(std::abs(fraction-.5)<=tie_tol) fraction=.5;
                        index=index*dims[k]+std::min(base+size_t(fraction>=.5),dims[k]-1);
                    }
                    ids[i]=labels[index];
                }
            }
        }
        std::copy(samples.begin(),samples.end(),out);
        std::copy(inside.begin(),inside.end(),valid);
        if(labels) std::copy(ids.begin(),ids.end(),overlay);
        return EON_OK;
    } catch(const std::invalid_argument&) { return EON_INVALID; }
      catch(...) { return EON_INTERNAL; }
}

int eonmed_surface_area(const double* xyz,size_t n,const int64_t* faces,size_t m,double* area) {
    if (!xyz || !faces || !area || !n || !m || n%3 || m%3) return EON_INVALID;
    double total=0;
    for(size_t i=0;i<m;i+=3) {
        Vec p[3];
        for(int k=0;k<3;++k) {
            auto idx=faces[i+k];
            if (idx<0 || uint64_t(idx)>=n/3) return EON_INVALID;
            std::copy_n(xyz+3*size_t(idx),3,p[k].begin());
        }
        auto u=subtract(p[1],p[0]), v=subtract(p[2],p[0]);
        double a=std::hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]);
        if (!(a>0) || !std::isfinite(total+=a*.5)) return EON_INVALID;
    }
    *area=total;
    return EON_OK;
}
