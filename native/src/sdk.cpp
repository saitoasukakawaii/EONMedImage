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
