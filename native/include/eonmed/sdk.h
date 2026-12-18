#ifndef EONMED_SDK_H
#define EONMED_SDK_H
#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
# ifdef EONMED_BUILD
#  define EON_API __declspec(dllexport)
# else
#  define EON_API __declspec(dllimport)
# endif
#else
# define EON_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
enum { EON_OK=0, EON_INVALID=1, EON_OUTSIDE=2, EON_INTERNAL=3 };
EON_API uint32_t eonmed_abi_version(void);
/* Row-major 3x4 LPS mm to continuous XYZ index affine. Caller-owned
   disjoint buffers. Counts are numbers of elements, not bytes. */
EON_API int eonmed_sample_f64(const double *voxels, size_t voxel_count,
    const size_t shape[3], const double lps_to_index[12],
    const double *points, size_t xyz_count, double *out, size_t out_count);
/* One square MPR plane from finite XYZ voxels (z fastest). Both 3x3
   matrices are row-major. Index = lps_to_index * (LPS - origin_lps_mm).
   Source axes may be reflected and anisotropic, but not sheared.
   The columns of the right-handed orthonormal basis are right, down,
   normal. Pixel (half_samples, half_samples) is the specified center.
   Use half_samples in [1,512] and a finite positive pixel_step_mm.

   Each disjoint output has room for pixel_capacity elements, at least
   (2*half_samples+1)^2, in [row,column] order. Pass NULL,0,NULL for
   labels,label_count,overlay to omit labels. Otherwise labels have the
   same shape as voxels and use nearest sampling. Half ties round up
   within min(1e-8, 64*DBL_EPSILON*max(1,max(shape)-1)) voxel units.
   Outside the closed voxel-center domain out/valid/overlay are NaN/0/0.
   This includes fully outside planes and returns EON_OK. On error no
   output is changed. Only the sampled intensity support is inspected. */
EON_API int eonmed_mpr_f64(const double *voxels, size_t voxel_count,
    const uint64_t *labels, size_t label_count, const size_t shape[3],
    const double origin_lps_mm[3], const double lps_to_index[9],
    const double center_lps_mm[3], const double basis_lps[9],
    size_t half_samples, double pixel_step_mm, double *out, uint8_t *valid,
    uint64_t *overlay, size_t pixel_capacity);
/* Indexed triangles, zero-based. Area in mm^2 for LPS mm input. */
EON_API int eonmed_surface_area(const double *points, size_t xyz_count,
    const int64_t *faces, size_t index_count, double *area);
#ifdef __cplusplus
}
#endif
#endif
