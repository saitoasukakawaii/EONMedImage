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
/* Indexed triangles, zero-based. Area in mm^2 for LPS mm input. */
EON_API int eonmed_surface_area(const double *points, size_t xyz_count,
    const int64_t *faces, size_t index_count, double *area);
#ifdef __cplusplus
}
#endif
#endif
