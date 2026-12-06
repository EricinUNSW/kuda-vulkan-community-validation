#ifndef KUDA_VK_D2D_REGIONS_API_H
#define KUDA_VK_D2D_REGIONS_API_H
#include <kuda.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Experimental synchronous KUDA/Vulkan extension; not a CUDA Driver API.
 * src_base and dst_base must be exact bases of DIFFERENT allocations.
 * Each src/dst offset and byte count must be a multiple of 4; byte counts
 * must be nonzero. Zero offsets are valid.
 * All destination regions must be disjoint; count must be 1..256.
 * The call validates all regions before performing any copy.
 * CPU route is default; KUDA_D2D_MODE=gpu selects a single Vulkan submit.
 * Not thread-safe, consistent with the current KUDA backend prototype.
 */
typedef struct kuda_vk_d2d_region {
    size_t src_offset;
    size_t dst_offset;
    size_t bytes;
} kuda_vk_d2d_region;
CUresult kuda_vk_d2d_regions(CUcontext ctx, CUdeviceptr dst_base,
                              CUdeviceptr src_base,
                              const kuda_vk_d2d_region *regions, size_t count);
#ifdef __cplusplus
}
#endif
#endif
