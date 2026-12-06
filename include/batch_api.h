#ifndef KUDA_VK_BATCH_API_H
#define KUDA_VK_BATCH_API_H
#include <kuda.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Experimental extension, not part of CUDA Driver API.
 * Synchronous on end; same current context; maximum 256 launches per group.
 * Host memory operations and module unloading end an active group implicitly.
 * Not thread-safe, like the current prototype's context manager.
 */
CUresult kuda_vk_batch_begin(CUcontext ctx);
CUresult kuda_vk_batch_end(CUcontext ctx);
#ifdef __cplusplus
}
#endif
#endif
