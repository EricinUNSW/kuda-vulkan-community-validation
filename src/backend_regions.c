/* Experimental Linux BSP, synchronous trusted shader registry. */
#include "internal.h"
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "shader_images.h"
#include "d2d_regions_api.h"

#define MAX_DEV 32
static VkInstance instance;
static VkDebugUtilsMessengerEXT audit_messenger;
static VKAPI_ATTR VkBool32 VKAPI_CALL audit_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
    (void)type; (void)user;
    fprintf(stderr,"[VVL %s] %s\n",
        severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "ERROR" : "WARN",
        data->pMessage);
    return VK_FALSE;
}
static struct gpu { VkPhysicalDevice phys; VkPhysicalDeviceProperties prop; uint32_t family; } gpu[MAX_DEV];
static int ngpu;
static uint64_t next_addr=UINT64_C(0x100000000);
struct allocation { struct allocation *next; CUdeviceptr base; size_t size; VkBuffer buffer; VkDeviceMemory memory; unsigned char *mapped; };
struct context {
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem;
    struct allocation *allocs;
    VkCommandPool cached_command_pool;
    VkCommandBuffer cached_command_buffer;
    VkFence cached_launch_fence;
    /* P5-13 reusable CPU-readable destination for GPU-to-host copies. */
    VkBuffer readback_buffer;
    VkDeviceMemory readback_memory;
    void *readback_mapped;
    VkDeviceSize readback_capacity;
    VkDescriptorPool batch_descriptors;
    uint32_t batch_count;
    int batch_open;
};
enum op_kind { OP_ADD, OP_GEMM, OP_RELU, OP_RMS, OP_SOFTMAX, OP_SILU, OP_ROPE, OP_KV_APPEND, OP_ATTN_SHARED };
struct shader_abi {
    const char *name;
    const uint32_t *code;
    size_t code_size;
    enum op_kind kind;
    unsigned buffers, scalars;
};
static const struct shader_abi registry[] = {
    {"vec_add",vecadd_image,sizeof(vecadd_image),OP_ADD,3,1},
    {"gemm",gemm_image,sizeof(gemm_image),OP_GEMM,3,3},
    {"relu",relu_image,sizeof(relu_image),OP_RELU,2,1},
    {"rmsnorm",rmsnorm_image,sizeof(rmsnorm_image),OP_RMS,3,3},
    {"softmax",softmax_image,sizeof(softmax_image),OP_SOFTMAX,2,2},
    {"silu",silu_image,sizeof(silu_image),OP_SILU,2,1},
    {"rope",rope_image,sizeof(rope_image),OP_ROPE,3,2},
    {"kv_append",kv_append_image,sizeof(kv_append_image),OP_KV_APPEND,4,4},
    {"attention_shared",attention_shared_image,sizeof(attention_shared_image),OP_ATTN_SHARED,4,4},
};
/* Logical CUDA-style buffer parameters are contiguous.  The two new SPIR-V
 * modules use sparse Vulkan bindings; preserve those exact shader ABIs. */
static uint32_t descriptor_binding(const struct shader_abi *abi, unsigned logical) {
    if (abi->kind == OP_KV_APPEND) return logical + 1u; /* K,V,Kcache,Vcache */
    if (abi->kind == OP_ATTN_SHARED) return logical ? logical + 2u : 0u; /* Q,Kcache,Vcache,output */
    return logical;
}
struct module {
    const struct shader_abi *abi;
    VkShaderModule shader;
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    /* A module owns the descriptor objects for its own set layout. */
    VkDescriptorPool descriptor_pool;
    VkDescriptorSet descriptor_set;
};
static CUresult convert(VkResult r) {
    if(r==VK_SUCCESS) return KUDA_SUCCESS;
    fprintf(stderr,"[Vulkan] VkResult=%d\n",(int)r);
    if(r==VK_ERROR_OUT_OF_HOST_MEMORY || r==VK_ERROR_OUT_OF_DEVICE_MEMORY) return KUDA_ERROR_OUT_OF_MEMORY;
    if(r==VK_ERROR_DEVICE_LOST) return KUDA_ERROR_LAUNCH_FAILED;
    return KUDA_ERROR_UNKNOWN;
}
#define TRY(expr) do { r=convert(expr); if(r!=KUDA_SUCCESS) goto done; } while(0)
static void finish_instance(void) {
    if(instance && audit_messenger) {
        PFN_vkDestroyDebugUtilsMessengerEXT destroy = (PFN_vkDestroyDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance,"vkDestroyDebugUtilsMessengerEXT");
        if(destroy) destroy(instance,audit_messenger,NULL);
        audit_messenger=VK_NULL_HANDLE;
    }
    if(instance) vkDestroyInstance(instance,NULL);
    instance=VK_NULL_HANDLE;
}
static int probe(void) {
    VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.pApplicationName="KUDA experimental BSP",.apiVersion=VK_API_VERSION_1_0};
    VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    const char *layer="VK_LAYER_KHRONOS_validation";
    const char *extensions[]={VK_EXT_DEBUG_UTILS_EXTENSION_NAME,VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME};
    VkValidationFeatureEnableEXT enable=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    VkValidationFeaturesEXT validation={.sType=VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT,
        .enabledValidationFeatureCount=1,.pEnabledValidationFeatures=&enable};
    VkDebugUtilsMessengerCreateInfoEXT debug={.sType=VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity=VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT|VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType=VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT|VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT|VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback=audit_callback};
    if(getenv("KUDA_AUDIT_VALIDATION")) {
        validation.pNext=&debug; ci.pNext=&validation;
        ci.enabledLayerCount=1;ci.ppEnabledLayerNames=&layer;
        ci.enabledExtensionCount=2;ci.ppEnabledExtensionNames=extensions;
    }
    VkResult vr=vkCreateInstance(&ci,NULL,&instance);
    if(vr!=VK_SUCCESS) {fprintf(stderr,"[AUDIT] vkCreateInstance failed: %d\n",(int)vr);return 0;}
    if(ci.enabledLayerCount) {
        PFN_vkCreateDebugUtilsMessengerEXT create=(PFN_vkCreateDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance,"vkCreateDebugUtilsMessengerEXT");
        if(!create || create(instance,&debug,NULL,&audit_messenger)!=VK_SUCCESS) {
            fprintf(stderr,"[AUDIT] debug messenger failed\n");finish_instance();return 0;
        }
        puts("[AUDIT] validation layer and synchronization validation requested successfully");
    }
    uint32_t count=0;
    if(vkEnumeratePhysicalDevices(instance,&count,NULL)!=VK_SUCCESS || !count) goto fail;
    VkPhysicalDevice *ds=calloc(count,sizeof(*ds)); if(!ds) goto fail;
    if(vkEnumeratePhysicalDevices(instance,&count,ds)!=VK_SUCCESS) {free(ds);goto fail;}
    for(uint32_t i=0;i<count && ngpu<MAX_DEV;i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(ds[i],&p);
        if(p.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && p.deviceType!=VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) continue;
        uint32_t n=0; vkGetPhysicalDeviceQueueFamilyProperties(ds[i],&n,NULL);
        if(!n) continue;
        VkQueueFamilyProperties *q=calloc(n,sizeof(*q)); if(!q) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(ds[i],&n,q);
        for(uint32_t j=0;j<n;j++) if(q[j].queueCount && (q[j].queueFlags&VK_QUEUE_COMPUTE_BIT)) {
            gpu[ngpu++]=(struct gpu){ds[i],p,j};
            fprintf(stderr,"[Vulkan BSP] vendor=0x%04x device=0x%04x %s\n",p.vendorID,p.deviceID,p.deviceName);break;
        }
        free(q);
    }
    free(ds);
    if(ngpu) { if(atexit(finish_instance)==0) return ngpu; ngpu=0; }
fail: finish_instance(); return 0;
}
static CUresult device_name(CUdevice d,char *name,int len) { snprintf(name,(size_t)len,"KUDA Vulkan: %s",gpu[d].prop.deviceName);return KUDA_SUCCESS; }
static int clamp_u(uint32_t v) { return v>INT_MAX?INT_MAX:(int)v; }
static CUresult device_attr(CUdevice d,CUdevice_attribute a,int *v) {
    const VkPhysicalDeviceLimits *l=&gpu[d].prop.limits;
    switch(a) {
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:*v=clamp_u(l->maxComputeWorkGroupInvocations);break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:*v=clamp_u(l->maxComputeWorkGroupSize[0]);break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:*v=clamp_u(l->maxComputeWorkGroupSize[1]);break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:*v=clamp_u(l->maxComputeWorkGroupSize[2]);break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:*v=clamp_u(l->maxComputeWorkGroupCount[0]);break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:*v=clamp_u(l->maxComputeWorkGroupCount[1]);break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:*v=clamp_u(l->maxComputeWorkGroupCount[2]);break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:*v=clamp_u(l->maxComputeSharedMemorySize);break;
    case KU_DEVICE_ATTRIBUTE_INTEGRATED:*v=gpu[d].prop.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;break;
    default:return KUDA_ERROR_NOT_SUPPORTED;
    } return KUDA_SUCCESS;
}
static CUresult device_total(CUdevice d,size_t *bytes) {
    VkPhysicalDeviceMemoryProperties m; vkGetPhysicalDeviceMemoryProperties(gpu[d].phys,&m);
    *bytes=0;
    for(uint32_t i=0;i<m.memoryHeapCount;i++) if(m.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        if(m.memoryHeaps[i].size>SIZE_MAX-*bytes) {*bytes=SIZE_MAX;break;}
        *bytes+=(size_t)m.memoryHeaps[i].size;
    } return KUDA_SUCCESS;
}
static CUresult ctx_create(CUcontext ctx) {
    struct context *c=calloc(1,sizeof(*c)); if(!c)return KUDA_ERROR_OUT_OF_MEMORY;
    const struct gpu *g=&gpu[ctx->dev]; c->family=g->family;
    float priority=1.0f;
    VkDeviceQueueCreateInfo q={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=c->family,.queueCount=1,.pQueuePriorities=&priority};
    VkDeviceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,.pQueueCreateInfos=&q};
    CUresult r=convert(vkCreateDevice(g->phys,&ci,NULL,&c->device)); if(r){free(c);return r;}
    vkGetDeviceQueue(c->device,c->family,0,&c->queue); vkGetPhysicalDeviceMemoryProperties(g->phys,&c->mem);ctx->be_priv=c;return KUDA_SUCCESS;
}
static void release_alloc(struct context *c,struct allocation *a) {
    if(a->mapped)vkUnmapMemory(c->device,a->memory);
    if(a->buffer)vkDestroyBuffer(c->device,a->buffer,NULL);
    if(a->memory)vkFreeMemory(c->device,a->memory,NULL);
    free(a);
}
static CUresult batch_finish(CUcontext ctx);
static CUresult ctx_destroy(CUcontext ctx) {
    struct context *c=ctx->be_priv;
    CUresult close_result=c->batch_open?batch_finish(ctx):KUDA_SUCCESS;
    CUresult r=convert(vkDeviceWaitIdle(c->device));
    if(close_result!=KUDA_SUCCESS) r=close_result;
    while(c->allocs){struct allocation *a=c->allocs;c->allocs=a->next;release_alloc(c,a);}
    /* The core unloads modules before calling ctx_destroy. */
    if(c->readback_mapped) vkUnmapMemory(c->device,c->readback_memory);
    if(c->readback_buffer) vkDestroyBuffer(c->device,c->readback_buffer,NULL);
    if(c->readback_memory) vkFreeMemory(c->device,c->readback_memory,NULL);
    if(c->batch_descriptors) vkDestroyDescriptorPool(c->device,c->batch_descriptors,NULL);
    if(c->cached_launch_fence) vkDestroyFence(c->device,c->cached_launch_fence,NULL);
    if(c->cached_command_pool) vkDestroyCommandPool(c->device,c->cached_command_pool,NULL);
    vkDestroyDevice(c->device,NULL);free(c);ctx->be_priv=NULL;return r;
}
static CUresult ctx_sync(CUcontext ctx) {
    struct context *c=ctx->be_priv;
    if(c->batch_open) return batch_finish(ctx);
    return convert(vkQueueWaitIdle(c->queue));
}
static struct allocation *find_range(CUcontext ctx,CUdeviceptr p,size_t n) {
    struct context *c=ctx->be_priv;
    for(struct allocation *a=c->allocs;a;a=a->next)if(p>=a->base && p-a->base<=a->size && n<=a->size-(size_t)(p-a->base))return a;
    return NULL;
}
static unsigned char *mapped_range(CUcontext ctx,CUdeviceptr p,size_t n) {struct allocation *a=find_range(ctx,p,n);return a?a->mapped+(size_t)(p-a->base):NULL;}
static CUresult mem_alloc(CUcontext ctx,CUdeviceptr *ptr,size_t n) {
    /* P5-11: preserve original first-compatible selection in host mode.
     * In local mode, prefer a mapped coherent device-local memory type.
     * If none is compatible, keep the first host-visible coherent type. */
    const char *kuda_memory_mode=getenv("KUDA_MEMORY_MODE");
    if(kuda_memory_mode && strcmp(kuda_memory_mode,"host")!=0 &&
       strcmp(kuda_memory_mode,"local")!=0 &&
       strcmp(kuda_memory_mode,"auto")!=0)
        return KUDA_ERROR_INVALID_VALUE;
    const int kuda_prefer_local=(kuda_memory_mode &&
        (strcmp(kuda_memory_mode,"local")==0 ||
         strcmp(kuda_memory_mode,"auto")==0));
    int kuda_found_host_compatible=0;
    static unsigned kuda_allocation_log_count=0;

    struct context *c=ctx->be_priv; CUresult r=KUDA_SUCCESS;
    if(n>gpu[ctx->dev].prop.limits.maxStorageBufferRange)return KUDA_ERROR_NOT_SUPPORTED;
    uint64_t stride=((uint64_t)n+255u)&~UINT64_C(255);stride+=256u;
    if(stride>UINT64_MAX-next_addr)return KUDA_ERROR_OUT_OF_MEMORY;
    struct allocation *a=calloc(1,sizeof(*a));if(!a)return KUDA_ERROR_OUT_OF_MEMORY;
    VkBufferCreateInfo b={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=n,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    TRY(vkCreateBuffer(c->device,&b,NULL,&a->buffer));
    VkMemoryRequirements req;vkGetBufferMemoryRequirements(c->device,a->buffer,&req);
    uint32_t t=UINT32_MAX;
    for(uint32_t i=0;i<c->mem.memoryTypeCount;i++){
        VkMemoryPropertyFlags f=c->mem.memoryTypes[i].propertyFlags;
        const VkMemoryPropertyFlags needed=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if((req.memoryTypeBits&(UINT32_C(1)<<i)) && (f&needed)==needed){if(!kuda_found_host_compatible) {
            t=i;
            kuda_found_host_compatible=1;
        }
        if(!kuda_prefer_local ||
           (c->mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            t=i;
            break;
        }}
    }
    if(t==UINT32_MAX){r=KUDA_ERROR_NOT_SUPPORTED;goto done;}
    if(kuda_allocation_log_count==0u) {
        const VkMemoryPropertyFlags kuda_flags=c->mem.memoryTypes[t].propertyFlags;
        fprintf(stderr,"[KUDA MEM] mode=%s type=%u local=%u visible=%u coherent=%u\n",
            kuda_memory_mode?kuda_memory_mode:"host",(unsigned)t,
            (unsigned)!!(kuda_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            (unsigned)!!(kuda_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
            (unsigned)!!(kuda_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
        kuda_allocation_log_count++;
    }
    VkMemoryAllocateInfo m={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=req.size,.memoryTypeIndex=t};
    TRY(vkAllocateMemory(c->device,&m,NULL,&a->memory));TRY(vkBindBufferMemory(c->device,a->buffer,a->memory,0));
    void *map=NULL;TRY(vkMapMemory(c->device,a->memory,0,VK_WHOLE_SIZE,0,&map));a->mapped=map;
    a->size=n;a->base=next_addr;next_addr+=stride;a->next=c->allocs;c->allocs=a;*ptr=a->base;return KUDA_SUCCESS;
done:release_alloc(c,a);return r;
}
static CUresult mem_free(CUcontext ctx, CUdeviceptr p) {
    struct context *batch_ctx = ctx->be_priv;
    if (batch_ctx->batch_open) {
        CUresult br = batch_finish(ctx);
        if (br != KUDA_SUCCESS) return br;
    }
    struct context *c = ctx->be_priv;
    for (struct allocation **pp = &c->allocs; *pp; pp = &(*pp)->next) {
        if ((*pp)->base == p) {
            struct allocation *a = *pp;
            *pp = a->next;
            release_alloc(c, a);
            return KUDA_SUCCESS;
        }
    }
    return KUDA_ERROR_INVALID_VALUE;
}
static CUresult mem_info(CUcontext ctx,size_t *f,size_t *t){(void)ctx;(void)f;(void)t;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult h2d(CUcontext ctx, CUdeviceptr p, const void *s, size_t n) {
    struct context *batch_ctx = ctx->be_priv;
    if (batch_ctx->batch_open) {
        CUresult br = batch_finish(ctx);
        if (br != KUDA_SUCCESS) return br;
    }
    void *d = mapped_range(ctx, p, n);
    if (!d) return KUDA_ERROR_INVALID_VALUE;
    memcpy(d, s, n);
    return KUDA_SUCCESS;
}
/* P5-13: cached coherent staging for GPU-local D2H.
 * This prototype is single-threaded. A group is finished before readback.
 * Unaligned byte ranges keep the original mapped-copy behavior, since
 * vkCmdCopyBuffer offsets and size must be multiples of four bytes. */
static CUresult readback_prepare(struct context *c, size_t n) {
    if(c->readback_buffer && c->readback_capacity >= (VkDeviceSize)n)
        return KUDA_SUCCESS;
    VkBuffer new_buffer=VK_NULL_HANDLE;
    VkDeviceMemory new_memory=VK_NULL_HANDLE;
    void *new_mapped=NULL;
    CUresult result=KUDA_SUCCESS;
    VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size=(VkDeviceSize)n,.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    result=convert(vkCreateBuffer(c->device,&bi,NULL,&new_buffer));
    if(result!=KUDA_SUCCESS) goto failed;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device,new_buffer,&req);
    uint32_t chosen=UINT32_MAX;
    int best=-1;
    for(uint32_t i=0;i<c->mem.memoryTypeCount;i++) {
        if(!(req.memoryTypeBits & (UINT32_C(1)<<i))) continue;
        VkMemoryPropertyFlags flags=c->mem.memoryTypes[i].propertyFlags;
        const VkMemoryPropertyFlags required=
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if((flags & required)!=required) continue;
        int score=((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)?4:0)+
                  ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?0:2);
        if(score>best) {best=score;chosen=i;}
    }
    if(chosen==UINT32_MAX) {result=KUDA_ERROR_NOT_SUPPORTED;goto failed;}
    VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize=req.size,.memoryTypeIndex=chosen};
    result=convert(vkAllocateMemory(c->device,&ai,NULL,&new_memory));
    if(result!=KUDA_SUCCESS) goto failed;
    result=convert(vkBindBufferMemory(c->device,new_buffer,new_memory,0));
    if(result!=KUDA_SUCCESS) goto failed;
    result=convert(vkMapMemory(c->device,new_memory,0,(VkDeviceSize)n,0,&new_mapped));
    if(result!=KUDA_SUCCESS) goto failed;
    if(c->readback_mapped) vkUnmapMemory(c->device,c->readback_memory);
    if(c->readback_buffer) vkDestroyBuffer(c->device,c->readback_buffer,NULL);
    if(c->readback_memory) vkFreeMemory(c->device,c->readback_memory,NULL);
    c->readback_buffer=new_buffer;
    c->readback_memory=new_memory;
    c->readback_mapped=new_mapped;
    c->readback_capacity=(VkDeviceSize)n;
    fprintf(stderr,"[KUDA READBACK] staging_bytes=%zu memory_type=%u cached=%u\n",
        n,(unsigned)chosen,(unsigned)!!(c->mem.memoryTypes[chosen].propertyFlags &
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
    return KUDA_SUCCESS;
failed:
    if(new_mapped) vkUnmapMemory(c->device,new_memory);
    if(new_buffer) vkDestroyBuffer(c->device,new_buffer,NULL);
    if(new_memory) vkFreeMemory(c->device,new_memory,NULL);
    return result;
}
static CUresult readback_submit(struct context *c,VkBuffer source,
    VkDeviceSize offset,void *destination,size_t bytes) {
    CUresult result=readback_prepare(c,bytes);
    if(result!=KUDA_SUCCESS) return result;
    if(!c->cached_command_pool) {
        VkCommandPoolCreateInfo info={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex=c->family,.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT};
        result=convert(vkCreateCommandPool(c->device,&info,NULL,&c->cached_command_pool));
        if(result!=KUDA_SUCCESS) return result;
    }
    if(!c->cached_command_buffer) {
        VkCommandBufferAllocateInfo info={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool=c->cached_command_pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount=1};
        result=convert(vkAllocateCommandBuffers(c->device,&info,&c->cached_command_buffer));
        if(result!=KUDA_SUCCESS) return result;
    }
    if(!c->cached_launch_fence) {
        VkFenceCreateInfo info={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        result=convert(vkCreateFence(c->device,&info,NULL,&c->cached_launch_fence));
        if(result!=KUDA_SUCCESS) return result;
    }
    result=convert(vkResetCommandPool(c->device,c->cached_command_pool,0));
    if(result!=KUDA_SUCCESS) return result;
    VkCommandBuffer cmd=c->cached_command_buffer;
    VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    result=convert(vkBeginCommandBuffer(cmd,&begin));
    if(result!=KUDA_SUCCESS) return result;
    VkMemoryBarrier before={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&before,0,NULL,0,NULL);
    VkBufferCopy region={.srcOffset=offset,.dstOffset=0,.size=(VkDeviceSize)bytes};
    vkCmdCopyBuffer(cmd,source,c->readback_buffer,1,&region);
    VkMemoryBarrier after={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,NULL,0,NULL);
    result=convert(vkEndCommandBuffer(cmd));
    if(result!=KUDA_SUCCESS) return result;
    result=convert(vkResetFences(c->device,1,&c->cached_launch_fence));
    if(result!=KUDA_SUCCESS) return result;
    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount=1,.pCommandBuffers=&cmd};
    result=convert(vkQueueSubmit(c->queue,1,&si,c->cached_launch_fence));
    if(result!=KUDA_SUCCESS) { (void)vkDeviceWaitIdle(c->device); return result; }
    result=convert(vkWaitForFences(c->device,1,&c->cached_launch_fence,VK_TRUE,UINT64_MAX));
    if(result!=KUDA_SUCCESS) { (void)vkDeviceWaitIdle(c->device); return result; }
    memcpy(destination,c->readback_mapped,bytes);
    return KUDA_SUCCESS;
}

static CUresult d2h(CUcontext ctx, void *d, CUdeviceptr p, size_t n) {
    struct context *c=ctx->be_priv;
    if(c->batch_open) {
        CUresult br=batch_finish(ctx);
        if(br!=KUDA_SUCCESS) return br;
    }
    if(!d) return KUDA_ERROR_INVALID_VALUE;
    const unsigned char *mapped=mapped_range(ctx,p,n);
    if(!mapped) return KUDA_ERROR_INVALID_VALUE;
    const char *policy=getenv("KUDA_READBACK_MODE");
    if(policy && strcmp(policy,"direct") && strcmp(policy,"staged") &&
       strcmp(policy,"auto")) return KUDA_ERROR_INVALID_VALUE;
    int staged=policy && !strcmp(policy,"staged");
    if(policy && !strcmp(policy,"auto")) {
        const char *placement=getenv("KUDA_MEMORY_MODE");
        const int gpu_local=(placement &&
            (!strcmp(placement,"local") || !strcmp(placement,"auto")));
        const unsigned vendor=(unsigned)gpu[ctx->dev].prop.vendorID;
        /* These are experimental thresholds for the two tested GPU families.
         * NVIDIA: staging from 4 KiB; AMD: staging for the middle-size band.
         * Unmeasured intermediate sizes must be benchmarked before release. */
        staged=(gpu_local &&
            ((vendor==0x10deu && n>=4096u) ||
             (vendor==0x1002u && n>=1048576u && n<8388608u)));
        if(getenv("KUDA_AUTOPOLICY_TRACE"))
            fprintf(stderr,"[KUDA AUTO D2H] vendor=0x%04x bytes=%zu route=%s\n",
                vendor,n,staged?"staged":"direct");
    }
    if(!staged || !n) {
        memcpy(d,mapped,n);
        return KUDA_SUCCESS;
    }
    struct allocation *found=NULL;
    VkDeviceSize offset=0;
    for(struct allocation *a=c->allocs;a;a=a->next) {
        if(p>=a->base) {
            const CUdeviceptr delta=p-a->base;
            if(delta <= (CUdeviceptr)a->size &&
               n <= (size_t)((CUdeviceptr)a->size-delta)) {
                found=a;
                offset=(VkDeviceSize)delta;
                break;
            }
        }
    }
    if(!found) return KUDA_ERROR_INVALID_VALUE;
    /* Vulkan's buffer copy requires four-byte alignment; preserve byte-wise
     * KUDA semantics for unaligned requests using the direct mapped path. */
    if((offset & 3u) || (n & 3u)) {
        memcpy(d,mapped,n);
        return KUDA_SUCCESS;
    }
    return readback_submit(c,found->buffer,offset,d,n);
}

/* P5-25: synchronous device-side copy for different allocations.
 * Preserve CPU memmove for overlapping regions, same allocation and byte
 * ranges that cannot be encoded as a Vulkan VkBufferCopy.
 */
static CUresult d2d_gpu_submit(struct context *c,
    VkBuffer dst_buffer,VkBuffer src_buffer,
    const VkBufferCopy *regions,uint32_t region_count) {
    CUresult r=KUDA_SUCCESS;
    if(!c->cached_command_pool) {
        VkCommandPoolCreateInfo info={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex=c->family,.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT};
        r=convert(vkCreateCommandPool(c->device,&info,NULL,&c->cached_command_pool));
        if(r!=KUDA_SUCCESS) return r;
    }
    if(!c->cached_command_buffer) {
        VkCommandBufferAllocateInfo info={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool=c->cached_command_pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount=1};
        r=convert(vkAllocateCommandBuffers(c->device,&info,&c->cached_command_buffer));
        if(r!=KUDA_SUCCESS) return r;
    }
    if(!c->cached_launch_fence) {
        VkFenceCreateInfo info={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        r=convert(vkCreateFence(c->device,&info,NULL,&c->cached_launch_fence));
        if(r!=KUDA_SUCCESS) return r;
    }
    r=convert(vkResetCommandPool(c->device,c->cached_command_pool,0));
    if(r!=KUDA_SUCCESS) return r;
    VkCommandBuffer cmd=c->cached_command_buffer;
    VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    r=convert(vkBeginCommandBuffer(cmd,&begin));
    if(r!=KUDA_SUCCESS) return r;
    VkMemoryBarrier before={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask=VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&before,0,NULL,0,NULL);
    vkCmdCopyBuffer(cmd,src_buffer,dst_buffer,region_count,regions);
    VkMemoryBarrier after={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,1,&after,0,NULL,0,NULL);
    r=convert(vkEndCommandBuffer(cmd));
    if(r!=KUDA_SUCCESS) return r;
    r=convert(vkResetFences(c->device,1,&c->cached_launch_fence));
    if(r!=KUDA_SUCCESS) return r;
    VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount=1,.pCommandBuffers=&cmd};
    r=convert(vkQueueSubmit(c->queue,1,&submit,c->cached_launch_fence));
    if(r!=KUDA_SUCCESS) { (void)vkDeviceWaitIdle(c->device); return r; }
    r=convert(vkWaitForFences(c->device,1,&c->cached_launch_fence,VK_TRUE,UINT64_MAX));
    if(r!=KUDA_SUCCESS) (void)vkDeviceWaitIdle(c->device);
    return r;
}
/* P5-26: validate a vector of source/destination regions up front, then
 * execute CPU copies or one GPU command with count VkBufferCopy regions.
 * The ordinary kuMemcpyDtoD remains unchanged and synchronous.
 */
CUresult kuda_vk_d2d_regions(CUcontext ctx,CUdeviceptr dst_base,
    CUdeviceptr src_base,const kuda_vk_d2d_region *regions,size_t count) {
    if(!kuda_ctx_live(ctx) || kuda_ctx_current!=ctx)
        return KUDA_ERROR_INVALID_CONTEXT;
    if(ctx->be->memcpy_h2d!=h2d) return KUDA_ERROR_NOT_SUPPORTED;
    if(!regions || count==0u || count>256u) return KUDA_ERROR_INVALID_VALUE;
    struct context *c=ctx->be_priv;
    if(c->batch_open) return KUDA_ERROR_INVALID_VALUE;
    const char *mode=getenv("KUDA_D2D_MODE");
    if(mode && strcmp(mode,"cpu") && strcmp(mode,"gpu"))
        return KUDA_ERROR_INVALID_VALUE;
    struct allocation *dst=find_range(ctx,dst_base,1u);
    struct allocation *src=find_range(ctx,src_base,1u);
    if(!dst || !src || dst->base!=dst_base || src->base!=src_base)
        return KUDA_ERROR_INVALID_VALUE;
    if(dst==src) return KUDA_ERROR_NOT_SUPPORTED;
    VkBufferCopy copies[256];
    size_t total=0;
    for(size_t i=0;i<count;i++) {
        const size_t so=regions[i].src_offset,doff=regions[i].dst_offset;
        const size_t n=regions[i].bytes;
        if(!n || ((so|doff|n)&3u) || so>src->size || n>src->size-so ||
           doff>dst->size || n>dst->size-doff || n>SIZE_MAX-total)
            return KUDA_ERROR_INVALID_VALUE;
        for(size_t j=0;j<i;j++) {
            const size_t p=regions[j].dst_offset, pn=regions[j].bytes;
            if(doff<p+pn && p<doff+n) return KUDA_ERROR_INVALID_VALUE;
        }
        total+=n;
        copies[i]=(VkBufferCopy){.srcOffset=(VkDeviceSize)so,
            .dstOffset=(VkDeviceSize)doff,.size=(VkDeviceSize)n};
    }
    const int gpu_mode=mode && !strcmp(mode,"gpu");
    if(getenv("KUDA_D2D_TRACE"))
        fprintf(stderr,"[KUDA D2D] mode=%s route=regions_%s count=%zu bytes=%zu\n",
            mode?mode:"cpu",gpu_mode?"gpu":"cpu",count,total);
    if(gpu_mode) return d2d_gpu_submit(c,dst->buffer,src->buffer,copies,(uint32_t)count);
    for(size_t i=0;i<count;i++)
        memmove(dst->mapped+regions[i].dst_offset,
                src->mapped+regions[i].src_offset,regions[i].bytes);
    return KUDA_SUCCESS;
}

static CUresult d2d(CUcontext ctx, CUdeviceptr d, CUdeviceptr s, size_t n) {
    struct context *c=ctx->be_priv;
    if(c->batch_open) {
        CUresult br=batch_finish(ctx);
        if(br!=KUDA_SUCCESS) return br;
    }
    const char *mode=getenv("KUDA_D2D_MODE");
    if(mode && strcmp(mode,"cpu") && strcmp(mode,"gpu"))
        return KUDA_ERROR_INVALID_VALUE;
    struct allocation *dst=find_range(ctx,d,n);
    struct allocation *src=find_range(ctx,s,n);
    if(!dst || !src) return KUDA_ERROR_INVALID_VALUE;
    const size_t dst_off=(size_t)(d-dst->base);
    const size_t src_off=(size_t)(s-src->base);
    const int can_gpu=mode && !strcmp(mode,"gpu") && n>0u &&
        dst!=src && !(dst_off & 3u) && !(src_off & 3u) && !(n & 3u);
    if(getenv("KUDA_D2D_TRACE"))
        fprintf(stderr,"[KUDA D2D] mode=%s route=%s bytes=%zu src_off=%zu dst_off=%zu\n",
            mode?mode:"cpu",can_gpu?"gpu":"cpu",n,src_off,dst_off);
    if(can_gpu) {
        VkBufferCopy one={.srcOffset=(VkDeviceSize)src_off,
            .dstOffset=(VkDeviceSize)dst_off,.size=(VkDeviceSize)n};
        return d2d_gpu_submit(c,dst->buffer,src->buffer,&one,1u);
    }
    memmove(dst->mapped+dst_off,src->mapped+src_off,n);
    return KUDA_SUCCESS;
}
static CUresult set8(CUcontext ctx, CUdeviceptr p, unsigned char v, size_t n) {
    struct context *batch_ctx = ctx->be_priv;
    if (batch_ctx->batch_open) {
        CUresult br = batch_finish(ctx);
        if (br != KUDA_SUCCESS) return br;
    }
    void *d = mapped_range(ctx, p, n);
    if (!d) return KUDA_ERROR_INVALID_VALUE;
    memset(d, v, n);
    return KUDA_SUCCESS;
}
static CUresult set32(CUcontext ctx, CUdeviceptr p, unsigned int v, size_t n) {
    struct context *batch_ctx = ctx->be_priv;
    if (batch_ctx->batch_open) {
        CUresult br = batch_finish(ctx);
        if (br != KUDA_SUCCESS) return br;
    }
    if (n > SIZE_MAX / 4 || p % 4) return KUDA_ERROR_INVALID_VALUE;
    unsigned char *d = mapped_range(ctx, p, n * 4);
    if (!d) return KUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < n; i++) {
        memcpy(d + i * 4, &v, 4);
    }
    return KUDA_SUCCESS;
}
static void release_module(struct context *c,struct module *m) {
    if (!m) return;
    if (m->descriptor_pool) vkDestroyDescriptorPool(c->device, m->descriptor_pool, NULL);
    if (m->pipeline) vkDestroyPipeline(c->device, m->pipeline, NULL);
    if (m->layout) vkDestroyPipelineLayout(c->device, m->layout, NULL);
    if (m->set) vkDestroyDescriptorSetLayout(c->device, m->set, NULL);
    if (m->shader) vkDestroyShaderModule(c->device, m->shader, NULL);
    free(m);
}
static CUresult module_load_image(CUmodule mod,const void *image,size_t size) {
    if(size==(size_t)-1)return KUDA_ERROR_NOT_SUPPORTED; /* require bounded kuModuleLoad */
    const struct shader_abi *abi=NULL;
    for(size_t i=0;i<sizeof(registry)/sizeof(registry[0]);i++)
        if(size==registry[i].code_size && !memcmp(image,registry[i].code,size)) {abi=&registry[i];break;}
    if(!abi)return KUDA_ERROR_INVALID_IMAGE;
    struct context *c=mod->ctx->be_priv; CUresult r=KUDA_SUCCESS;
    struct module *m=calloc(1,sizeof(*m));if(!m)return KUDA_ERROR_OUT_OF_MEMORY;
    m->abi=abi;
    VkShaderModuleCreateInfo sm={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=abi->code_size,.pCode=abi->code};TRY(vkCreateShaderModule(c->device,&sm,NULL,&m->shader));
    VkDescriptorSetLayoutBinding bindings[4]={0};for(uint32_t i=0;i<abi->buffers;i++)bindings[i]=(VkDescriptorSetLayoutBinding){.binding=descriptor_binding(abi,i),.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo sl={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=abi->buffers,.pBindings=bindings};TRY(vkCreateDescriptorSetLayout(c->device,&sl,NULL,&m->set));
    VkPushConstantRange pc={.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.offset=0,.size=4*abi->scalars};
    VkPipelineLayoutCreateInfo pl={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&m->set,.pushConstantRangeCount=1,.pPushConstantRanges=&pc};TRY(vkCreatePipelineLayout(c->device,&pl,NULL,&m->layout));
    VkComputePipelineCreateInfo cp={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=m->shader,.pName="main"},.layout=m->layout};TRY(vkCreateComputePipelines(c->device,VK_NULL_HANDLE,1,&cp,NULL,&m->pipeline));
    mod->be_priv=m;mod->nkernels=1;struct kuda_kernel_info *k=&mod->kernels[0];strcpy(k->name,abi->name);
    k->nparams=(uint16_t)(abi->buffers+abi->scalars);
    k->param_total=(uint16_t)(8*abi->buffers+4*abi->scalars);
    for(unsigned i=0;i<abi->buffers;i++)
        k->params[i]=(struct kuda_param){.ordinal=(uint16_t)i,.offset=(uint16_t)(i*8),.size=8};
    for(unsigned i=0;i<abi->scalars;i++) {
        unsigned j=abi->buffers+i;
        k->params[j]=(struct kuda_param){.ordinal=(uint16_t)j,.offset=(uint16_t)(8*abi->buffers+4*i),.size=4};
    }
    return KUDA_SUCCESS;
done:release_module(c,m);return r;
}
static CUresult module_load(CUmodule mod){(void)mod;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult module_unload(CUmodule mod) {
    struct context *c=mod->ctx->be_priv;
    if(c->batch_open) {
        CUresult result=batch_finish(mod->ctx);
        if(result!=KUDA_SUCCESS) return result;
    }
    release_module(c,mod->be_priv);
    return KUDA_SUCCESS;
}
#define KUDA_BATCH_MAX 256u
static CUresult batch_record(struct context *c,struct module *m,
    const struct shader_abi *abi,const VkDescriptorBufferInfo *infos,
    const uint32_t *scalar,uint32_t grid_x) {
    if(c->batch_count>=KUDA_BATCH_MAX) return KUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    VkDescriptorSet set=VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool=c->batch_descriptors,.descriptorSetCount=1,.pSetLayouts=&m->set};
    CUresult r=convert(vkAllocateDescriptorSets(c->device,&ai,&set));
    if(r) return r;
    VkWriteDescriptorSet writes[4]={0};
    for(uint32_t i=0;i<abi->buffers;i++) writes[i]=(VkWriteDescriptorSet){
        .sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=descriptor_binding(abi,i),
        .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo=&infos[i]};
    vkUpdateDescriptorSets(c->device,abi->buffers,writes,0,NULL);
    VkCommandBuffer cmd=c->cached_command_buffer;
    if(c->batch_count) {
        /* Previous shader writes must be visible to the next shader.
         * Also establish execution order for write-after-read cases. */
        VkMemoryBarrier barrier={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,NULL,0,NULL);
    }
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m->pipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m->layout,0,1,&set,0,NULL);
    vkCmdPushConstants(cmd,m->layout,VK_SHADER_STAGE_COMPUTE_BIT,0,4*abi->scalars,scalar);
    vkCmdDispatch(cmd,grid_x,1,1);
    c->batch_count++;
    return KUDA_SUCCESS;
}

static CUresult launch(CUcontext ctx,CUfunction f,const struct kuda_launch_cfg *cfg) {
    if(cfg->stream || cfg->smem || cfg->block[0]!=64 || cfg->block[1]!=1 || cfg->block[2]!=1 || cfg->grid[1]!=1 || cfg->grid[2]!=1)return KUDA_ERROR_NOT_SUPPORTED;
    struct context *c=ctx->be_priv;struct module *m=f->mod->be_priv;
    const struct shader_abi *abi=m->abi;
    if(cfg->params_size!=8*abi->buffers+4*abi->scalars||!cfg->params)return KUDA_ERROR_INVALID_VALUE;
    CUdeviceptr p[4]={0};uint32_t scalar[4]={0};
    memcpy(p,cfg->params,8*abi->buffers);
    memcpy(scalar,(const unsigned char *)cfg->params+8*abi->buffers,4*abi->scalars);
    uint64_t elements[4]={scalar[0],scalar[0],scalar[0],scalar[0]};
    uint64_t work=scalar[0];
    if(abi->kind==OP_GEMM) {
        uint64_t rows=scalar[0],cols=scalar[1],inner=scalar[2];
        if(!rows||!cols||!inner)return KUDA_ERROR_INVALID_VALUE;
        elements[0]=rows*inner;elements[1]=inner*cols;elements[2]=rows*cols;work=elements[2];
    }
    if(abi->kind==OP_RMS || abi->kind==OP_SOFTMAX || abi->kind==OP_ROPE) {
        uint64_t rows=scalar[0],cols=scalar[1],n=rows*cols;
        if(!rows||!cols||n>UINT32_MAX)return KUDA_ERROR_INVALID_VALUE;
        elements[0]=elements[1]=elements[2]=n;
        work=rows;
        if(abi->kind==OP_RMS){float eps;memcpy(&eps,&scalar[2],4);if(!isfinite(eps)||eps<=0.0f)return KUDA_ERROR_INVALID_VALUE;elements[1]=cols;}
        if(abi->kind==OP_ROPE){if(cols%2)return KUDA_ERROR_INVALID_VALUE;work=n/2;}
    }
    if (abi->kind == OP_KV_APPEND || abi->kind == OP_ATTN_SHARED) {
        /* dim, current token, cache capacity, reserved (all uint32_t).
         * Both shader images are fixed to dim<=128, capacity<=128. */
        uint64_t dim=scalar[0],token=scalar[1],capacity=scalar[2];
        if (!dim || dim>128u || !capacity || capacity>128u ||
            token>=capacity || scalar[3]!=0u) return KUDA_ERROR_INVALID_VALUE;
        uint64_t n=dim*capacity;
        for(unsigned i=0;i<abi->buffers;i++) elements[i]=n;
        work=(abi->kind == OP_KV_APPEND)?dim:1u;
        uint32_t required_grid=(abi->kind == OP_KV_APPEND)?(uint32_t)((dim+63u)/64u):1u;
        if(cfg->grid[0]!=required_grid)return KUDA_ERROR_INVALID_VALUE;
    }
    if(!work || (uint64_t)cfg->grid[0]*64<work || (uint64_t)cfg->grid[0]*64>UINT32_MAX)return KUDA_ERROR_INVALID_VALUE;
    VkDescriptorBufferInfo infos[4]={0};struct allocation *a[4]={0};
    for(unsigned i=0;i<abi->buffers;i++) {
        if(elements[i]>UINT32_MAX || elements[i]>SIZE_MAX/4)return KUDA_ERROR_INVALID_VALUE;
        size_t bytes=(size_t)elements[i]*4;
        a[i]=find_range(ctx,p[i],bytes);if(!a[i])return KUDA_ERROR_INVALID_VALUE;
        /* P5-23: keep the legacy seven-kernel ABI strict. Only the two
         * trusted Attention kernels may bind aligned subregions of an
         * allocation and reuse one VkBuffer for disjoint descriptors. */
        const int attention=(abi->kind==OP_KV_APPEND || abi->kind==OP_ATTN_SHARED);
        const VkDeviceSize offset=(VkDeviceSize)(p[i]-a[i]->base);
        if(!attention && offset!=0u)return KUDA_ERROR_NOT_SUPPORTED;
        if(attention) {
            VkDeviceSize alignment=(VkDeviceSize)
                gpu[ctx->dev].prop.limits.minStorageBufferOffsetAlignment;
            if(!alignment)alignment=1u;
            if((offset & 3u)!=0u || (offset % alignment)!=0u)
                return KUDA_ERROR_INVALID_VALUE;
        }
        for(unsigned j=0;j<i;j++)if(a[i]==a[j]) {
            if(!attention)return KUDA_ERROR_NOT_SUPPORTED;
            /* Same allocation is legal when the actual shader ranges do
             * not overlap. Overflow is impossible after find_range. */
            const VkDeviceSize prev_begin=infos[j].offset;
            const VkDeviceSize prev_end=prev_begin+infos[j].range;
            const VkDeviceSize curr_end=offset+(VkDeviceSize)bytes;
            if(offset<prev_end && prev_begin<curr_end)
                return KUDA_ERROR_INVALID_VALUE;
        }
        infos[i]=(VkDescriptorBufferInfo){
            .buffer=a[i]->buffer,.offset=offset,.range=(VkDeviceSize)bytes};
    }
    if(c->batch_open) return batch_record(c,m,abi,infos,scalar,cfg->grid[0]);
    CUresult r=KUDA_SUCCESS;
    VkDescriptorPool temporary_pool=VK_NULL_HANDLE;
    /* Earlier synchronous submission completed before this function returned.
     * Reset the recorded command first; updates must not affect an executable
     * command buffer referencing this descriptor set. */
    /* A/B runtime selection: the rest of the compute launch remains identical.
     * "auto" is a provisional policy based on the prior two-GPU experiment;
     * use explicit modes for benchmarking. */
    const char *policy=getenv("KUDA_DESCRIPTOR_MODE");
    int persistent=0;
    if(!policy || !strcmp(policy,"auto"))
        persistent=(gpu[ctx->dev].prop.vendorID==0x1002);
    else if(!strcmp(policy,"persistent")) persistent=1;
    else if(!strcmp(policy,"transient")) persistent=0;
    else return KUDA_ERROR_INVALID_VALUE;

    /* The previous launch is complete: this context is synchronous only.
     * Reset before changing a descriptor set referenced by older commands. */
    if(c->cached_command_pool)
        TRY(vkResetCommandPool(c->device,c->cached_command_pool,0));
    VkDescriptorPool *pool=persistent?&m->descriptor_pool:&temporary_pool;
    if(!*pool) {
        VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=abi->buffers};
        VkDescriptorPoolCreateInfo dp={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};
        TRY(vkCreateDescriptorPool(c->device,&dp,NULL,pool));
    }
    VkDescriptorSet set=VK_NULL_HANDLE;
    if(persistent && m->descriptor_set) set=m->descriptor_set;
    else {
        VkDescriptorSetAllocateInfo sa={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool=*pool,.descriptorSetCount=1,.pSetLayouts=&m->set};
        TRY(vkAllocateDescriptorSets(c->device,&sa,&set));
        if(persistent) m->descriptor_set=set;
    }
    VkWriteDescriptorSet writes[4]={0};for(uint32_t i=0;i<abi->buffers;i++)writes[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=descriptor_binding(abi,i),.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&infos[i]};vkUpdateDescriptorSets(c->device,abi->buffers,writes,0,NULL);
    /* Synchronous-only context: previous dispatch is complete before reuse. */
    if(!c->cached_command_pool) {
        VkCommandPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex=c->family,.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT};
        TRY(vkCreateCommandPool(c->device,&pi,NULL,&c->cached_command_pool));
    }
    if(!c->cached_command_buffer) {
        VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool=c->cached_command_pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
        TRY(vkAllocateCommandBuffers(c->device,&ai,&c->cached_command_buffer));
    }
    if(!c->cached_launch_fence) {
        VkFenceCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        TRY(vkCreateFence(c->device,&fi,NULL,&c->cached_launch_fence));
    }
    /* Reset before updating descriptor bindings / recording the next dispatch. */
    VkCommandBuffer cmd=c->cached_command_buffer;
    VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};TRY(vkBeginCommandBuffer(cmd,&bi));
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m->pipeline);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m->layout,0,1,&set,0,NULL);vkCmdPushConstants(cmd,m->layout,VK_SHADER_STAGE_COMPUTE_BIT,0,4*abi->scalars,scalar);vkCmdDispatch(cmd,cfg->grid[0],1,1);
    VkMemoryBarrier barrier={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,NULL,0,NULL);TRY(vkEndCommandBuffer(cmd));
    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount=1,.pCommandBuffers=&cmd};
    TRY(vkResetFences(c->device,1,&c->cached_launch_fence));
    TRY(vkQueueSubmit(c->queue,1,&si,c->cached_launch_fence));
    r=convert(vkWaitForFences(c->device,1,&c->cached_launch_fence,VK_TRUE,UINT64_MAX));
    if(r) (void)vkDeviceWaitIdle(c->device);
done:
    /* The command pool and fence remain owned by the context. */
    if(temporary_pool) vkDestroyDescriptorPool(c->device,temporary_pool,NULL);
    return r;
}
static CUresult batch_finish(CUcontext ctx) {
    struct context *c=ctx->be_priv;
    if(!c->batch_open) return KUDA_ERROR_INVALID_VALUE;
    VkCommandBuffer cmd=c->cached_command_buffer;
    CUresult r=KUDA_SUCCESS;
    if(c->batch_count) {
        VkMemoryBarrier barrier={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_HOST_WRITE_BIT};
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,NULL,0,NULL);
    }
    r=convert(vkEndCommandBuffer(cmd));
    if(r==KUDA_SUCCESS && c->batch_count) {
        r=convert(vkResetFences(c->device,1,&c->cached_launch_fence));
        if(r==KUDA_SUCCESS) {
            VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount=1,.pCommandBuffers=&cmd};
            r=convert(vkQueueSubmit(c->queue,1,&si,c->cached_launch_fence));
            if(r==KUDA_SUCCESS)
                r=convert(vkWaitForFences(c->device,1,&c->cached_launch_fence,VK_TRUE,UINT64_MAX));
            if(r!=KUDA_SUCCESS) (void)vkDeviceWaitIdle(c->device);
        }
    }
    c->batch_open=0;
    c->batch_count=0;
    return r;
}
CUresult kuda_vk_batch_begin(CUcontext ctx) {
    if(!kuda_ctx_live(ctx) || kuda_ctx_current!=ctx) return KUDA_ERROR_INVALID_CONTEXT;
    if(ctx->be->launch!=launch) return KUDA_ERROR_NOT_SUPPORTED;
    struct context *c=ctx->be_priv;
    if(c->batch_open) return KUDA_ERROR_INVALID_VALUE;
    CUresult r=KUDA_SUCCESS;
    if(!c->cached_command_pool) {
        VkCommandPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex=c->family,.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT};
        r=convert(vkCreateCommandPool(c->device,&pi,NULL,&c->cached_command_pool));
        if(r) return r;
    }
    if(!c->cached_command_buffer) {
        VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool=c->cached_command_pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
        r=convert(vkAllocateCommandBuffers(c->device,&ai,&c->cached_command_buffer));
        if(r) return r;
    }
    if(!c->cached_launch_fence) {
        VkFenceCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        r=convert(vkCreateFence(c->device,&fi,NULL,&c->cached_launch_fence));
        if(r) return r;
    }
    if(!c->batch_descriptors) {
        VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount=4u*KUDA_BATCH_MAX};
        VkDescriptorPoolCreateInfo dp={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets=KUDA_BATCH_MAX,.poolSizeCount=1,.pPoolSizes=&ps};
        r=convert(vkCreateDescriptorPool(c->device,&dp,NULL,&c->batch_descriptors));
        if(r) return r;
    }
    /* The previous synchronous launch or batch was fully waited on. */
    r=convert(vkResetCommandPool(c->device,c->cached_command_pool,0));
    if(r) return r;
    r=convert(vkResetDescriptorPool(c->device,c->batch_descriptors,0));
    if(r) return r;
    VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    r=convert(vkBeginCommandBuffer(c->cached_command_buffer,&bi));
    if(r) return r;
    c->batch_count=0;
    c->batch_open=1;
    return KUDA_SUCCESS;
}
CUresult kuda_vk_batch_end(CUcontext ctx) {
    if(!kuda_ctx_live(ctx) || kuda_ctx_current!=ctx) return KUDA_ERROR_INVALID_CONTEXT;
    if(ctx->be->launch!=launch) return KUDA_ERROR_NOT_SUPPORTED;
    return batch_finish(ctx);
}

static CUresult stream_unsupported(CUstream s){(void)s;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult stream_sync(CUcontext ctx,CUstream s){if(s)return KUDA_ERROR_NOT_SUPPORTED;return ctx_sync(ctx);}
static CUresult stream_wait(CUcontext c,CUstream s,CUevent e,unsigned f){(void)c;(void)s;(void)e;(void)f;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult event_unsupported(CUevent e){(void)e;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult event_record(CUevent e,CUstream s){(void)e;(void)s;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult event_elapsed(CUevent a,CUevent b,float *m){(void)a;(void)b;(void)m;return KUDA_ERROR_NOT_SUPPORTED;}
static const struct kuda_backend backend={.name="vulkan-experimental",.probe=probe,.device_name=device_name,.device_attr=device_attr,.device_total_mem=device_total,.ctx_create=ctx_create,.ctx_destroy=ctx_destroy,.ctx_sync=ctx_sync,.module_load_image=module_load_image,.module_load=module_load,.module_unload=module_unload,.mem_alloc=mem_alloc,.mem_free=mem_free,.mem_info=mem_info,.memcpy_h2d=h2d,.memcpy_d2h=d2h,.memcpy_d2d=d2d,.memset_d8=set8,.memset_d32=set32,.launch=launch,.stream_create=stream_unsupported,.stream_destroy=stream_unsupported,.stream_sync=stream_sync,.stream_query=stream_sync,.stream_wait_event=stream_wait,.event_create=event_unsupported,.event_destroy=event_unsupported,.event_record=event_record,.event_sync=event_unsupported,.event_query=event_unsupported,.event_elapsed=event_elapsed};
const struct kuda_backend *kuda_backend_bsp(void){const char *s=getenv("KUDA_BACKEND");return s && !strcmp(s,"vulkan")?&backend:NULL;}
