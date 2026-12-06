#!/usr/bin/env bash
# Experimental KUDA Vulkan BSP, isolated from upstream sources.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
SRC="$REPO/kuda/libs/kuda"
BASE=10ad462790b4ad101bee3f07a3b177040aaf855a
[[ $(git -C "$REPO" rev-parse HEAD) == "$BASE" ]] || { echo 'Unexpected upstream revision'; exit 1; }
[[ -z $(git -C "$REPO" status --porcelain) ]] || { echo 'Upstream working tree not clean'; exit 1; }
mkdir -p "$LAB/build"
OUT=$(mktemp -d "$LAB/build/p5-02.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\n' "$OUT"
cd "$OUT"
for tool in gcc ar python3 glslangValidator spirv-val; do command -v "$tool"; done
cat > vecadd.comp <<'GLSL'
#version 450
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(set=0,binding=0,std430) readonly buffer A { float x[]; } a;
layout(set=0,binding=1,std430) readonly buffer B { float x[]; } b;
layout(set=0,binding=2,std430) writeonly buffer C { float x[]; } c;
layout(push_constant) uniform Params { uint n; } p;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i<p.n) c.x[i]=a.x[i]+b.x[i];
}
GLSL
glslangValidator -V --target-env vulkan1.0 -o vecadd.spv vecadd.comp
spirv-val --target-env vulkan1.0 vecadd.spv
sha256sum vecadd.spv
# Pin the accepted image to this exact trusted shader, rather than claiming
# arbitrary SPIR-V modules can be loaded without ABI reflection.
python3 - <<'PY'
from pathlib import Path
import struct
b=Path('vecadd.spv').read_bytes()
w=struct.unpack('<'+'I'*(len(b)//4),b)
Path('vecadd_image.h').write_text('static const uint32_t vecadd_image[] = {\n'+''.join('    '+', '.join(hex(x)+'u' for x in w[i:i+8])+',\n' for i in range(0,len(w),8))+'};\n')
PY
cat > backend_vulkan.c <<'C'
/* Experimental Linux BSP, synchronous fixed-ABI vector addition only. */
#include "internal.h"
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vecadd_image.h"

#define MAX_DEV 32
static VkInstance instance;
static struct gpu { VkPhysicalDevice phys; VkPhysicalDeviceProperties prop; uint32_t family; } gpu[MAX_DEV];
static int ngpu;
static uint64_t next_addr=UINT64_C(0x100000000);
struct allocation { struct allocation *next; CUdeviceptr base; size_t size; VkBuffer buffer; VkDeviceMemory memory; unsigned char *mapped; };
struct context { VkDevice device; VkQueue queue; uint32_t family; VkPhysicalDeviceMemoryProperties mem; struct allocation *allocs; };
struct module { VkShaderModule shader; VkDescriptorSetLayout set; VkPipelineLayout layout; VkPipeline pipeline; };
static CUresult convert(VkResult r) {
    if(r==VK_SUCCESS) return KUDA_SUCCESS;
    fprintf(stderr,"[Vulkan] VkResult=%d\n",(int)r);
    if(r==VK_ERROR_OUT_OF_HOST_MEMORY || r==VK_ERROR_OUT_OF_DEVICE_MEMORY) return KUDA_ERROR_OUT_OF_MEMORY;
    if(r==VK_ERROR_DEVICE_LOST) return KUDA_ERROR_LAUNCH_FAILED;
    return KUDA_ERROR_UNKNOWN;
}
#define TRY(expr) do { r=convert(expr); if(r!=KUDA_SUCCESS) goto done; } while(0)
static void finish_instance(void) { if(instance) vkDestroyInstance(instance,NULL); instance=VK_NULL_HANDLE; }
static int probe(void) {
    VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.pApplicationName="KUDA experimental BSP",.apiVersion=VK_API_VERSION_1_0};
    VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    if(vkCreateInstance(&ci,NULL,&instance)!=VK_SUCCESS) return 0;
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
static CUresult ctx_destroy(CUcontext ctx) {
    struct context *c=ctx->be_priv; CUresult r=convert(vkDeviceWaitIdle(c->device));
    while(c->allocs){struct allocation *a=c->allocs;c->allocs=a->next;release_alloc(c,a);}
    vkDestroyDevice(c->device,NULL);free(c);ctx->be_priv=NULL;return r;
}
static CUresult ctx_sync(CUcontext ctx) { struct context *c=ctx->be_priv;return convert(vkQueueWaitIdle(c->queue)); }
static struct allocation *find_range(CUcontext ctx,CUdeviceptr p,size_t n) {
    struct context *c=ctx->be_priv;
    for(struct allocation *a=c->allocs;a;a=a->next)if(p>=a->base && p-a->base<=a->size && n<=a->size-(size_t)(p-a->base))return a;
    return NULL;
}
static unsigned char *mapped_range(CUcontext ctx,CUdeviceptr p,size_t n) {struct allocation *a=find_range(ctx,p,n);return a?a->mapped+(size_t)(p-a->base):NULL;}
static CUresult mem_alloc(CUcontext ctx,CUdeviceptr *ptr,size_t n) {
    struct context *c=ctx->be_priv; CUresult r=KUDA_SUCCESS;
    if(n>gpu[ctx->dev].prop.limits.maxStorageBufferRange)return KUDA_ERROR_NOT_SUPPORTED;
    uint64_t stride=((uint64_t)n+255u)&~UINT64_C(255);stride+=256u;
    if(stride>UINT64_MAX-next_addr)return KUDA_ERROR_OUT_OF_MEMORY;
    struct allocation *a=calloc(1,sizeof(*a));if(!a)return KUDA_ERROR_OUT_OF_MEMORY;
    VkBufferCreateInfo b={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=n,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    TRY(vkCreateBuffer(c->device,&b,NULL,&a->buffer));
    VkMemoryRequirements req;vkGetBufferMemoryRequirements(c->device,a->buffer,&req);
    uint32_t t=UINT32_MAX;
    for(uint32_t i=0;i<c->mem.memoryTypeCount;i++){
        VkMemoryPropertyFlags f=c->mem.memoryTypes[i].propertyFlags;
        const VkMemoryPropertyFlags needed=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if((req.memoryTypeBits&(UINT32_C(1)<<i)) && (f&needed)==needed){t=i;break;}
    }
    if(t==UINT32_MAX){r=KUDA_ERROR_NOT_SUPPORTED;goto done;}
    VkMemoryAllocateInfo m={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=req.size,.memoryTypeIndex=t};
    TRY(vkAllocateMemory(c->device,&m,NULL,&a->memory));TRY(vkBindBufferMemory(c->device,a->buffer,a->memory,0));
    void *map=NULL;TRY(vkMapMemory(c->device,a->memory,0,VK_WHOLE_SIZE,0,&map));a->mapped=map;
    a->size=n;a->base=next_addr;next_addr+=stride;a->next=c->allocs;c->allocs=a;*ptr=a->base;return KUDA_SUCCESS;
done:release_alloc(c,a);return r;
}
static CUresult mem_free(CUcontext ctx,CUdeviceptr p){struct context *c=ctx->be_priv;for(struct allocation **pp=&c->allocs;*pp;pp=&(*pp)->next)if((*pp)->base==p){struct allocation *a=*pp;*pp=a->next;release_alloc(c,a);return KUDA_SUCCESS;}return KUDA_ERROR_INVALID_VALUE;}
static CUresult mem_info(CUcontext ctx,size_t *f,size_t *t){(void)ctx;(void)f;(void)t;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult h2d(CUcontext ctx,CUdeviceptr p,const void *s,size_t n){void *d=mapped_range(ctx,p,n);if(!d)return KUDA_ERROR_INVALID_VALUE;memcpy(d,s,n);return KUDA_SUCCESS;}
static CUresult d2h(CUcontext ctx,void *d,CUdeviceptr p,size_t n){const void *s=mapped_range(ctx,p,n);if(!s)return KUDA_ERROR_INVALID_VALUE;memcpy(d,s,n);return KUDA_SUCCESS;}
static CUresult d2d(CUcontext ctx,CUdeviceptr d,CUdeviceptr s,size_t n){void *dp=mapped_range(ctx,d,n);const void *sp=mapped_range(ctx,s,n);if(!dp||!sp)return KUDA_ERROR_INVALID_VALUE;memmove(dp,sp,n);return KUDA_SUCCESS;}
static CUresult set8(CUcontext ctx,CUdeviceptr p,unsigned char v,size_t n){void *d=mapped_range(ctx,p,n);if(!d)return KUDA_ERROR_INVALID_VALUE;memset(d,v,n);return KUDA_SUCCESS;}
static CUresult set32(CUcontext ctx,CUdeviceptr p,unsigned int v,size_t n){if(n>SIZE_MAX/4 || p%4)return KUDA_ERROR_INVALID_VALUE;unsigned char *d=mapped_range(ctx,p,n*4);if(!d)return KUDA_ERROR_INVALID_VALUE;for(size_t i=0;i<n;i++)memcpy(d+i*4,&v,4);return KUDA_SUCCESS;}
static void release_module(struct context *c,struct module *m){if(m->pipeline)vkDestroyPipeline(c->device,m->pipeline,NULL);if(m->layout)vkDestroyPipelineLayout(c->device,m->layout,NULL);if(m->set)vkDestroyDescriptorSetLayout(c->device,m->set,NULL);if(m->shader)vkDestroyShaderModule(c->device,m->shader,NULL);free(m);}
static CUresult module_load_image(CUmodule mod,const void *image,size_t size) {
    if(size==(size_t)-1)return KUDA_ERROR_NOT_SUPPORTED; /* require bounded kuModuleLoad */
    if(size!=sizeof(vecadd_image)||memcmp(image,vecadd_image,size))return KUDA_ERROR_INVALID_IMAGE;
    struct context *c=mod->ctx->be_priv; CUresult r=KUDA_SUCCESS;
    struct module *m=calloc(1,sizeof(*m));if(!m)return KUDA_ERROR_OUT_OF_MEMORY;
    VkShaderModuleCreateInfo sm={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=sizeof(vecadd_image),.pCode=vecadd_image};TRY(vkCreateShaderModule(c->device,&sm,NULL,&m->shader));
    VkDescriptorSetLayoutBinding bindings[3]={0};for(uint32_t i=0;i<3;i++)bindings[i]=(VkDescriptorSetLayoutBinding){.binding=i,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo sl={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=3,.pBindings=bindings};TRY(vkCreateDescriptorSetLayout(c->device,&sl,NULL,&m->set));
    VkPushConstantRange pc={.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.offset=0,.size=4};
    VkPipelineLayoutCreateInfo pl={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&m->set,.pushConstantRangeCount=1,.pPushConstantRanges=&pc};TRY(vkCreatePipelineLayout(c->device,&pl,NULL,&m->layout));
    VkComputePipelineCreateInfo cp={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=m->shader,.pName="main"},.layout=m->layout};TRY(vkCreateComputePipelines(c->device,VK_NULL_HANDLE,1,&cp,NULL,&m->pipeline));
    mod->be_priv=m;mod->nkernels=1;struct kuda_kernel_info *k=&mod->kernels[0];strcpy(k->name,"vec_add");k->nparams=4;k->param_total=28;
    for(unsigned i=0;i<4;i++)k->params[i]=(struct kuda_param){.ordinal=(uint16_t)i,.offset=(uint16_t)(i*8),.size=(uint16_t)(i==3?4:8)};
    return KUDA_SUCCESS;
done:release_module(c,m);return r;
}
static CUresult module_load(CUmodule mod){(void)mod;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult module_unload(CUmodule mod){release_module(mod->ctx->be_priv,mod->be_priv);return KUDA_SUCCESS;}
static CUresult launch(CUcontext ctx,CUfunction f,const struct kuda_launch_cfg *cfg) {
    if(cfg->stream || cfg->smem || cfg->block[0]!=64 || cfg->block[1]!=1 || cfg->block[2]!=1 || cfg->grid[1]!=1 || cfg->grid[2]!=1)return KUDA_ERROR_NOT_SUPPORTED;
    if(cfg->params_size!=28||!cfg->params)return KUDA_ERROR_INVALID_VALUE;
    CUdeviceptr p[3];uint32_t n;memcpy(p,cfg->params,24);memcpy(&n,(const unsigned char *)cfg->params+24,4);
    if(!n || (uint64_t)cfg->grid[0]*64<n || (uint64_t)cfg->grid[0]*64>UINT32_MAX)return KUDA_ERROR_INVALID_VALUE;
    size_t bytes=(size_t)n*4;
    struct context *c=ctx->be_priv;struct module *m=f->mod->be_priv;
    VkDescriptorBufferInfo infos[3]={0};struct allocation *a[3];
    for(unsigned i=0;i<3;i++){a[i]=find_range(ctx,p[i],bytes);if(!a[i])return KUDA_ERROR_INVALID_VALUE;if(p[i]!=a[i]->base)return KUDA_ERROR_NOT_SUPPORTED;infos[i]=(VkDescriptorBufferInfo){.buffer=a[i]->buffer,.offset=0,.range=bytes};}
    if(a[0]==a[1]||a[0]==a[2]||a[1]==a[2])return KUDA_ERROR_NOT_SUPPORTED;
    CUresult r=KUDA_SUCCESS;VkDescriptorPool pool=VK_NULL_HANDLE;VkCommandPool commands=VK_NULL_HANDLE;VkFence fence=VK_NULL_HANDLE;
    VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=3};VkDescriptorPoolCreateInfo dp={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};TRY(vkCreateDescriptorPool(c->device,&dp,NULL,&pool));
    VkDescriptorSetAllocateInfo sa={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=pool,.descriptorSetCount=1,.pSetLayouts=&m->set};VkDescriptorSet set;TRY(vkAllocateDescriptorSets(c->device,&sa,&set));
    VkWriteDescriptorSet writes[3]={0};for(uint32_t i=0;i<3;i++)writes[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=i,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&infos[i]};vkUpdateDescriptorSets(c->device,3,writes,0,NULL);
    VkCommandPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=c->family};TRY(vkCreateCommandPool(c->device,&pi,NULL,&commands));
    VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=commands,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};VkCommandBuffer cmd;TRY(vkAllocateCommandBuffers(c->device,&ai,&cmd));
    VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};TRY(vkBeginCommandBuffer(cmd,&bi));
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m->pipeline);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m->layout,0,1,&set,0,NULL);vkCmdPushConstants(cmd,m->layout,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&n);vkCmdDispatch(cmd,cfg->grid[0],1,1);
    VkMemoryBarrier barrier={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,NULL,0,NULL);TRY(vkEndCommandBuffer(cmd));
    VkFenceCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};TRY(vkCreateFence(c->device,&fi,NULL,&fence));VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};TRY(vkQueueSubmit(c->queue,1,&si,fence));
    r=convert(vkWaitForFences(c->device,1,&fence,VK_TRUE,UINT64_MAX));if(r) (void)vkDeviceWaitIdle(c->device);
done:if(fence)vkDestroyFence(c->device,fence,NULL);if(commands)vkDestroyCommandPool(c->device,commands,NULL);if(pool)vkDestroyDescriptorPool(c->device,pool,NULL);return r;
}
static CUresult stream_unsupported(CUstream s){(void)s;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult stream_sync(CUcontext ctx,CUstream s){if(s)return KUDA_ERROR_NOT_SUPPORTED;return ctx_sync(ctx);}
static CUresult stream_wait(CUcontext c,CUstream s,CUevent e,unsigned f){(void)c;(void)s;(void)e;(void)f;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult event_unsupported(CUevent e){(void)e;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult event_record(CUevent e,CUstream s){(void)e;(void)s;return KUDA_ERROR_NOT_SUPPORTED;}
static CUresult event_elapsed(CUevent a,CUevent b,float *m){(void)a;(void)b;(void)m;return KUDA_ERROR_NOT_SUPPORTED;}
static const struct kuda_backend backend={.name="vulkan-experimental",.probe=probe,.device_name=device_name,.device_attr=device_attr,.device_total_mem=device_total,.ctx_create=ctx_create,.ctx_destroy=ctx_destroy,.ctx_sync=ctx_sync,.module_load_image=module_load_image,.module_load=module_load,.module_unload=module_unload,.mem_alloc=mem_alloc,.mem_free=mem_free,.mem_info=mem_info,.memcpy_h2d=h2d,.memcpy_d2h=d2h,.memcpy_d2d=d2d,.memset_d8=set8,.memset_d32=set32,.launch=launch,.stream_create=stream_unsupported,.stream_destroy=stream_unsupported,.stream_sync=stream_sync,.stream_query=stream_sync,.stream_wait_event=stream_wait,.event_create=event_unsupported,.event_destroy=event_unsupported,.event_record=event_record,.event_sync=event_unsupported,.event_query=event_unsupported,.event_elapsed=event_elapsed};
const struct kuda_backend *kuda_backend_bsp(void){const char *s=getenv("KUDA_BACKEND");return s && !strcmp(s,"vulkan")?&backend:NULL;}
C
cat > test_vulkan.c <<'C'
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#define EXPECT(call,want) do{CUresult r=(call);if(r!=(want)){fprintf(stderr,"FAIL line %d: %s got=%d expected=%d\n",__LINE__,#call,r,(want));exit(1);}}while(0)
#define OK(call) EXPECT(call,KUDA_SUCCESS)
#define NEED(cond) do{if(!(cond)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#cond);exit(1);}}while(0)
static void run(CUfunction f,unsigned n){
    size_t cap=(size_t)n+16,bytes=cap*sizeof(float);float *a=malloc(bytes),*b=malloc(bytes),*c=malloc(bytes);NEED(a&&b&&c);
    CUdeviceptr da,db,dc;OK(kuMemAlloc(&da,bytes));OK(kuMemAlloc(&db,bytes));OK(kuMemAlloc(&dc,bytes));
    EXPECT(kuMemcpyHtoD(da+bytes-1,a,2),KUDA_ERROR_INVALID_VALUE);
    for(size_t i=0;i<cap;i++){a[i]=(float)i;b[i]=(float)(i*2);c[i]=-123.0f;}
    OK(kuMemcpyHtoD(da,a,bytes));OK(kuMemcpyHtoD(db,b,bytes));OK(kuMemcpyHtoD(dc,c,bytes));
    void *args[]={&da,&db,&dc,&n};unsigned grid=(n+63)/64;
    EXPECT(kuLaunchKernel(f,grid,1,1,32,1,1,0,NULL,args,NULL),KUDA_ERROR_NOT_SUPPORTED);
    CUdeviceptr bad=dc+bytes;void *badargs[]={&da,&db,&bad,&n};
    EXPECT(kuLaunchKernel(f,grid,1,1,64,1,1,0,NULL,badargs,NULL),KUDA_ERROR_INVALID_VALUE);
    for(unsigned pass=0;pass<2;pass++){
        if(pass){for(size_t i=0;i<cap;i++)b[i]=(float)(4*i+1);OK(kuMemcpyHtoD(db,b,bytes));}
        OK(kuLaunchKernel(f,grid,1,1,64,1,1,0,NULL,args,NULL));OK(kuCtxSynchronize());OK(kuMemcpyDtoH(c,dc,bytes));
        for(size_t i=0;i<cap;i++){float want=i<n?a[i]+b[i]:-123.0f;if(c[i]!=want){fprintf(stderr,"FAIL n=%u pass=%u i=%zu got=%g want=%g\n",n,pass,i,c[i],want);exit(1);}}
    }
    OK(kuMemFree(da));EXPECT(kuMemFree(da),KUDA_ERROR_INVALID_VALUE);OK(kuMemFree(db));OK(kuMemFree(dc));free(a);free(b);free(c);
    printf("[PASS] kuLaunchKernel n=%u: 2 launches, %u results + 32 guard checks\n",n,2*n);
}
int main(int argc,char **argv){NEED(argc==3);CUdevice dev;CUcontext ctx;CUmodule mod;CUfunction f;char name[256];int count;
    OK(kuInit(0));OK(kuDeviceGetCount(&count));NEED(count>0);OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));printf("KUDA device: %s\n",name);NEED(!strncmp(name,"KUDA Vulkan: ",13));NEED(strstr(name,argv[1]));
    OK(kuCtxCreate(&ctx,0,dev));OK(kuModuleLoad(&mod,argv[2]));EXPECT(kuModuleGetFunction(&f,mod,"missing"),KUDA_ERROR_NOT_FOUND);OK(kuModuleGetFunction(&f,mod,"vec_add"));
    CUstream s;EXPECT(kuStreamCreate(&s,0),KUDA_ERROR_NOT_SUPPORTED);CUevent e;EXPECT(kuEventCreate(&e,0),KUDA_ERROR_NOT_SUPPORTED);
    run(f,1);run(f,257);run(f,4099);
    CUdeviceptr leak;OK(kuMemAlloc(&leak,64));OK(kuCtxDestroy(ctx)); /* owned module and allocation cleaned by ctx */
    puts("[PASS] KUDA Vulkan fixed-ABI regression");return 0;
}
C
echo '========== BUILD CORE AND EXPERIMENTAL BSP =========='
for name in api backend_sim bsp_default cubin fatbin launch mem module occupancy qmd stream; do
    gcc -std=gnu11 -O2 -g -Wall -Wextra -I"$SRC/include" -I"$SRC/src" -c "$SRC/src/$name.c" -o "$name.o"
done
ar rcs libkuda.a api.o backend_sim.o bsp_default.o cubin.o fatbin.o launch.o mem.o module.o occupancy.o qmd.o stream.o
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" -c backend_vulkan.c -o backend_vulkan.o
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" test_vulkan.c backend_vulkan.o libkuda.a -lvulkan -lm -o test_vulkan
# Explicit BSP object precedes core archive so strong symbol wins.
nm test_vulkan | grep ' T kuda_backend_bsp$'
echo '========== CPU FALLBACK REGRESSION =========='
gcc -std=gnu11 -O2 -g -Wall -Wextra -I"$SRC/include" -I"$SRC/src" "$LAB/host-port/tests/smoke.c" backend_vulkan.o libkuda.a -lvulkan -lm -o smoke
env -u KUDA_BACKEND ./smoke
status=0
for spec in 'NVIDIA NVIDIA nvidia_icd.json 0x10de' 'AMD AMD radeon_icd.x86_64.json 0x1002'; do
    read -r label needle manifest vendor <<< "$spec"
    echo "========== KUDA DISPATCH: $label =========="
    icd="/usr/share/vulkan/icd.d/$manifest"
    if [[ ! -r "$icd" ]]; then echo "Missing $icd";status=1;continue;fi
    if env -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE KUDA_BACKEND=vulkan VK_ICD_FILENAMES="$icd" timeout 60s ./test_vulkan "$needle" vecadd.spv 2>&1 | tee "$label.log" && grep -F "vendor=$vendor" "$label.log"; then
        echo "[PASS] $label through KUDA API"
    else echo "[FAIL] $label";status=1;fi
done
echo '========== UPSTREAM INTEGRITY =========='
git -C "$REPO" status --short
printf 'RUN_DIR=%s\n' "$OUT"
((status==0)) || exit 1
echo '========== PHASE P5-02 COMPLETE =========='