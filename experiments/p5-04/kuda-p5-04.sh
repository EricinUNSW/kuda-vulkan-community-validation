#!/usr/bin/env bash
# Experimental KUDA Vulkan BSP M2: Transformer operators and GPU-resident chain.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
SRC="$REPO/kuda/libs/kuda"
BASE=10ad462790b4ad101bee3f07a3b177040aaf855a
[[ $(git -C "$REPO" rev-parse HEAD) == "$BASE" ]] || { echo 'Unexpected upstream revision'; exit 1; }
[[ -z $(git -C "$REPO" status --porcelain) ]] || { echo 'Upstream working tree not clean'; exit 1; }
mkdir -p "$LAB/build"
OUT=$(mktemp -d "$LAB/build/p5-04.XXXXXX")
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
cat > gemm.comp <<'GLSL'
#version 450
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(set=0,binding=0,std430) readonly buffer A { float x[]; } a;
layout(set=0,binding=1,std430) readonly buffer B { float x[]; } b;
layout(set=0,binding=2,std430) writeonly buffer C { float x[]; } c;
layout(push_constant) uniform Params { uint m; uint n; uint k; } p;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=p.m*p.n) return;
    uint row=i/p.n, col=i%p.n;
    float acc=0.0;
    for(uint j=0;j<p.k;j++) acc+=a.x[row*p.k+j]*b.x[j*p.n+col];
    c.x[i]=acc;
}
GLSL
cat > relu.comp <<'GLSL'
#version 450
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(set=0,binding=0,std430) readonly buffer A { float x[]; } a;
layout(set=0,binding=1,std430) writeonly buffer B { float x[]; } b;
layout(push_constant) uniform Params { uint n; } p;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i<p.n) b.x[i]=max(a.x[i],0.0);
}
GLSL
cat > rmsnorm.comp <<'GLSL'
#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0,std430) readonly buffer A {float x[];} a;
layout(set=0,binding=1,std430) readonly buffer W {float x[];} w;
layout(set=0,binding=2,std430) writeonly buffer B {float x[];} b;
layout(push_constant) uniform Params {uint rows;uint cols;float eps;} p;
void main(){
    uint row=gl_GlobalInvocationID.x;
    if(row>=p.rows) return;
    uint base=row*p.cols;
    float sum=0.0;
    for(uint j=0;j<p.cols;j++) sum+=a.x[base+j]*a.x[base+j];
    float scale=inversesqrt(sum/float(p.cols)+p.eps);
    for(uint j=0;j<p.cols;j++) b.x[base+j]=a.x[base+j]*scale*w.x[j];
}
GLSL
cat > softmax.comp <<'GLSL'
#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0,std430) readonly buffer A {float x[];} a;
layout(set=0,binding=1,std430) writeonly buffer B {float x[];} b;
layout(push_constant) uniform Params {uint rows;uint cols;} p;
void main(){
    uint row=gl_GlobalInvocationID.x;
    if(row>=p.rows) return;
    uint base=row*p.cols;
    float mx=a.x[base];
    for(uint j=1;j<p.cols;j++) mx=max(mx,a.x[base+j]);
    float sum=0.0;
    for(uint j=0;j<p.cols;j++) sum+=exp(a.x[base+j]-mx);
    for(uint j=0;j<p.cols;j++) b.x[base+j]=exp(a.x[base+j]-mx)/sum;
}
GLSL
cat > silu.comp <<'GLSL'
#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0,std430) readonly buffer A {float x[];} a;
layout(set=0,binding=1,std430) writeonly buffer B {float x[];} b;
layout(push_constant) uniform Params {uint n;} p;
void main(){
    uint i=gl_GlobalInvocationID.x;
    if(i<p.n){float x=a.x[i];float e=exp(-abs(x));b.x[i]=x>=0.0?x/(1.0+e):x*e/(1.0+e);}
}
GLSL
cat > rope.comp <<'GLSL'
#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0,std430) readonly buffer A {float x[];} a;
layout(set=0,binding=1,std430) readonly buffer T {float x[];} t;
layout(set=0,binding=2,std430) writeonly buffer B {float x[];} b;
layout(push_constant) uniform Params {uint rows;uint cols;} p;
void main(){
    uint i=gl_GlobalInvocationID.x;
    if(i>=p.rows*(p.cols/2)) return;
    uint j=2*i;
    float c=t.x[j],s=t.x[j+1],u=a.x[j],v=a.x[j+1];
    b.x[j]=u*c-v*s;b.x[j+1]=u*s+v*c;
}
GLSL
for shader in vecadd gemm relu rmsnorm softmax silu rope; do
    glslangValidator -V --target-env vulkan1.0 -o "$shader.spv" "$shader.comp"
    spirv-val --target-env vulkan1.0 "$shader.spv"
    sha256sum "$shader.spv"
done
python3 - <<'PYCODE'
from pathlib import Path
import struct
with Path('shader_images.h').open('w') as out:
    for name in ('vecadd','gemm','relu','rmsnorm','softmax','silu','rope'):
        b=Path(name+'.spv').read_bytes()
        w=struct.unpack('<'+'I'*(len(b)//4),b)
        out.write('static const uint32_t '+name+'_image[] = {\n')
        for i in range(0,len(w),8):
            out.write('    '+', '.join(hex(x)+'u' for x in w[i:i+8])+',\n')
        out.write('};\n')
PYCODE
cat > backend_vulkan.c <<'C'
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

#define MAX_DEV 32
static VkInstance instance;
static struct gpu { VkPhysicalDevice phys; VkPhysicalDeviceProperties prop; uint32_t family; } gpu[MAX_DEV];
static int ngpu;
static uint64_t next_addr=UINT64_C(0x100000000);
struct allocation { struct allocation *next; CUdeviceptr base; size_t size; VkBuffer buffer; VkDeviceMemory memory; unsigned char *mapped; };
struct context { VkDevice device; VkQueue queue; uint32_t family; VkPhysicalDeviceMemoryProperties mem; struct allocation *allocs; };
enum op_kind { OP_ADD, OP_GEMM, OP_RELU, OP_RMS, OP_SOFTMAX, OP_SILU, OP_ROPE };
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
};
struct module { const struct shader_abi *abi; VkShaderModule shader; VkDescriptorSetLayout set; VkPipelineLayout layout; VkPipeline pipeline; };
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
    const struct shader_abi *abi=NULL;
    for(size_t i=0;i<sizeof(registry)/sizeof(registry[0]);i++)
        if(size==registry[i].code_size && !memcmp(image,registry[i].code,size)) {abi=&registry[i];break;}
    if(!abi)return KUDA_ERROR_INVALID_IMAGE;
    struct context *c=mod->ctx->be_priv; CUresult r=KUDA_SUCCESS;
    struct module *m=calloc(1,sizeof(*m));if(!m)return KUDA_ERROR_OUT_OF_MEMORY;
    m->abi=abi;
    VkShaderModuleCreateInfo sm={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=abi->code_size,.pCode=abi->code};TRY(vkCreateShaderModule(c->device,&sm,NULL,&m->shader));
    VkDescriptorSetLayoutBinding bindings[3]={0};for(uint32_t i=0;i<abi->buffers;i++)bindings[i]=(VkDescriptorSetLayoutBinding){.binding=i,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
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
static CUresult module_unload(CUmodule mod){release_module(mod->ctx->be_priv,mod->be_priv);return KUDA_SUCCESS;}
static CUresult launch(CUcontext ctx,CUfunction f,const struct kuda_launch_cfg *cfg) {
    if(cfg->stream || cfg->smem || cfg->block[0]!=64 || cfg->block[1]!=1 || cfg->block[2]!=1 || cfg->grid[1]!=1 || cfg->grid[2]!=1)return KUDA_ERROR_NOT_SUPPORTED;
    struct context *c=ctx->be_priv;struct module *m=f->mod->be_priv;
    const struct shader_abi *abi=m->abi;
    if(cfg->params_size!=8*abi->buffers+4*abi->scalars||!cfg->params)return KUDA_ERROR_INVALID_VALUE;
    CUdeviceptr p[3]={0};uint32_t scalar[3]={0};
    memcpy(p,cfg->params,8*abi->buffers);
    memcpy(scalar,(const unsigned char *)cfg->params+8*abi->buffers,4*abi->scalars);
    uint64_t elements[3]={scalar[0],scalar[0],scalar[0]};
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
    if(!work || (uint64_t)cfg->grid[0]*64<work || (uint64_t)cfg->grid[0]*64>UINT32_MAX)return KUDA_ERROR_INVALID_VALUE;
    VkDescriptorBufferInfo infos[3]={0};struct allocation *a[3]={0};
    for(unsigned i=0;i<abi->buffers;i++) {
        if(elements[i]>UINT32_MAX || elements[i]>SIZE_MAX/4)return KUDA_ERROR_INVALID_VALUE;
        size_t bytes=(size_t)elements[i]*4;
        a[i]=find_range(ctx,p[i],bytes);if(!a[i])return KUDA_ERROR_INVALID_VALUE;
        if(p[i]!=a[i]->base)return KUDA_ERROR_NOT_SUPPORTED;
        for(unsigned j=0;j<i;j++)if(a[i]==a[j])return KUDA_ERROR_NOT_SUPPORTED;
        infos[i]=(VkDescriptorBufferInfo){.buffer=a[i]->buffer,.offset=0,.range=bytes};
    }
    CUresult r=KUDA_SUCCESS;VkDescriptorPool pool=VK_NULL_HANDLE;VkCommandPool commands=VK_NULL_HANDLE;VkFence fence=VK_NULL_HANDLE;
    VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=abi->buffers};VkDescriptorPoolCreateInfo dp={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};TRY(vkCreateDescriptorPool(c->device,&dp,NULL,&pool));
    VkDescriptorSetAllocateInfo sa={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=pool,.descriptorSetCount=1,.pSetLayouts=&m->set};VkDescriptorSet set;TRY(vkAllocateDescriptorSets(c->device,&sa,&set));
    VkWriteDescriptorSet writes[3]={0};for(uint32_t i=0;i<abi->buffers;i++)writes[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=i,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&infos[i]};vkUpdateDescriptorSets(c->device,abi->buffers,writes,0,NULL);
    VkCommandPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=c->family};TRY(vkCreateCommandPool(c->device,&pi,NULL,&commands));
    VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=commands,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};VkCommandBuffer cmd;TRY(vkAllocateCommandBuffers(c->device,&ai,&cmd));
    VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};TRY(vkBeginCommandBuffer(cmd,&bi));
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m->pipeline);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m->layout,0,1,&set,0,NULL);vkCmdPushConstants(cmd,m->layout,VK_SHADER_STAGE_COMPUTE_BIT,0,4*abi->scalars,scalar);vkCmdDispatch(cmd,cfg->grid[0],1,1);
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
cat > test_chain.c <<'C'
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#define EXPECT(call,want) do { CUresult rc=(call); if(rc!=(want)) { fprintf(stderr,"FAIL line %d: %s got=%d expected=%d\n",__LINE__,#call,rc,(want)); exit(1); } } while(0)
#define OK(call) EXPECT(call,KUDA_SUCCESS)
#define NEED(cond) do { if(!(cond)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#cond); exit(1); } } while(0)
static void run(CUfunction gemm,CUfunction relu,uint32_t m,uint32_t n,uint32_t k) {
    size_t na=(size_t)m*k,nb=(size_t)k*n,nc=(size_t)m*n,cap=nc+16;
    float *a=malloc(na*4),*b=malloc(nb*4),*c=malloc(cap*4),*d=malloc(cap*4),*ref=malloc(nc*4);
    NEED(a&&b&&c&&d&&ref);
    CUdeviceptr da,db,dc,dd;
    OK(kuMemAlloc(&da,na*4));OK(kuMemAlloc(&db,nb*4));OK(kuMemAlloc(&dc,cap*4));OK(kuMemAlloc(&dd,cap*4));
    uint32_t len=(uint32_t)nc,grid=(len+63)/64;
    void *gargs[]={&da,&db,&dc,&m,&n,&k};void *rargs[]={&dc,&dd,&len};
    CUdeviceptr too_short=dc+cap*4-4;
    void *badargs[]={&da,&db,&too_short,&m,&n,&k};
    if(nc>1) EXPECT(kuLaunchKernel(gemm,grid,1,1,64,1,1,0,NULL,badargs,NULL),KUDA_ERROR_INVALID_VALUE);
    uint32_t zero=0;void *zeroargs[]={&da,&db,&dc,&m,&n,&zero};
    EXPECT(kuLaunchKernel(gemm,grid,1,1,64,1,1,0,NULL,zeroargs,NULL),KUDA_ERROR_INVALID_VALUE);
    unsigned negative=0,positive=0;
    for(unsigned pass=0;pass<2;pass++) {
        for(size_t i=0;i<na;i++)a[i]=(float)((int)((i+pass*3)%11)-5)*0.25f;
        for(size_t i=0;i<nb;i++)b[i]=(float)((int)((i*3+pass)%13)-6)*0.125f;
        for(size_t i=0;i<cap;i++)c[i]=d[i]=-1234.0f;
        for(uint32_t row=0;row<m;row++)for(uint32_t col=0;col<n;col++) {
            float sum=0;for(uint32_t j=0;j<k;j++)sum+=a[(size_t)row*k+j]*b[(size_t)j*n+col];
            ref[(size_t)row*n+col]=sum;
        }
        OK(kuMemcpyHtoD(da,a,na*4));OK(kuMemcpyHtoD(db,b,nb*4));OK(kuMemcpyHtoD(dc,c,cap*4));OK(kuMemcpyHtoD(dd,d,cap*4));
        OK(kuLaunchKernel(gemm,grid,1,1,64,1,1,0,NULL,gargs,NULL));
        /* No host readback or CPU computation between the two GPU kernels. */
        OK(kuLaunchKernel(relu,grid,1,1,64,1,1,0,NULL,rargs,NULL));
        OK(kuCtxSynchronize());OK(kuMemcpyDtoH(c,dc,cap*4));OK(kuMemcpyDtoH(d,dd,cap*4));
        for(size_t i=0;i<cap;i++) {
            float want=i<nc?ref[i]:-1234.0f;
            float rel=i<nc?(want>0?want:0):want;
            if(i<nc){negative+=want<0;positive+=want>0;}
            if(c[i]!=want||d[i]!=rel){fprintf(stderr,"FAIL m=%u n=%u k=%u pass=%u i=%zu GEMM=%g expected=%g ReLU=%g expected=%g\n",m,n,k,pass,i,c[i],want,d[i],rel);exit(1);}
        }
    }
    OK(kuMemFree(da));OK(kuMemFree(db));OK(kuMemFree(dc));OK(kuMemFree(dd));
    free(a);free(b);free(c);free(d);free(ref);
    printf("[PASS] GEMM(%u,%u,%u) -> ReLU: 4 dispatches, %zu values, 64 guards; negative=%u positive=%u\n",m,n,k,4*nc,negative,positive);
    if(nc>1) NEED(negative&&positive);
}
int main(int argc,char **argv) {
    NEED(argc==2);CUdevice dev;CUcontext ctx;CUmodule gm,rm,bad;CUfunction g,r;char name[256];
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));
    NEED(!strncmp(name,"KUDA Vulkan: ",13)&&strstr(name,argv[1]));printf("KUDA device: %s\n",name);
    OK(kuCtxCreate(&ctx,0,dev));
    FILE *fp=fopen("invalid.spv","wb");NEED(fp);NEED(fwrite("BAD!",1,4,fp)==4);NEED(fclose(fp)==0);
    EXPECT(kuModuleLoad(&bad,"invalid.spv"),KUDA_ERROR_INVALID_IMAGE);
    OK(kuModuleLoad(&gm,"gemm.spv"));OK(kuModuleLoad(&rm,"relu.spv"));
    EXPECT(kuModuleGetFunction(&g,gm,"relu"),KUDA_ERROR_NOT_FOUND);
    OK(kuModuleGetFunction(&g,gm,"gemm"));OK(kuModuleGetFunction(&r,rm,"relu"));
    run(g,r,1,1,1);run(g,r,7,11,13);run(g,r,33,65,17);
    OK(kuModuleUnload(rm));OK(kuModuleUnload(gm));OK(kuCtxDestroy(ctx));
    puts("[PASS] Multi-module GEMM/ReLU chain");return 0;
}
C
cat > test_transformer.c <<'C'
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#define EXPECT(call,want) do{CUresult r=(call);if(r!=(want)){fprintf(stderr,"FAIL line %d: %s got=%d expected=%d\n",__LINE__,#call,r,(want));exit(1);}}while(0)
#define OK(call) EXPECT(call,KUDA_SUCCESS)
#define NEED(cond) do{if(!(cond)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#cond);exit(1);}}while(0)
static unsigned grid(uint32_t n){return (n+63)/64;}
static void dispatch(CUfunction f,uint32_t n,void **a){OK(kuLaunchKernel(f,grid(n),1,1,64,1,1,0,NULL,a,NULL));}
static double maxerr[4];
static void check(CUdeviceptr ptr,float *out,const double *ref,size_t n,size_t cap,unsigned op){
    OK(kuMemcpyDtoH(out,ptr,cap*4));
    for(size_t i=0;i<n;i++){
        double err=fabs((double)out[i]-ref[i]);
        if(!isfinite(out[i])||err>3e-6+3e-5*fabs(ref[i])){fprintf(stderr,"FAIL op=%u i=%zu got=%.9g expected=%.12g abs_err=%g\n",op,i,out[i],ref[i],err);exit(1);}
        if(err>maxerr[op])maxerr[op]=err;
    }
    for(size_t i=n;i<cap;i++)NEED(out[i]==-1234.0f);
}
static void run(CUfunction rms,CUfunction rope,CUfunction silu,CUfunction soft,uint32_t rows,uint32_t cols){
    uint32_t n=rows*cols;size_t cap=(size_t)n+16;
    float *a=malloc(n*4),*w=malloc(cols*4),*t=malloc(n*4),*out=malloc(cap*4),*guard=malloc(cap*4);
    double *r[4];for(unsigned i=0;i<4;i++){r[i]=malloc(n*sizeof(double));NEED(r[i]);}
    NEED(a&&w&&t&&out&&guard);
    CUdeviceptr da,dw,dt,d[4];OK(kuMemAlloc(&da,n*4));OK(kuMemAlloc(&dw,cols*4));OK(kuMemAlloc(&dt,n*4));
    for(unsigned i=0;i<4;i++)OK(kuMemAlloc(&d[i],cap*4));
    for(size_t i=0;i<cap;i++)guard[i]=-1234.0f;
    float eps=1e-5f;
    void *ra[]={&da,&dw,&d[0],&rows,&cols,&eps};
    void *ro[]={&d[0],&dt,&d[1],&rows,&cols};
    void *si[]={&d[1],&d[2],&n};
    void *so[]={&d[2],&d[3],&rows,&cols};
    uint32_t zero=0,odd=cols-1;float bad_eps=0;
    void *bad_r[]={&da,&dw,&d[0],&rows,&cols,&bad_eps};
    void *bad_ro[]={&d[0],&dt,&d[1],&rows,&odd};
    void *bad_so[]={&d[2],&d[3],&rows,&zero};
    EXPECT(kuLaunchKernel(rms,grid(rows),1,1,64,1,1,0,NULL,bad_r,NULL),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(rope,grid(n/2),1,1,64,1,1,0,NULL,bad_ro,NULL),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(soft,grid(rows),1,1,64,1,1,0,NULL,bad_so,NULL),KUDA_ERROR_INVALID_VALUE);
    for(unsigned pass=0;pass<2;pass++){
        for(uint32_t j=0;j<cols;j++)w[j]=0.5f+(float)((j*3+pass)%9)*0.125f;
        for(uint32_t i=0;i<n;i++)a[i]=(float)((int)((i*7+pass*11)%31)-15)*0.25f;
        if(pass==1)for(uint32_t j=0;j<cols;j++)a[j]=0.0f;
        for(uint32_t i=0;i<n;i+=2){double angle=(double)(i/cols+1)*pow(10000.0,-(double)(i%cols)/cols);t[i]=(float)cos(angle);t[i+1]=(float)sin(angle);}
        for(uint32_t row=0;row<rows;row++){
            uint32_t base=row*cols;double sum=0;for(uint32_t j=0;j<cols;j++)sum+=(double)a[base+j]*a[base+j];
            double scale=1/sqrt(sum/cols+eps);
            for(uint32_t j=0;j<cols;j++)r[0][base+j]=a[base+j]*scale*w[j];
            for(uint32_t j=0;j<cols;j+=2){uint32_t i=base+j;double u=r[0][i],v=r[0][i+1];r[1][i]=u*t[i]-v*t[i+1];r[1][i+1]=u*t[i+1]+v*t[i];}
            double mx=-INFINITY;for(uint32_t j=0;j<cols;j++){uint32_t i=base+j;double x=r[1][i];r[2][i]=x/(1+exp(-x));if(r[2][i]>mx)mx=r[2][i];}
            sum=0;for(uint32_t j=0;j<cols;j++)sum+=exp(r[2][base+j]-mx);
            for(uint32_t j=0;j<cols;j++)r[3][base+j]=exp(r[2][base+j]-mx)/sum;
        }
        OK(kuMemcpyHtoD(da,a,n*4));OK(kuMemcpyHtoD(dw,w,cols*4));OK(kuMemcpyHtoD(dt,t,n*4));
        for(unsigned i=0;i<4;i++)OK(kuMemcpyHtoD(d[i],guard,cap*4));
        dispatch(rms,rows,ra);dispatch(rope,n/2,ro);dispatch(silu,n,si);dispatch(soft,rows,so);
        OK(kuCtxSynchronize());
        for(unsigned i=0;i<4;i++)check(d[i],out,r[i],n,cap,i);
        for(uint32_t row=0;row<rows;row++){double sum=0;for(uint32_t j=0;j<cols;j++){NEED(out[row*cols+j]>=0);sum+=out[row*cols+j];}NEED(fabs(sum-1.0)<2e-5);}
    }
    /* Stable softmax standalone: unshifted exp(1000) would overflow. */
    for(uint32_t row=0;row<rows;row++){
        double sum=0;for(uint32_t j=0;j<cols;j++){a[row*cols+j]=(float)(1000+(int)(j%11)-10);sum+=exp((double)a[row*cols+j]-1000);}
        for(uint32_t j=0;j<cols;j++)r[3][row*cols+j]=exp((double)a[row*cols+j]-1000)/sum;
    }
    OK(kuMemcpyHtoD(d[2],a,n*4));OK(kuMemcpyHtoD(d[3],guard,cap*4));dispatch(soft,rows,so);check(d[3],out,r[3],n,cap,3);
    for(unsigned i=0;i<4;i++){OK(kuMemFree(d[i]));free(r[i]);}OK(kuMemFree(da));OK(kuMemFree(dw));OK(kuMemFree(dt));free(a);free(w);free(t);free(out);free(guard);
    printf("[PASS] Transformer rows=%u cols=%u: 9 dispatches, %u values, 144 guards\n",rows,cols,9*n);
}
int main(int argc,char **argv){
    NEED(argc==2);CUdevice dev;CUcontext ctx;char name[256];CUmodule mods[4];CUfunction f[4];
    const char *files[]={"rmsnorm.spv","rope.spv","silu.spv","softmax.spv"};const char *names[]={"rmsnorm","rope","silu","softmax"};
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));NEED(!strncmp(name,"KUDA Vulkan: ",13)&&strstr(name,argv[1]));printf("KUDA device: %s\n",name);
    OK(kuCtxCreate(&ctx,0,dev));for(unsigned i=0;i<4;i++){OK(kuModuleLoad(&mods[i],files[i]));OK(kuModuleGetFunction(&f[i],mods[i],names[i]));}
    run(f[0],f[1],f[2],f[3],1,2);run(f[0],f[1],f[2],f[3],7,66);run(f[0],f[1],f[2],f[3],65,130);
    for(unsigned i=0;i<4;i++){printf("[PASS] %s max_abs_error=%.9g\n",names[i],maxerr[i]);OK(kuModuleUnload(mods[i]));}
    OK(kuCtxDestroy(ctx));puts("[PASS] Transformer operator chain and stable softmax");return 0;
}
C
echo '========== BUILD CORE AND EXPERIMENTAL BSP =========='
for name in api backend_sim bsp_default cubin fatbin launch mem module occupancy qmd stream; do
    gcc -std=gnu11 -O2 -g -Wall -Wextra -I"$SRC/include" -I"$SRC/src" -c "$SRC/src/$name.c" -o "$name.o"
done
ar rcs libkuda.a api.o backend_sim.o bsp_default.o cubin.o fatbin.o launch.o mem.o module.o occupancy.o qmd.o stream.o
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" -c backend_vulkan.c -o backend_vulkan.o
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" test_vulkan.c backend_vulkan.o libkuda.a -lvulkan -lm -o test_vulkan
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" test_chain.c backend_vulkan.o libkuda.a -lvulkan -lm -o test_chain
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" test_transformer.c backend_vulkan.o libkuda.a -lvulkan -lm -o test_transformer
# Explicit BSP object precedes core archive so strong symbol wins.
nm test_vulkan | grep ' T kuda_backend_bsp$'
echo '========== CPU FALLBACK REGRESSION =========='
gcc -std=gnu11 -O2 -g -Wall -Wextra -I"$SRC/include" -I"$SRC/src" "$LAB/host-port/tests/smoke.c" backend_vulkan.o libkuda.a -lvulkan -lm -o smoke
env -u KUDA_BACKEND ./smoke
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" "$LAB/host-port/tests/api_regression.c" backend_vulkan.o libkuda.a -lvulkan -lm -o api_regression
env -u KUDA_BACKEND ./api_regression
status=0
for spec in 'NVIDIA NVIDIA nvidia_icd.json 0x10de' 'AMD AMD radeon_icd.x86_64.json 0x1002'; do
    read -r label needle manifest vendor <<< "$spec"
    echo "========== KUDA DISPATCH: $label =========="
    icd="/usr/share/vulkan/icd.d/$manifest"
    if [[ ! -r "$icd" ]]; then echo "Missing $icd";status=1;continue;fi
    if env -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE KUDA_BACKEND=vulkan VK_ICD_FILENAMES="$icd" timeout 60s ./test_vulkan "$needle" vecadd.spv 2>&1 | tee "$label.log" && grep -F "vendor=$vendor" "$label.log" &&
       env -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE KUDA_BACKEND=vulkan VK_ICD_FILENAMES="$icd" timeout 60s ./test_chain "$needle" 2>&1 | tee "$label-chain.log" && grep -F "vendor=$vendor" "$label-chain.log" &&
       env -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE KUDA_BACKEND=vulkan VK_ICD_FILENAMES="$icd" timeout 60s ./test_transformer "$needle" 2>&1 | tee "$label-transformer.log" && grep -F "vendor=$vendor" "$label-transformer.log"; then
        echo "[PASS] $label through KUDA API"
    else echo "[FAIL] $label";status=1;fi
done
echo '========== UPSTREAM INTEGRITY =========='
git -C "$REPO" status --short
printf 'RUN_DIR=%s\n' "$OUT"
((status==0)) || exit 1
echo '========== PHASE P5-04 COMPLETE =========='