#!/usr/bin/env bash
# P5-09 reviewed: generated C preflight and normalized memory handlers.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
SRC="$REPO/kuda/libs/kuda"
PREV="$LAB/build/p5-08.5IJ2R5"
EXPECTED=10ad462790b4ad101bee3f07a3b177040aaf855a
[[ $(git -C "$REPO" rev-parse HEAD) == "$EXPECTED" && -z $(git -C "$REPO" status --porcelain) ]] || { echo '[STOP] Upstream revision or tree differs';exit 1; }
for f in backend_policy.c shader_images.h test_vulkan.c test_chain.c test_transformer.c test_isolation.c test_reuse_lifecycle.c test_policy.c; do
    [[ -f "$PREV/$f" ]] || { echo "[STOP] Missing $PREV/$f";exit 1; }
done
AUDIT="$LAB/build/p5-05.nGiYgU"
[[ -f "$AUDIT/release/libkuda.a" ]] || { echo '[STOP] KUDA library missing';exit 1; }
mkdir -p "$LAB/build"
OUT=$(mktemp -d "$LAB/build/p5-09.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\nSOURCE=%s\n' "$OUT" "$PREV"
cd "$OUT"
cp "$PREV"/{backend_policy.c,shader_images.h,test_vulkan.c,test_chain.c,test_transformer.c,test_isolation.c,test_reuse_lifecycle.c,test_policy.c} .
cp "$PREV"/{vecadd,gemm,relu,rmsnorm,softmax,silu,rope}.spv .

printf '========== GENERATE EXPLICIT GROUPED SUBMISSION CANDIDATE ==========\n'
cat > batch_api.h <<'C'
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
C
python3 - <<'PY'
from pathlib import Path
s=Path('backend_policy.c').read_text()
def once(old,new):
    global s
    count=s.count(old)
    if count!=1: raise SystemExit(f'[STOP] Expected one source anchor; observed {count}: {old[:115]!r}')
    s=s.replace(old,new,1)

once('    VkFence cached_launch_fence;', '''    VkFence cached_launch_fence;
    VkDescriptorPool batch_descriptors;
    uint32_t batch_count;
    int batch_open;''')
# Forward declaration: context synchronization and memory operations may finish the group.
anchor='static CUresult ctx_destroy(CUcontext ctx) {'
assert s.count(anchor)==1
s=s.replace(anchor,'static CUresult batch_finish(CUcontext ctx);\n'+anchor,1)

once('''    if(c->cached_launch_fence) vkDestroyFence(c->device,c->cached_launch_fence,NULL);''', '''    if(c->batch_descriptors) vkDestroyDescriptorPool(c->device,c->batch_descriptors,NULL);
    if(c->cached_launch_fence) vkDestroyFence(c->device,c->cached_launch_fence,NULL);''')
# ctx_destroy is invoked after module cleanup by upstream core.
old='''    struct context *c=ctx->be_priv; CUresult r=convert(vkDeviceWaitIdle(c->device));'''
new='''    struct context *c=ctx->be_priv;
    CUresult close_result=c->batch_open?batch_finish(ctx):KUDA_SUCCESS;
    CUresult r=convert(vkDeviceWaitIdle(c->device));
    if(close_result!=KUDA_SUCCESS) r=close_result;'''
once(old,new)
once('''static CUresult ctx_sync(CUcontext ctx) { struct context *c=ctx->be_priv;return convert(vkQueueWaitIdle(c->queue)); }''',
     '''static CUresult ctx_sync(CUcontext ctx) {
    struct context *c=ctx->be_priv;
    if(c->batch_open) return batch_finish(ctx);
    return convert(vkQueueWaitIdle(c->queue));
}''')
# All host-side data accesses must first complete any queued compute work.
# This preserves the existing synchronous KUDA memory API behavior.
for name in ('mem_free','h2d','d2h','d2d','set8','set32'):
    import re
    pattern=re.compile(r'(static CUresult '+name+r'\([^\n]*?\)\{)')
    matches=list(pattern.finditer(s))
    if len(matches)!=1:raise SystemExit(f'[STOP] Expected one {name} definition, observed {len(matches)}')
    pos=matches[0].end()
    s=s[:pos]+'''struct context *batch_ctx=(struct context *)ctx->be_priv;
    if(batch_ctx->batch_open){CUresult br=batch_finish(ctx);if(br)return br;}
    '''+s[pos:]
# Unloading a module must not release a pipeline or descriptor layout still
# referenced by a recorded dispatch.
once('''static CUresult module_unload(CUmodule mod){release_module(mod->ctx->be_priv,mod->be_priv);return KUDA_SUCCESS;}''',
     '''static CUresult module_unload(CUmodule mod) {
    struct context *c=mod->ctx->be_priv;
    if(c->batch_open) {
        CUresult result=batch_finish(mod->ctx);
        if(result!=KUDA_SUCCESS) return result;
    }
    release_module(c,mod->be_priv);
    return KUDA_SUCCESS;
}''')

# Inject helper ahead of the ordinary (unchanged) synchronous launch.
marker='static CUresult launch(CUcontext ctx,CUfunction f,const struct kuda_launch_cfg *cfg) {'
assert s.count(marker)==1
batch_enqueue=r'''#define KUDA_BATCH_MAX 256u
static CUresult batch_record(struct context *c,struct module *m,
    const struct shader_abi *abi,const VkDescriptorBufferInfo *infos,
    const uint32_t *scalar,uint32_t grid_x) {
    if(c->batch_count>=KUDA_BATCH_MAX) return KUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    VkDescriptorSet set=VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool=c->batch_descriptors,.descriptorSetCount=1,.pSetLayouts=&m->set};
    CUresult r=convert(vkAllocateDescriptorSets(c->device,&ai,&set));
    if(r) return r;
    VkWriteDescriptorSet writes[3]={0};
    for(uint32_t i=0;i<abi->buffers;i++) writes[i]=(VkWriteDescriptorSet){
        .sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=i,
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
'''
s=s.replace(marker,batch_enqueue+'\n'+marker,1)
# In launch, after the descriptor input / alias checks, branch to the grouped path.
start=s.index(marker)
end=s.index('static CUresult stream_unsupported(',start)
fn=s[start:end]
needle='''    CUresult r=KUDA_SUCCESS;
    VkDescriptorPool temporary_pool=VK_NULL_HANDLE;'''
if fn.count(needle)!=1:raise SystemExit('[STOP] Cannot locate launch resource prologue')
fn=fn.replace(needle,'''    if(c->batch_open) return batch_record(c,m,abi,infos,scalar,cfg->grid[0]);
    CUresult r=KUDA_SUCCESS;
    VkDescriptorPool temporary_pool=VK_NULL_HANDLE;''',1)
s=s[:start]+fn+s[end:]

# End implementation is below the launch function. All normal KUDA functions
# continue to work unmodified when the explicit batch API is not used.
marker='static CUresult stream_unsupported(CUstream s)'
assert s.count(marker)==1
finish=r'''static CUresult batch_finish(CUcontext ctx) {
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
            .descriptorCount=3u*KUDA_BATCH_MAX};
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
'''
s=s.replace(marker,finish+'\n'+marker,1)
# The module and buffer lifetimes must outlast commands recorded in a group.
assert 'static CUresult batch_finish(CUcontext ctx);' in s
assert 'if(c->batch_open) return batch_record' in s
assert 'vkResetDescriptorPool' in s
assert 'vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT' in s
# Normalize the affected compact functions before compiling generated C.
# Preambles inserted in a one-line function can change GCC layout diagnostics.
P = """    struct context *batch_ctx = ctx->be_priv;
    if (batch_ctx->batch_open) {
        CUresult br = batch_finish(ctx);
        if (br != KUDA_SUCCESS) return br;
    }
"""
functions = [
    ('mem_free', 'static CUresult mem_info(', '''static CUresult mem_free(CUcontext ctx, CUdeviceptr p) {
'''+P+'''    struct context *c = ctx->be_priv;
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
'''),
    ('h2d', 'static CUresult d2h(', '''static CUresult h2d(CUcontext ctx, CUdeviceptr p, const void *s, size_t n) {
'''+P+'''    void *d = mapped_range(ctx, p, n);
    if (!d) return KUDA_ERROR_INVALID_VALUE;
    memcpy(d, s, n);
    return KUDA_SUCCESS;
}
'''),
    ('d2h', 'static CUresult d2d(', '''static CUresult d2h(CUcontext ctx, void *d, CUdeviceptr p, size_t n) {
'''+P+'''    const void *s = mapped_range(ctx, p, n);
    if (!s) return KUDA_ERROR_INVALID_VALUE;
    memcpy(d, s, n);
    return KUDA_SUCCESS;
}
'''),
    ('d2d', 'static CUresult set8(', '''static CUresult d2d(CUcontext ctx, CUdeviceptr d, CUdeviceptr s, size_t n) {
'''+P+'''    void *dp = mapped_range(ctx, d, n);
    const void *sp = mapped_range(ctx, s, n);
    if (!dp || !sp) return KUDA_ERROR_INVALID_VALUE;
    memmove(dp, sp, n);
    return KUDA_SUCCESS;
}
'''),
    ('set8', 'static CUresult set32(', '''static CUresult set8(CUcontext ctx, CUdeviceptr p, unsigned char v, size_t n) {
'''+P+'''    void *d = mapped_range(ctx, p, n);
    if (!d) return KUDA_ERROR_INVALID_VALUE;
    memset(d, v, n);
    return KUDA_SUCCESS;
}
'''),
    ('set32', 'static void release_module(', '''static CUresult set32(CUcontext ctx, CUdeviceptr p, unsigned int v, size_t n) {
'''+P+'''    if (n > SIZE_MAX / 4 || p % 4) return KUDA_ERROR_INVALID_VALUE;
    unsigned char *d = mapped_range(ctx, p, n * 4);
    if (!d) return KUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < n; i++) {
        memcpy(d + i * 4, &v, 4);
    }
    return KUDA_SUCCESS;
}
'''),
]
for name, following, body in functions:
    signature = 'static CUresult ' + name + '('
    assert s.count(signature) == 1, name
    begin=s.index(signature)
    assert s.count(following) == 1, following
    end=s.index(following,begin)
    original=s[begin:end]
    assert original.count('batch_finish(ctx)') == 1, name
    assert 'batch_ctx' in original and '}' in original, name
    operations = {
        'mem_free':'release_alloc(c,a);',
        'h2d':'memcpy(d,s,n);',
        'd2h':'memcpy(d,s,n);',
        'd2d':'memmove(dp,sp,n);',
        'set8':'memset(d,v,n);',
        'set32':'memcpy(d+i*4,&v,4);',
    }
    if operations[name] not in original:
        raise SystemExit(f'[STOP] Unexpected original operation in {name}; refused to rewrite')
    s=s[:begin]+body+s[end:]
for name, following, _ in functions:
    chunk=s[s.index('static CUresult '+name+'('):s.index(following)]
    assert chunk.count('batch_finish(ctx)') == 1, name
    assert chunk.count('return KUDA_SUCCESS;') == 1, name
print('[PASS] Six memory access functions normalized for -Werror')

Path('backend_batch.c').write_text(s)
print('[PASS] Grouped command recording added, max 256 dispatches per group')
PY

diff -u --label a/backend_vulkan.c --label b/backend_vulkan.c backend_policy.c backend_batch.c > grouped-submission-candidate.patch || [[ $? -eq 1 ]]
wc -l grouped-submission-candidate.patch
cat > GROUPED_SUBMISSION.md <<'DOC'
# Experimental grouped Vulkan compute submission

`kuda_vk_batch_begin(ctx)` starts recording a group on the current Vulkan
KUDA context. Up to 256 `kuLaunchKernel` calls are recorded into one Vulkan
command buffer. `kuda_vk_batch_end(ctx)` submits that buffer and waits for the
result. The extension is experimental and is not part of CUDA Driver API.

Each recorded dispatch receives a distinct descriptor set, including repeated
calls of the same module with different bindings. Compute-to-compute memory
barriers are inserted between dispatches; a final barrier makes results
available for host reads after completion.

Ordinary `kuLaunchKernel` calls outside a group retain their existing
synchronous behavior. Synchronous KUDA memory operations, module unloading,
`kuCtxSynchronize`, and context destruction finish an active group before
accessing or releasing dependent resources. A nested begin, end without begin,
and group overflow are explicitly rejected. The current prototype is
single-threaded, fixed to trusted SPIR-V modules, and does not provide
asynchronous stream semantics or unrestricted CUDA binary compatibility.

Benchmarks time a *complete sequence* of 256 dispatches. For grouped mode the
measurement includes begin, command recording, one queue submission and the
final wait. For single mode it includes 256 individual synchronous launches.
Time divided by 256 is amortized sequence latency, not standalone per-kernel
latency or a GPU hardware-timestamp measurement.

Run under Vulkan Validation first, compare both modes using the same backend
binary, then review the generated patch and benchmark CSV. Upstream remains
unchanged.
DOC

cat > test_batch.c <<'C'
#include <kuda.h>
#include "batch_api.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define OK(call) do{CUresult r=(call);if(r){fprintf(stderr,"FAIL line=%d call=%s result=%d\n",__LINE__,#call,r);exit(1);}}while(0)
#define EXPECT(call,want) do{CUresult r=(call);if(r!=(want)){fprintf(stderr,"FAIL line=%d call=%s got=%d expected=%d\n",__LINE__,#call,r,(want));exit(1);}}while(0)
#define NEED(x) do{if(!(x)){fprintf(stderr,"FAIL line=%d: %s\n",__LINE__,#x);exit(1);}}while(0)
int main(int argc,char **argv){
    NEED(argc==2);
    CUdevice dev;CUcontext ctx;CUmodule am,rm;CUfunction add,relu;char name[256];
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));
    NEED(strstr(name,argv[1]));OK(kuCtxCreate(&ctx,0,dev));
    OK(kuModuleLoad(&am,"vecadd.spv"));OK(kuModuleLoad(&rm,"relu.spv"));
    OK(kuModuleGetFunction(&add,am,"vec_add"));OK(kuModuleGetFunction(&relu,rm,"relu"));
    enum{N=257,G=16};float a[N+G],b[N+G],c[N+G],d[N+G];
    for(int i=0;i<N+G;i++){a[i]=(float)(i%31-15)*.25f;b[i]=(float)(i%19-9)*.125f;c[i]=d[i]=-1001.0f;}
    CUdeviceptr da,db,dc,dd;size_t bytes=sizeof(a);
    OK(kuMemAlloc(&da,bytes));OK(kuMemAlloc(&db,bytes));OK(kuMemAlloc(&dc,bytes));OK(kuMemAlloc(&dd,bytes));
    OK(kuMemcpyHtoD(da,a,bytes));OK(kuMemcpyHtoD(db,b,bytes));
    uint32_t n=N;void *addargs[]={&da,&db,&dc,&n};void *reluargs[]={&dc,&dd,&n};
    for(int cycle=0;cycle<5;cycle++){
        OK(kuMemcpyHtoD(dc,c,bytes));OK(kuMemcpyHtoD(dd,d,bytes));
        OK(kuda_vk_batch_begin(ctx));
        EXPECT(kuda_vk_batch_begin(ctx),KUDA_ERROR_INVALID_VALUE);
        for(int i=0;i<128;i++){
            OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL));
            OK(kuLaunchKernel(relu,5,1,1,64,1,1,0,NULL,reluargs,NULL));
        }
        EXPECT(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL),KUDA_ERROR_LAUNCH_OUT_OF_RESOURCES);
        OK(kuda_vk_batch_end(ctx));
        EXPECT(kuda_vk_batch_end(ctx),KUDA_ERROR_INVALID_VALUE);
        float co[N+G],do_[N+G];OK(kuMemcpyDtoH(co,dc,bytes));OK(kuMemcpyDtoH(do_,dd,bytes));
        for(int i=0;i<N+G;i++){
            float v=i<N?a[i]+b[i]:-1001.0f;
            float w=i<N?(v>0?v:0):-1001.0f;
            NEED(co[i]==v);NEED(do_[i]==w);
        }
        printf("[PASS] grouped cycle=%d: 256 dispatches, %d checked outputs\n",cycle,2*(N+G));
    }
    // Verify the current context API completes and closes a queued group.
    OK(kuda_vk_batch_begin(ctx));
    OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL));
    OK(kuCtxSynchronize());
    EXPECT(kuda_vk_batch_end(ctx),KUDA_ERROR_INVALID_VALUE);
    // Ordinary synchronous launch continues to work after grouped mode.
    OK(kuLaunchKernel(relu,5,1,1,64,1,1,0,NULL,reluargs,NULL));
    // Host copy likewise completes an active group before mapping data.
    OK(kuda_vk_batch_begin(ctx));
    OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL));
    float co[N+G];OK(kuMemcpyDtoH(co,dc,bytes));
    EXPECT(kuda_vk_batch_end(ctx),KUDA_ERROR_INVALID_VALUE);
    for(int i=0;i<N;i++)NEED(co[i]==a[i]+b[i]);
    // Two dispatches of the SAME module with different output bindings.
    // Each dispatch needs an independent descriptor set in the recorded group.
    OK(kuMemcpyHtoD(dc,c,bytes));OK(kuMemcpyHtoD(dd,d,bytes));
    void *alternate[]={&da,&db,&dd,&n};
    OK(kuda_vk_batch_begin(ctx));
    OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,addargs,NULL));
    OK(kuLaunchKernel(add,5,1,1,64,1,1,0,NULL,alternate,NULL));
    OK(kuda_vk_batch_end(ctx));
    float other[N+G];OK(kuMemcpyDtoH(co,dc,bytes));OK(kuMemcpyDtoH(other,dd,bytes));
    for(int i=0;i<N+G;i++){
        float expected=i<N?a[i]+b[i]:-1001.0f;
        NEED(co[i]==expected && other[i]==expected);
    }
    OK(kuMemFree(da));OK(kuMemFree(db));OK(kuMemFree(dc));OK(kuMemFree(dd));
    OK(kuModuleUnload(rm));OK(kuModuleUnload(am));OK(kuCtxDestroy(ctx));
    puts("[PASS] 1280 grouped + 5 additional launches, descriptor rebinding, sync transitions");
    return 0;
}
C
cat > bench_group.c <<'C'
#include <kuda.h>
#include "batch_api.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define OK(call) do{CUresult r=(call);if(r){fprintf(stderr,"FAIL %s line %d rc=%d\n",#call,__LINE__,r);exit(1);}}while(0)
static double stamp(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))exit(1);return 1e6*t.tv_sec+t.tv_nsec/1e3;}
static int compare(const void *a,const void *b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
int main(int argc,char **argv){
    if(argc!=3)return 1;
    int grouped=!strcmp(argv[2],"grouped");if(!grouped&&strcmp(argv[2],"single"))return 2;
    CUdevice dev;CUcontext ctx;CUmodule am,rm;CUfunction add,relu;char name[256];
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));
    if(!strstr(name,argv[1]))return 3;
    OK(kuCtxCreate(&ctx,0,dev));OK(kuModuleLoad(&am,"vecadd.spv"));OK(kuModuleLoad(&rm,"relu.spv"));
    OK(kuModuleGetFunction(&add,am,"vec_add"));OK(kuModuleGetFunction(&relu,rm,"relu"));
    unsigned shapes[]={1,4099,262144};
    for(unsigned j=0;j<3;j++){
        uint32_t n=shapes[j];size_t bytes=(size_t)n*4;
        CUdeviceptr da,db,dc,dd;OK(kuMemAlloc(&da,bytes));OK(kuMemAlloc(&db,bytes));
        OK(kuMemAlloc(&dc,bytes));OK(kuMemAlloc(&dd,bytes));
        OK(kuMemsetD8(da,0,bytes));OK(kuMemsetD8(db,0,bytes));
        uint32_t grid=(n+63)/64;void *aa[]={&da,&db,&dc,&n};void *ra[]={&dc,&dd,&n};
        double us[50];
        for(int sample=0;sample<55;sample++){
            double t0=stamp();
            if(grouped)OK(kuda_vk_batch_begin(ctx));
            for(int i=0;i<128;i++){
                OK(kuLaunchKernel(add,grid,1,1,64,1,1,0,NULL,aa,NULL));
                OK(kuLaunchKernel(relu,grid,1,1,64,1,1,0,NULL,ra,NULL));
            }
            if(grouped)OK(kuda_vk_batch_end(ctx));
            double dt=stamp()-t0;
            if(sample>=5)us[sample-5]=dt;
        }
        qsort(us,50,sizeof(*us),compare);
        float out=-1;OK(kuMemcpyDtoH(&out,dd+bytes-4,4));if(out!=0){fprintf(stderr,"FAIL result n=%u out=%g\n",n,out);return 4;}
        printf("GROUP_BENCH n=%u mode=%s samples=50 dispatches_per_sample=256 median_total_us=%.3f p95_total_us=%.3f median_per_dispatch_us=%.3f\n",
            n,grouped?"grouped":"single",(us[24]+us[25])/2,us[47],(us[24]+us[25])/512.0);
        OK(kuMemFree(da));OK(kuMemFree(db));OK(kuMemFree(dc));OK(kuMemFree(dd));
    }
    OK(kuModuleUnload(rm));OK(kuModuleUnload(am));OK(kuCtxDestroy(ctx));return 0;
}
C

printf '========== BUILD SINGLE BACKEND, GROUPED AND SYNCHRONOUS MODES ==========\n'
mkdir grouped
CFLAGS=(-std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" -I"$OUT")
# The same strict warnings apply to syntax preflight and object compilation.
gcc "${CFLAGS[@]}" -fsyntax-only backend_batch.c
echo '[PASS] Generated backend passed GCC syntax and warning checks'
gcc "${CFLAGS[@]}" -c backend_batch.c -o grouped/backend.o
for t in test_vulkan test_chain test_transformer test_isolation test_reuse_lifecycle test_policy;do
    gcc "${CFLAGS[@]}" "$t.c" grouped/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o "grouped/$t"
done
gcc "${CFLAGS[@]}" test_batch.c grouped/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o grouped/test_batch
# Baseline and candidate use the same code for individual launches.
# The grouped backend is benchmarked in both modes to isolate submission policy.
gcc "${CFLAGS[@]}" bench_group.c grouped/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o grouped/bench_group
for t in smoke api_regression;do
    gcc "${CFLAGS[@]}" "$LAB/host-port/tests/$t.c" grouped/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o "grouped/$t"
    env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u KUDA_DESCRIPTOR_MODE "./grouped/$t"
done
clean=(env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u KUDA_DESCRIPTOR_MODE \
    -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT \
    -u VK_LOADER_DRIVERS_DISABLE -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u LD_LIBRARY_PATH)

printf '========== GROUPED COMPUTE VALIDATION ==========\n'
for spec in 'NVIDIA 0x10de nvidia_icd.json' 'AMD 0x1002 radeon_icd.x86_64.json';do
    read -r label vendor manifest <<< "$spec";icd="/usr/share/vulkan/icd.d/$manifest"
    [[ -r $icd ]] || { echo "[STOP] Missing $icd";exit 1; }
    for t in test_vulkan test_chain test_transformer test_isolation test_reuse_lifecycle test_policy test_batch;do
        args=("$label");[[ $t != test_vulkan ]] || args+=(vecadd.spv)
        log="$OUT/$label-$t-validation.log"
        "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan KUDA_AUDIT_VALIDATION=1 \
            KUDA_DESCRIPTOR_MODE=auto timeout 120s "./grouped/$t" "${args[@]}" > "$log" 2>&1 || { cat "$log";echo "[FAIL] $label $t";exit 1;}
        grep -Fq "vendor=$vendor" "$log" || { cat "$log";echo '[STOP] Device mismatch';exit 1;}
        grep -Fq 'validation layer and synchronization validation requested successfully' "$log" || { cat "$log";exit 1;}
        if grep -Eq '\[VVL (ERROR|WARN)\]|Validation Error:|SYNC-HAZARD' "$log";then cat "$log";exit 1;fi
        echo "[PASS] $label $t"
    done
done

printf '========== REPEATED A/B/A GROUPING BENCHMARK ==========\n'
for spec in 'NVIDIA nvidia_icd.json' 'AMD radeon_icd.x86_64.json';do
    read -r label manifest <<< "$spec";icd="/usr/share/vulkan/icd.d/$manifest"
    for round in 1 2 3;do
        for tag in single1 grouped single2;do
            mode=single
            [[ $tag != grouped ]] || mode=grouped
            log="$OUT/$label-round$round-$tag.log"
            "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan KUDA_DESCRIPTOR_MODE=auto \
                timeout 180s "./grouped/bench_group" "$label" "$mode" > "$log" 2>&1 || { cat "$log";exit 1;}
            grep -c '^GROUP_BENCH ' "$log" | grep -qx 3 || { cat "$log";exit 1;}
            echo "[BENCH] $label round=$round mode=$mode pass=$tag"
        done
    done
done
python3 - <<'PY'
from pathlib import Path
from statistics import median
import re,csv
pat=re.compile(r'GROUP_BENCH n=(\d+) mode=(\w+) samples=50 dispatches_per_sample=256 median_total_us=([\d.]+) p95_total_us=([\d.]+) median_per_dispatch_us=([\d.]+)')
rows=[]
for label in ('NVIDIA','AMD'):
    for n in (1,4099,262144):
        a,b=[],[]
        for rnd in (1,2,3):
            for passname in ('single1','grouped','single2'):
                matches=[x for x in pat.findall(Path(f'{label}-round{rnd}-{passname}.log').read_text()) if int(x[0])==n]
                if len(matches)!=1:raise SystemExit(f'[FAIL] Missing benchmark for {label} {rnd} {n}')
                x=matches[0];v=float(x[2])/256.0
                (b if passname=='grouped' else a).append(v)
        aa,bb=median(a),median(b)
        rows.append(dict(device=label,elements=n,single_per_dispatch_p50_us=f'{aa:.3f}',grouped_per_dispatch_p50_us=f'{bb:.3f}',speedup_x=f'{aa/bb:.3f}',reduction_pct=f'{(aa-bb)/aa*100:+.2f}',single_spread_pct=f'{(max(a)-min(a))/aa*100:.1f}',grouped_spread_pct=f'{(max(b)-min(b))/bb*100:.1f}'))
with Path('grouped-benchmark-summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(','.join(rows[0]))
for x in rows:print(','.join(map(str,x.values())))
PY
printf '========== UPSTREAM INTEGRITY ==========\n'
git -C "$REPO" status --short
[[ -z $(git -C "$REPO" status --porcelain) ]] || { echo '[STOP] upstream modified';exit 1;}
printf 'RUN_DIR=%s\n' "$OUT"
echo '========== PHASE P5-09 COMPLETE =========='