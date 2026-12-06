#!/usr/bin/env bash
# KUDA Linux Vulkan M3-02b-r1: descriptor reuse atop P5-06 command resource reuse.
# All changes are in isolated build directories; system libraries and upstream remain unchanged.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
SRC="$REPO/kuda/libs/kuda"
PREV="$LAB/build/p5-06.vqD3cX"
AUDIT="$LAB/build/p5-05.nGiYgU"
EXPECTED=10ad462790b4ad101bee3f07a3b177040aaf855a
[[ "$(git -C "$REPO" rev-parse HEAD)" == "$EXPECTED" ]] || { echo '[STOP] Different upstream revision'; exit 1; }
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || { echo '[STOP] Upstream tree is not clean'; exit 1; }
for f in "$PREV/backend_cached.c" "$PREV/shader_images.h" "$AUDIT/release/libkuda.a" "$PREV/bench_dispatch.c" "$PREV/test_vulkan.c" "$PREV/test_chain.c" "$PREV/test_transformer.c" "$PREV/test_isolation.c"; do
    [[ -f "$f" ]] || { echo "[STOP] Missing file $f"; exit 1; }
done
mkdir -p "$LAB/build"
OUT=$(mktemp -d "$LAB/build/p5-07.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\nSOURCE=%s\n' "$OUT" "$PREV"
cd "$OUT"
cp "$PREV/backend_cached.c" backend_command.c
cp "$PREV/shader_images.h" .
cp "$PREV/"{test_vulkan,test_chain,test_transformer,test_isolation,bench_dispatch}.c .
cp "$PREV/"{vecadd,gemm,relu,rmsnorm,softmax,silu,rope}.spv .

printf '========== GENERATE DESCRIPTOR REUSE CANDIDATE ==========\n'
python3 - <<'PY'
from pathlib import Path
src=Path('backend_command.c').read_text()
def once(s,old,new):
    count=s.count(old)
    if count!=1:
        raise SystemExit(f'[STOP] Patch anchor expected once, got {count}: {old[:160]!r}')
    return s.replace(old,new,1)

src=once(src,
    'struct module { const struct shader_abi *abi; VkShaderModule shader; VkDescriptorSetLayout set; VkPipelineLayout layout; VkPipeline pipeline; };',
    '''struct module {
    const struct shader_abi *abi;
    VkShaderModule shader;
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    /* A module owns the descriptor objects for its own set layout. */
    VkDescriptorPool descriptor_pool;
    VkDescriptorSet descriptor_set;
};''')
src=once(src,
    'static void release_module(struct context *c,struct module *m){if(m->pipeline)vkDestroyPipeline(c->device,m->pipeline,NULL);if(m->layout)vkDestroyPipelineLayout(c->device,m->layout,NULL);if(m->set)vkDestroyDescriptorSetLayout(c->device,m->set,NULL);if(m->shader)vkDestroyShaderModule(c->device,m->shader,NULL);free(m);}',
    '''static void release_module(struct context *c,struct module *m) {
    if (!m) return;
    if (m->descriptor_pool) vkDestroyDescriptorPool(c->device, m->descriptor_pool, NULL);
    if (m->pipeline) vkDestroyPipeline(c->device, m->pipeline, NULL);
    if (m->layout) vkDestroyPipelineLayout(c->device, m->layout, NULL);
    if (m->set) vkDestroyDescriptorSetLayout(c->device, m->set, NULL);
    if (m->shader) vkDestroyShaderModule(c->device, m->shader, NULL);
    free(m);
}''')
# Rework only the launch body.
start=src.index('static CUresult launch(')
end=src.index('static CUresult stream_unsupported(',start)
launch=src[start:end]
launch=once(launch,
    'CUresult r=KUDA_SUCCESS;VkDescriptorPool pool=VK_NULL_HANDLE;',
    'CUresult r=KUDA_SUCCESS;')
old='''    VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=abi->buffers};VkDescriptorPoolCreateInfo dp={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};TRY(vkCreateDescriptorPool(c->device,&dp,NULL,&pool));
    VkDescriptorSetAllocateInfo sa={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=pool,.descriptorSetCount=1,.pSetLayouts=&m->set};VkDescriptorSet set;TRY(vkAllocateDescriptorSets(c->device,&sa,&set));'''
new='''    /* Earlier synchronous submission completed before this function returned.
     * Reset the recorded command first; updates must not affect an executable
     * command buffer referencing this descriptor set. */
    if(c->cached_command_pool)
        TRY(vkResetCommandPool(c->device,c->cached_command_pool,0));
    if(!m->descriptor_pool) {
        VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=abi->buffers};
        VkDescriptorPoolCreateInfo dp={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};
        TRY(vkCreateDescriptorPool(c->device,&dp,NULL,&m->descriptor_pool));
    }
    if(!m->descriptor_set) {
        VkDescriptorSetAllocateInfo sa={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool=m->descriptor_pool,.descriptorSetCount=1,.pSetLayouts=&m->set};
        TRY(vkAllocateDescriptorSets(c->device,&sa,&m->descriptor_set));
    }
    VkDescriptorSet set=m->descriptor_set;'''
launch=once(launch,old,new)
# The previous P5-06 code also reset the command pool later in launch.
# Remove that second reset, because descriptors are now persistent.
launch=once(launch,
    '    TRY(vkResetCommandPool(c->device,c->cached_command_pool,0));\n    VkCommandBuffer cmd=c->cached_command_buffer;',
    '    VkCommandBuffer cmd=c->cached_command_buffer;')
launch=once(launch,
    '    if(pool) vkDestroyDescriptorPool(c->device,pool,NULL);\n    return r;',
    '    return r;')
assert 'vkCreateDescriptorPool' in launch and 'm->descriptor_pool' in launch
assert launch.count('vkResetCommandPool(')==1
assert 'vkDestroyDescriptorPool' not in launch
src=src[:start]+launch+src[end:]
Path('backend_descriptor.c').write_text(src)
print('[PASS] Optimized variant generated; upstream untouched; destructor formatted for -Werror')
PY
diff -u --label a/backend_vulkan.c --label b/backend_vulkan.c backend_command.c backend_descriptor.c > descriptor-reuse-candidate.patch || [[ $? -eq 1 ]]
wc -l descriptor-reuse-candidate.patch

cat > test_reuse_lifecycle.c <<'C'
#include <kuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define OK(x) do {CUresult result=(x); if(result!=KUDA_SUCCESS){fprintf(stderr,"FAIL %s @%d: %d\n",#x,__LINE__,result);exit(1);}}while(0)
#define NEED(x) do {if(!(x)){fprintf(stderr,"FAIL %s @%d\n",#x,__LINE__);exit(1);}}while(0)
int main(int argc,char **argv){
    NEED(argc==2);CUdevice dev;CUcontext ctx;char name[256];
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));
    NEED(strstr(name,argv[1]));OK(kuCtxCreate(&ctx,0,dev));
    enum {N=257,G=16};
    float x[N+G],y[N+G],z[N+G],r[N+G];
    for(int i=0;i<N+G;i++){
        x[i]=((float)(i%17)-8.f)*0.125f;
        y[i]=((float)(i%13)-6.f)*0.25f;
        z[i]=-991.f;r[i]=0;
    }
    size_t bytes=sizeof(x);CUdeviceptr dx,dy,dz,dr;
    OK(kuMemAlloc(&dx,bytes));OK(kuMemAlloc(&dy,bytes));
    OK(kuMemAlloc(&dz,bytes));OK(kuMemAlloc(&dr,bytes));
    OK(kuMemcpyHtoD(dx,x,bytes));OK(kuMemcpyHtoD(dy,y,bytes));
    const unsigned blocks=(N+63)/64; unsigned n=N;
    for(int cycle=0;cycle<4;cycle++){
        CUmodule mod_add,mod_relu;CUfunction add,relu;
        OK(kuModuleLoad(&mod_add,"vecadd.spv"));
        OK(kuModuleLoad(&mod_relu,"relu.spv"));
        OK(kuModuleGetFunction(&add,mod_add,"vec_add"));
        OK(kuModuleGetFunction(&relu,mod_relu,"relu"));
        for(int i=0;i<N+G;i++) z[i]=-991.f;
        OK(kuMemcpyHtoD(dz,z,bytes));OK(kuMemcpyHtoD(dr,z,bytes));
        void *addargs[]={&dx,&dy,&dz,&n};
        void *reluargs[]={&dz,&dr,&n};
        for(unsigned iter=0;iter<128;iter++){
            OK(kuLaunchKernel(add,blocks,1,1,64,1,1,0,NULL,addargs,NULL));
            OK(kuLaunchKernel(relu,blocks,1,1,64,1,1,0,NULL,reluargs,NULL));
        }
        OK(kuMemcpyDtoH(z,dz,bytes));OK(kuMemcpyDtoH(r,dr,bytes));
        for(int i=0;i<N+G;i++){
            float v=i<N?x[i]+y[i]:-991.f;
            float w=i<N?(v>0?v:0):-991.f;
            if(z[i]!=v||r[i]!=w){fprintf(stderr,"FAIL cycle=%d i=%d got=%g,%g expected=%g,%g\n",cycle,i,z[i],r[i],v,w);exit(1);}
        }
        OK(kuModuleUnload(mod_relu));OK(kuModuleUnload(mod_add));
        printf("[PASS] cycle=%d: 256 launches, 257 data results and guards\n",cycle);
    }
    OK(kuMemFree(dx));OK(kuMemFree(dy));OK(kuMemFree(dz));OK(kuMemFree(dr));
    OK(kuCtxDestroy(ctx));
    puts("[PASS] 1024 total launches, module unload/reload, descriptor rebinding");return 0;
}
C

printf '========== BUILD MATCHED BINARIES ==========\n'
for variant in command descriptor; do
    mkdir "$variant"
    gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" \
        -c "backend_$variant.c" -o "$variant/backend.o"
    for test in test_vulkan test_chain test_transformer test_isolation test_reuse_lifecycle bench_dispatch; do
        gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" \
            "$test.c" "$variant/backend.o" "$AUDIT/release/libkuda.a" -lvulkan -lm -o "$variant/$test"
    done
done
# Keep CPU baseline unchanged while checking the new backend's fallback path.
for test in smoke api_regression; do
    gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" \
        "$LAB/host-port/tests/$test.c" descriptor/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o "descriptor/$test"
    env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION "./descriptor/$test"
done

clean=(env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES \
 -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE -u VK_INSTANCE_LAYERS \
 -u VK_LOADER_DEBUG -u LD_LIBRARY_PATH)

printf '========== FUNCTIONAL REGRESSION WITH VULKAN VALIDATION ==========\n'
for spec in 'NVIDIA 0x10de nvidia_icd.json' 'AMD 0x1002 radeon_icd.x86_64.json'; do
    read -r label vendor manifest <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    [[ -r "$icd" ]] || { echo "[STOP] Missing $icd"; exit 1; }
    for test in test_vulkan test_chain test_transformer test_isolation test_reuse_lifecycle; do
        args=("$label")
        [[ "$test" != test_vulkan ]] || args+=(vecadd.spv)
        log="$OUT/$label-$test-validation.log"
        "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan KUDA_AUDIT_VALIDATION=1 \
            timeout 120s "./descriptor/$test" "${args[@]}" > "$log" 2>&1 || {
              cat "$log"; echo "[FAIL] $label $test"; exit 1;
            }
        grep -Fq "vendor=$vendor" "$log" || { cat "$log"; echo '[FAIL] Incorrect GPU'; exit 1; }
        grep -Fq 'validation layer and synchronization validation requested successfully' "$log" || {
            cat "$log"; echo '[FAIL] Validation inactive'; exit 1;
        }
        if grep -Eq '\[VVL (ERROR|WARN)\]|Validation Error:|SYNC-HAZARD' "$log"; then
            cat "$log";echo '[FAIL] Validation diagnostic'; exit 1
        fi
        printf '[PASS] %s %s\n' "$label" "$test"
    done
done

printf '========== SAME-SESSION A/B/A BENCHMARK ==========\n'
for spec in 'NVIDIA nvidia_icd.json' 'AMD radeon_icd.x86_64.json'; do
    read -r label manifest <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    for stage in command-1 descriptor command-2; do
        variant=command;[[ "$stage" == descriptor ]] && variant=descriptor
        log="$OUT/$label-$stage.log"
        "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan \
            timeout 120s "./$variant/bench_dispatch" "$label" > "$log" 2>&1 || {
              cat "$log";echo '[FAIL] Benchmark';exit 1;
            }
        grep '^BENCH ' "$log" || { echo "[FAIL] Missing metrics: $log"; exit 1; }
    done
done

python3 - <<'PY'
from pathlib import Path
import re
p=re.compile(r'BENCH n=(\d+) samples=100 p50_us=([0-9.]+) p95_us=([0-9.]+) min_us=([0-9.]+)')
header='device,element_count,command_p50_us,descriptor_p50_us,latency_reduction_pct,speedup_x,command_p95_us,descriptor_p95_us'
rows=[]
print(header)
for device in ('NVIDIA','AMD'):
    runs={}
    for variant in ('command-1','descriptor','command-2'):
        d={int(n):(float(p50),float(p95)) for n,p50,p95,_ in p.findall(Path(f'{device}-{variant}.log').read_text())}
        if set(d)!={1,4099,262144}:
            raise SystemExit(f'Incomplete benchmark {device}-{variant}: {d}')
        runs[variant]=d
    for n in sorted(runs['descriptor']):
        base=sum(runs[m][n][0] for m in ('command-1','command-2'))/2
        base95=sum(runs[m][n][1] for m in ('command-1','command-2'))/2
        candidate,candidate95=runs['descriptor'][n]
        reduction=(base-candidate)/base*100
        speedup=base/candidate
        row=f'{device},{n},{base:.3f},{candidate:.3f},{reduction:+.2f},{speedup:.3f},{base95:.3f},{candidate95:.3f}'
        print(row);rows.append(row)
Path('benchmark-summary.csv').write_text(header+'\n'+'\n'.join(rows)+'\n')
PY

printf '========== UPSTREAM INTEGRITY ==========\n'
git -C "$REPO" status --short
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || { echo '[STOP] Upstream source modified'; exit 1; }
printf 'RUN_DIR=%s\n' "$OUT"
echo '========== P5-07 DESCRIPTOR REUSE EVALUATED =========='