#!/usr/bin/env bash
# KUDA Vulkan M3-02c: compare transient vs persistent descriptors in one backend binary.
# Experimental, no changes to upstream or system packages.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
SRC="$REPO/kuda/libs/kuda"
PREV="$LAB/build/p5-07.LSwbXb"
AUDIT="$LAB/build/p5-05.nGiYgU"
EXPECTED=10ad462790b4ad101bee3f07a3b177040aaf855a
[[ $(git -C "$REPO" rev-parse HEAD) == "$EXPECTED" ]] || { echo '[STOP] Upstream revision differs'; exit 1; }
[[ -z $(git -C "$REPO" status --porcelain) ]] || { echo '[STOP] Upstream worktree has modifications'; exit 1; }
for f in backend_command.c backend_descriptor.c shader_images.h test_vulkan.c test_chain.c test_transformer.c test_isolation.c test_reuse_lifecycle.c bench_dispatch.c; do
    [[ -f "$PREV/$f" ]] || { echo "[STOP] Missing $PREV/$f"; exit 1; }
done
[[ -f "$AUDIT/release/libkuda.a" ]] || { echo '[STOP] KUDA library missing';exit 1; }
mkdir -p "$LAB/build"
OUT=$(mktemp -d "$LAB/build/p5-08.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\nSOURCE=%s\n' "$OUT" "$PREV"
cd "$OUT"
cp "$PREV"/{backend_command.c,backend_descriptor.c,shader_images.h,test_vulkan.c,test_chain.c,test_transformer.c,test_isolation.c,test_reuse_lifecycle.c,bench_dispatch.c} .
cp "$PREV"/{vecadd,gemm,relu,rmsnorm,softmax,silu,rope}.spv .

printf '========== BUILD SINGLE-BINARY DESCRIPTOR POLICY ==========';echo
python3 - <<'PY'
from pathlib import Path
src=Path('backend_descriptor.c').read_text()
start=src.index('static CUresult launch(')
end=src.index('static CUresult stream_unsupported(',start)
launch=src[start:end]
anchor='''    if(c->cached_command_pool)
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
replacement='''    /* A/B runtime selection: the rest of the compute launch remains identical.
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
    VkDescriptorPool temporary_pool=VK_NULL_HANDLE;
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
    }'''
if launch.count(anchor)!=1:
    raise SystemExit(f'[STOP] Descriptor allocation anchor not unique (found {launch.count(anchor)})')
launch=launch.replace(anchor,replacement,1)
# The pool pointer is needed in the launch epilogue for the transient path.
# Keep the declaration before any goto done from the earlier cached-pool reset.
needle='''    CUresult r=KUDA_SUCCESS;
    /* Earlier synchronous submission completed before this function returned.'''
assert needle in launch, 'Expected launch prologue missing'
launch=launch.replace(needle,'''    CUresult r=KUDA_SUCCESS;
    VkDescriptorPool temporary_pool=VK_NULL_HANDLE;
    /* Earlier synchronous submission completed before this function returned.''',1)
# Drop redundant declaration in the replacement block; leave only the prologue one.
needle='''    VkDescriptorPool temporary_pool=VK_NULL_HANDLE;
    VkDescriptorPool *pool='''
assert needle in launch
launch=launch.replace(needle,'''    VkDescriptorPool *pool=''',1)
# P5-07 preserved the P5-06 context-owned command/fence comment at the
# cleanup label. Match the actual generated code, not a shortened template.
old='''done:
    /* The command pool and fence remain owned by the context. */
    return r;'''
new='''done:
    /* The command pool and fence remain owned by the context. */
    if(temporary_pool) vkDestroyDescriptorPool(c->device,temporary_pool,NULL);
    return r;'''
if launch.count(old)!=1:
    raise SystemExit(f'[STOP] Unexpected launch cleanup (anchor matches={launch.count(old)}); source preserved')
launch=launch.replace(old,new,1)
assert launch.count('vkResetCommandPool(')==1
assert 'vkDestroyDescriptorPool(c->device,temporary_pool,NULL)' in launch
src=src[:start]+launch+src[end:]
Path('backend_policy.c').write_text(src)
print('[PASS] Same Vulkan backend binary can run transient / persistent / auto')
PY

diff -u --label a/backend_vulkan.c --label b/backend_vulkan.c backend_descriptor.c backend_policy.c > descriptor-policy-candidate.patch || [[ $? -eq 1 ]]
wc -l descriptor-policy-candidate.patch
cat > test_policy.c <<'C'
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#define OK(op) do{CUresult e=(op);if(e!=KUDA_SUCCESS){fprintf(stderr,"FAIL line %d %s = %d\n",__LINE__,#op,e);exit(1);}}while(0)
#define NEED(x) do{if(!(x)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);exit(1);}}while(0)
int main(int argc,char **argv){
    NEED(argc==2);
    CUdevice dev;CUcontext ctx;CUmodule mod;CUfunction f;char name[256];
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));
    NEED(strstr(name,argv[1]));OK(kuCtxCreate(&ctx,0,dev));
    OK(kuModuleLoad(&mod,"vecadd.spv"));OK(kuModuleGetFunction(&f,mod,"vec_add"));
    enum {N=257};float a[N],b[N],c[N];
    for(unsigned i=0;i<N;i++){a[i]=(float)i;b[i]=2.0f*(float)i;c[i]=-1.0f;}
    CUdeviceptr da,db,dc;OK(kuMemAlloc(&da,sizeof(a)));OK(kuMemAlloc(&db,sizeof(b)));OK(kuMemAlloc(&dc,sizeof(c)));
    OK(kuMemcpyHtoD(da,a,sizeof(a)));OK(kuMemcpyHtoD(db,b,sizeof(b)));
    unsigned n=N;void *args[]={&da,&db,&dc,&n};
    const char *modes[]={"transient","persistent","auto","persistent","transient"};
    for(unsigned k=0;k<sizeof(modes)/sizeof(modes[0]);k++){
        NEED(!setenv("KUDA_DESCRIPTOR_MODE",modes[k],1));
        OK(kuLaunchKernel(f,5,1,1,64,1,1,0,NULL,args,NULL));
        OK(kuMemcpyDtoH(c,dc,sizeof(c)));
        for(unsigned i=0;i<N;i++) NEED(c[i]==a[i]+b[i]);
        printf("[PASS] mode transition %s: 257/257\n",modes[k]);
    }
    NEED(!setenv("KUDA_DESCRIPTOR_MODE","invalid-mode",1));
    NEED(kuLaunchKernel(f,5,1,1,64,1,1,0,NULL,args,NULL)==KUDA_ERROR_INVALID_VALUE);
    OK(kuMemFree(da));OK(kuMemFree(db));OK(kuMemFree(dc));
    OK(kuModuleUnload(mod));OK(kuCtxDestroy(ctx));
    puts("[PASS] descriptor mode selection and transitions");return 0;
}
C

printf '========== COMPILE AND CPU REGRESSION ==========';echo
mkdir hybrid
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" -c backend_policy.c -o hybrid/backend.o
for test in test_vulkan test_chain test_transformer test_isolation test_reuse_lifecycle test_policy bench_dispatch;do
    gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" \
        "$test.c" hybrid/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o "hybrid/$test"
done
for test in smoke api_regression;do
    gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" \
        "$LAB/host-port/tests/$test.c" hybrid/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o "hybrid/$test"
    env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u KUDA_DESCRIPTOR_MODE "./hybrid/$test"
done
clean=(env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u KUDA_DESCRIPTOR_MODE \
    -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT \
    -u VK_LOADER_DRIVERS_DISABLE -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u LD_LIBRARY_PATH)

printf '========== VULKAN COMPUTE REGRESSION (ALL MODES) ==========';echo
for spec in 'NVIDIA 0x10de nvidia_icd.json' 'AMD 0x1002 radeon_icd.x86_64.json';do
    read -r device vendor manifest <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    [[ -r "$icd" ]] || { echo "[STOP] Missing $icd";exit 1; }
    for mode in transient persistent auto;do
        for test in test_vulkan test_chain test_transformer test_isolation test_reuse_lifecycle;do
            args=("$device"); [[ "$test" != test_vulkan ]] || args+=(vecadd.spv)
            log="$OUT/$device-$mode-$test-validation.log"
            "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan \
                KUDA_DESCRIPTOR_MODE="$mode" KUDA_AUDIT_VALIDATION=1 \
                timeout 120s "./hybrid/$test" "${args[@]}" > "$log" 2>&1 || {
                    cat "$log";echo "[FAIL] $device $mode $test";exit 1;
                }
            grep -Fq "vendor=$vendor" "$log" || { cat "$log";echo '[FAIL] Device mismatch';exit 1; }
            grep -Fq 'validation layer and synchronization validation requested successfully' "$log" || { cat "$log";echo '[FAIL] Validation not enabled';exit 1;}
            if grep -Eq '\[VVL (ERROR|WARN)\]|Validation Error:|SYNC-HAZARD' "$log";then cat "$log";echo '[FAIL] Vulkan diagnostic';exit 1;fi
            echo "[PASS] $device $mode $test"
        done
    done
    log="$OUT/$device-policy-transitions.log"
    "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan KUDA_AUDIT_VALIDATION=1 \
        timeout 120s ./hybrid/test_policy "$device" > "$log" 2>&1 || { cat "$log";exit 1;}
    grep -Fq "vendor=$vendor" "$log" || { cat "$log";exit 1;}
    if grep -Eq '\[VVL (ERROR|WARN)\]|Validation Error:|SYNC-HAZARD' "$log";then cat "$log";exit 1;fi
    echo "[PASS] $device in-process mode transitions"
done

printf '========== SAME BINARY, 3-ROUND ABBA PERFORMANCE CROSSOVER ==========';echo
for spec in 'NVIDIA nvidia_icd.json' 'AMD radeon_icd.x86_64.json';do
    read -r device manifest <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    for round in 1 2 3;do
        idx=0
        for mode in transient persistent persistent transient;do
            idx=$((idx+1))
            log="$OUT/$device-round$round-$idx-$mode.log"
            "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan KUDA_DESCRIPTOR_MODE="$mode" \
                timeout 120s ./hybrid/bench_dispatch "$device" > "$log" 2>&1 || { cat "$log";echo '[FAIL] Bench run';exit 1;}
            grep -c '^BENCH ' "$log" | grep -qx '3' || { cat "$log";echo '[FAIL] Incomplete measurements';exit 1;}
            printf '[BENCH] %s round %d pass %d mode=%s\n' "$device" "$round" "$idx" "$mode"
        done
    done
    # The automatic policy is measured as a separate check; not used in A/B stats.
    "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan KUDA_DESCRIPTOR_MODE=auto \
        timeout 120s ./hybrid/bench_dispatch "$device" > "$OUT/$device-auto.log" 2>&1 || { echo '[FAIL] auto benchmark';exit 1;}
done

python3 - <<'PY'
from pathlib import Path
from statistics import median
import re,csv
p=re.compile(r'BENCH n=(\d+) samples=100 p50_us=([0-9.]+) p95_us=([0-9.]+) min_us=([0-9.]+)')
rows=[]
for device in ('NVIDIA','AMD'):
    vals={(mode,n):[] for mode in ('transient','persistent') for n in (1,4099,262144)}
    p95={(mode,n):[] for mode in ('transient','persistent') for n in (1,4099,262144)}
    for round in (1,2,3):
        for idx,mode in enumerate(('transient','persistent','persistent','transient'),1):
            logfile=Path(f'{device}-round{round}-{idx}-{mode}.log')
            measurements=p.findall(logfile.read_text())
            if len(measurements)!=3:raise SystemExit(f'Incomplete {logfile}')
            for n,med,p95v,_ in measurements:
                key=(mode,int(n));vals[key].append(float(med));p95[key].append(float(p95v))
    auto=p.findall(Path(f'{device}-auto.log').read_text())
    if len(auto)!=3:raise SystemExit(f'Incomplete auto run for {device}')
    for n in (1,4099,262144):
        a=median(vals['transient',n]);b=median(vals['persistent',n]);reduction=100*(a-b)/a
        a_spread=100*(max(vals['transient',n])-min(vals['transient',n]))/a
        b_spread=100*(max(vals['persistent',n])-min(vals['persistent',n]))/b
        rows.append(dict(device=device,elements=n,transient_p50_us=f'{a:.3f}',persistent_p50_us=f'{b:.3f}',reduction_pct=f'{reduction:+.2f}',speedup_x=f'{a/b:.3f}',
            transient_p95_us=f'{median(p95["transient",n]):.3f}',persistent_p95_us=f'{median(p95["persistent",n]):.3f}',
            transient_p50_spread_pct=f'{a_spread:.1f}',persistent_p50_spread_pct=f'{b_spread:.1f}',
            auto_p50_us=next(med for count,med,*_ in auto if int(count)==n),auto_mode='persistent' if device=='AMD' else 'transient'))
keys=list(rows[0])
with Path('benchmark-summary.csv').open('w',newline='') as out:
    writer=csv.DictWriter(out,fieldnames=keys);writer.writeheader();writer.writerows(rows)
print(','.join(keys))
for row in rows:print(','.join(str(row[k]) for k in keys))
print('Note: spread is (max-min)/median of six run-level P50 values. Large spreads indicate uncertain comparisons.')
PY
printf '========== UPSTREAM STATUS ==========';echo
git -C "$REPO" status --short
[[ -z $(git -C "$REPO" status --porcelain) ]] || { echo '[STOP] upstream modified';exit 1;}
printf 'RUN_DIR=%s\n' "$OUT"
echo '========== PHASE P5-08 COMPLETE =========='