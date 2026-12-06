#!/usr/bin/env bash
# KUDA Linux Vulkan M3-02a: reuse compute command pool, command buffer and fence.
# Does not change system packages, upstream source or earlier experiment directories.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
SRC="$REPO/kuda/libs/kuda"
M2="$LAB/build/p5-04.z27DJj"
AUDIT="$LAB/build/p5-05.nGiYgU"
EXPECTED=10ad462790b4ad101bee3f07a3b177040aaf855a
[[ "$(git -C "$REPO" rev-parse HEAD)" == "$EXPECTED" ]] || { echo "[STOP] Upstream version changed"; exit 1; }
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || { echo "[STOP] Upstream worktree is not clean"; exit 1; }
for f in "$AUDIT/backend_audit.c" "$AUDIT/release/libkuda.a" "$AUDIT/bench_dispatch.c" "$AUDIT/test_isolation.c" "$AUDIT/test_vulkan.c" "$AUDIT/test_chain.c" "$AUDIT/test_transformer.c" "$M2/shader_images.h"; do
    [[ -f "$f" ]] || { echo "[STOP] Missing prerequisite: $f"; exit 1; }
done
OUT=$(mktemp -d "$LAB/build/p5-06.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\n' "$OUT"
cd "$OUT"
cp "$AUDIT/backend_audit.c" backend_baseline.c
cp "$M2/shader_images.h" .
cp "$AUDIT/"{test_vulkan,test_chain,test_transformer,test_isolation,bench_dispatch}.c .
cp "$M2/"{vecadd,gemm,relu,rmsnorm,softmax,silu,rope}.spv .

printf '========== GENERATE MINIMAL REUSE CANDIDATE ==========\n'
python3 - <<'PY'
from pathlib import Path
src = Path('backend_baseline.c').read_text()

def once(s, old, new):
    hits = s.count(old)
    if hits != 1:
        raise SystemExit(f'[STOP] Expected one matching anchor; got {hits}: {old[:100]!r}')
    return s.replace(old, new, 1)

src = once(src,
    'struct context { VkDevice device; VkQueue queue; uint32_t family; VkPhysicalDeviceMemoryProperties mem; struct allocation *allocs; };',
    '''struct context {
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem;
    struct allocation *allocs;
    VkCommandPool cached_command_pool;
    VkCommandBuffer cached_command_buffer;
    VkFence cached_launch_fence;
};''')

src = once(src,
    '    vkDestroyDevice(c->device,NULL);free(c);ctx->be_priv=NULL;return r;',
    '''    /* The core unloads modules before calling ctx_destroy. */
    if(c->cached_launch_fence) vkDestroyFence(c->device,c->cached_launch_fence,NULL);
    if(c->cached_command_pool) vkDestroyCommandPool(c->device,c->cached_command_pool,NULL);
    vkDestroyDevice(c->device,NULL);free(c);ctx->be_priv=NULL;return r;''')

start = src.index('static CUresult launch(')
end = src.index('static CUresult stream_unsupported(', start)
launch = src[start:end]
launch = once(launch,
    'CUresult r=KUDA_SUCCESS;VkDescriptorPool pool=VK_NULL_HANDLE;VkCommandPool commands=VK_NULL_HANDLE;VkFence fence=VK_NULL_HANDLE;',
    'CUresult r=KUDA_SUCCESS;VkDescriptorPool pool=VK_NULL_HANDLE;')

pool_start = launch.index('    VkCommandPoolCreateInfo pi=')
begin_start = launch.index('    VkCommandBufferBeginInfo bi=', pool_start)
old = launch[pool_start:begin_start]
new = '''    /* Synchronous-only context: previous dispatch is complete before reuse. */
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
    TRY(vkResetCommandPool(c->device,c->cached_command_pool,0));
    VkCommandBuffer cmd=c->cached_command_buffer;
'''
launch = once(launch, old, new)

fence_start = launch.index('    VkFenceCreateInfo fi=', launch.index('    VkCommandBufferBeginInfo bi='))
done_start = launch.index('done:if(fence)', fence_start)
old = launch[fence_start:done_start]
new = '''    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount=1,.pCommandBuffers=&cmd};
    TRY(vkResetFences(c->device,1,&c->cached_launch_fence));
    TRY(vkQueueSubmit(c->queue,1,&si,c->cached_launch_fence));
    r=convert(vkWaitForFences(c->device,1,&c->cached_launch_fence,VK_TRUE,UINT64_MAX));
    if(r) (void)vkDeviceWaitIdle(c->device);
'''
launch = once(launch, old, new)

old_cleanup_start = launch.index('done:if(fence)')
old_cleanup_end = launch.index('\n}', old_cleanup_start)
old = launch[old_cleanup_start:old_cleanup_end]
new = '''done:
    /* The command pool and fence remain owned by the context. */
    if(pool) vkDestroyDescriptorPool(c->device,pool,NULL);
    return r;'''
launch = once(launch, old, new)
assert 'vkCreateCommandPool' in launch
assert 'vkResetCommandPool' in launch
assert 'vkResetFences' in launch
assert 'done:if(fence)' not in launch
src = src[:start] + launch + src[end:]
Path('backend_cached.c').write_text(src)
print('[PASS] Reuse variant generated; upstream unchanged')
PY

diff -u --label a/backend_vulkan.c --label b/backend_vulkan.c backend_baseline.c backend_cached.c > backend-cache-candidate.patch || [[ $? -eq 1 ]]
wc -l backend-cache-candidate.patch

printf '========== BUILD MATCHED BASELINE AND CANDIDATE ==========\n'
for variant in baseline cached; do
    mkdir "$variant"
    gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror \
        -I"$SRC/include" -I"$SRC/src" \
        -c "backend_$variant.c" -o "$variant/backend.o"
    for test in test_vulkan test_chain test_transformer test_isolation bench_dispatch; do
        gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror \
            -I"$SRC/include" -I"$SRC/src" \
            "$test.c" "$variant/backend.o" "$AUDIT/release/libkuda.a" \
            -lvulkan -lm -o "$variant/$test"
    done
done
# Exercise CPU fallback as well, with the new backend linked.
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" \
    "$LAB/host-port/tests/smoke.c" cached/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o cached/smoke
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -I"$SRC/include" -I"$SRC/src" \
    "$LAB/host-port/tests/api_regression.c" cached/backend.o "$AUDIT/release/libkuda.a" -lvulkan -lm -o cached/api_regression
env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION ./cached/smoke
env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION ./cached/api_regression

clean=(env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u LD_LIBRARY_PATH)

printf '========== COMPUTE RESULTS & VULKAN VALIDATION ==========\n'
for spec in 'NVIDIA 0x10de nvidia_icd.json' 'AMD 0x1002 radeon_icd.x86_64.json'; do
    read -r label vendor manifest <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    [[ -r "$icd" ]] || { echo "[STOP] Missing Vulkan ICD $icd"; exit 1; }
    for test in test_vulkan test_chain test_transformer test_isolation; do
        args=()
        case "$test" in
            test_vulkan) args=("$label" vecadd.spv);;
            *) args=("$label");;
        esac
        log="$OUT/$label-$test-validation.log"
        "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan KUDA_AUDIT_VALIDATION=1 \
            timeout 120s "./cached/$test" "${args[@]}" > "$log" 2>&1 || {
              cat "$log"; echo "[FAIL] $label $test"; exit 1;
            }
        if ! grep -Fq "vendor=$vendor" "$log"; then
            cat "$log"; echo "[FAIL] Wrong GPU selected"; exit 1
        fi
        if ! grep -Fq 'validation layer and synchronization validation requested successfully' "$log"; then
            cat "$log"; echo "[FAIL] Validation was not activated"; exit 1
        fi
        if grep -Eq '\[VVL (ERROR|WARN)\]|Validation Error:|SYNC-HAZARD' "$log"; then
            cat "$log"; echo "[FAIL] Vulkan diagnostic from $label $test"; exit 1
        fi
        echo "[PASS] $label $test (Vulkan validation enabled)"
    done
done

printf '========== SAME-SESSION P50/P95 BENCHMARK ==========\n'
for spec in 'NVIDIA nvidia_icd.json' 'AMD radeon_icd.x86_64.json'; do
    read -r label manifest <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    for mode in baseline-1 cached baseline-2; do
        exe=baseline
        [[ "$mode" != cached ]] || exe=cached
        "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan \
            timeout 120s "./$exe/bench_dispatch" "$label" > "$OUT/$label-$mode.log" 2>&1 || {
              cat "$OUT/$label-$mode.log"; echo "[FAIL] $label $mode"; exit 1;
            }
        grep '^BENCH ' "$OUT/$label-$mode.log" || { echo "[FAIL] Missing benchmark records"; exit 1; }
    done
done

python3 - <<'PY'
from pathlib import Path
import re
pattern=re.compile(r'BENCH n=(\d+) samples=100 p50_us=([0-9.]+) p95_us=([0-9.]+) min_us=([0-9.]+)')
print('device,element_count,baseline_p50_us,cached_p50_us,latency_reduction_pct,speedup_x,baseline_p95_us,cached_p95_us')
rows=[]
for device in ['NVIDIA','AMD']:
    tables={}
    for mode in ['baseline-1','cached','baseline-2']:
        text=Path(f'{device}-{mode}.log').read_text()
        rec={int(n):(float(p50),float(p95)) for n,p50,p95,_ in pattern.findall(text)}
        if set(rec)!={1,4099,262144}:
            raise SystemExit(f'Incomplete benchmark {device}-{mode}: {rec}')
        tables[mode]=rec
    for n in sorted(tables['cached']):
        base_p50=sum(tables[m][n][0] for m in ['baseline-1','baseline-2'])/2
        base_p95=sum(tables[m][n][1] for m in ['baseline-1','baseline-2'])/2
        new_p50,new_p95=tables['cached'][n]
        reduction=(base_p50-new_p50)/base_p50*100
        speedup=base_p50/new_p50
        line=f'{device},{n},{base_p50:.3f},{new_p50:.3f},{reduction:+.2f},{speedup:.3f},{base_p95:.3f},{new_p95:.3f}'
        print(line)
        rows.append(line)
Path('benchmark-summary.csv').write_text('device,element_count,baseline_p50_us,cached_p50_us,latency_reduction_pct,speedup_x,baseline_p95_us,cached_p95_us\n'+'\n'.join(rows)+'\n')
PY

printf '========== UPSTREAM INTEGRITY ==========\n'
git -C "$REPO" status --short
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || { echo '[STOP] Upstream worktree changed'; exit 1; }
printf 'RUN_DIR=%s\n' "$OUT"
echo '========== P5-06 COMMAND-RESOURCE REUSE EVALUATED =========='