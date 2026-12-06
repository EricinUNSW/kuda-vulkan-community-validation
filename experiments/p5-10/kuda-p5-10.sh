#!/usr/bin/env bash
# P5-10: GPU memory topology and current KUDA placement policy.
# Read-only inspection plus a repeat of the known-good grouped benchmark.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
BASE="$LAB/build/p5-09.ed5IOT"
PIN=10ad462790b4ad101bee3f07a3b177040aaf855a
[[ "$(git -C "$REPO" rev-parse HEAD)" == "$PIN" ]] || { echo '[STOP] upstream revision mismatch';exit 1; }
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || { echo '[STOP] upstream worktree changed';exit 1; }
for p in "$BASE/backend_batch.c" "$BASE/grouped/bench_group" "$BASE/grouped/smoke" "$BASE/grouped/api_regression"; do
    [[ -f "$p" ]] || { echo "[STOP] missing: $p"; exit 1; }
done
for prog in gcc python3 timeout; do command -v "$prog" >/dev/null || { echo "[STOP] missing $prog";exit 1; };done
OUT=$(mktemp -d "$LAB/build/p5-10.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\nSOURCE=%s\n' "$OUT" "$BASE"
cd "$OUT"

printf '\n========== CONFIRM BACKEND MEMORY POLICY =========\n'
python3 - "$BASE/backend_batch.c" <<'PY'
import re,sys
from pathlib import Path
s=Path(sys.argv[1]).read_text()
p=s.index('static CUresult mem_alloc(')
q=s.index('static CUresult mem_free(',p)
body=s[p:q]
checks={
    'HOST_VISIBLE requirement':'VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT' in body,
    'HOST_COHERENT requirement':'VK_MEMORY_PROPERTY_HOST_COHERENT_BIT' in body,
    'first-compatible-type selection':'t=i;break;' in body,
    'Vulkan buffer requirements':'vkGetBufferMemoryRequirements' in body,
}
for name,ok in checks.items():print('[PASS]' if ok else '[STOP]',name)
if not all(checks.values()):raise SystemExit('Source differs from verified memory-selection pattern')
print('[INFO] Current allocation selects first compatible HOST_VISIBLE | HOST_COHERENT memory type; DEVICE_LOCAL is not preferred.')
PY

cat > memory_probe.c <<'C'
#include <vulkan/vulkan.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int probe_one(VkPhysicalDevice physical, const char *label) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical, &props);
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    uint32_t count=0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,NULL);
    if (!count) { fprintf(stderr,"[FAIL] no queue families\n"); return 1; }
    VkQueueFamilyProperties *families=calloc(count,sizeof(*families));
    if (!families) return 1;
    vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,families);
    uint32_t queue_index=count;
    for (uint32_t i=0;i<count;i++) {
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && families[i].queueCount) {
            queue_index=i;break;
        }
    }
    free(families);
    if (queue_index==count) { fprintf(stderr,"[FAIL] no compute queue\n");return 1; }
    float priority=1.0f;
    VkDeviceQueueCreateInfo queue_info={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex=queue_index,.queueCount=1,.pQueuePriorities=&priority};
    VkDeviceCreateInfo device_info={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount=1,.pQueueCreateInfos=&queue_info};
    VkDevice device=VK_NULL_HANDLE;
    VkResult vr=vkCreateDevice(physical,&device_info,NULL,&device);
    if (vr!=VK_SUCCESS) { fprintf(stderr,"[FAIL] vkCreateDevice=%d\n",(int)vr);return 1; }
    VkBuffer buffer=VK_NULL_HANDLE;
    VkBufferCreateInfo buffer_info={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size=1024u*1024u,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    vr=vkCreateBuffer(device,&buffer_info,NULL,&buffer);
    if (vr!=VK_SUCCESS) {
        fprintf(stderr,"[FAIL] vkCreateBuffer=%d\n",(int)vr);
        vkDestroyDevice(device,NULL);return 1;
    }
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device,buffer,&requirements);
    printf("DEVICE %s vendor=0x%04x device=0x%04x name=%s\n",
        label,props.vendorID,props.deviceID,props.deviceName);
    printf("BUFFER %s size=%" PRIu64 " alignment=%" PRIu64 " compatible_mask=0x%08x\n",
        label,(uint64_t)requirements.size,(uint64_t)requirements.alignment,
        requirements.memoryTypeBits);
    for (uint32_t i=0;i<memory.memoryHeapCount;i++) {
        VkMemoryHeap h=memory.memoryHeaps[i];
        printf("HEAP %s index=%u bytes=%" PRIu64 " device_local=%u\n",label,i,
            (uint64_t)h.size,(unsigned)!!(h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT));
    }
    uint32_t first_mapped=UINT32_MAX,preferred_mapped=UINT32_MAX,first_local=UINT32_MAX;
    for (uint32_t i=0;i<memory.memoryTypeCount;i++) {
        VkMemoryType t=memory.memoryTypes[i];
        VkMemoryPropertyFlags f=t.propertyFlags;
        unsigned compatible=!!(requirements.memoryTypeBits & (UINT32_C(1)<<i));
        unsigned local=!!(f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        unsigned visible=!!(f&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        unsigned coherent=!!(f&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        unsigned cached=!!(f&VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        printf("TYPE %s index=%u heap=%u flags=0x%08x compatible=%u local=%u visible=%u coherent=%u cached=%u\n",
            label,i,t.heapIndex,(unsigned)f,compatible,local,visible,coherent,cached);
        printf("TYPE,%s,0x%04x,%u,%u,%u,%u,%u,%u,%u,%" PRIu64 "\n",
            label,props.vendorID,i,t.heapIndex,compatible,local,visible,coherent,cached,
            (uint64_t)memory.memoryHeaps[t.heapIndex].size);
        if (!compatible) continue;
        if (local && first_local==UINT32_MAX) first_local=i;
        if (visible && coherent && first_mapped==UINT32_MAX) first_mapped=i;
        if (visible && coherent && local && preferred_mapped==UINT32_MAX) preferred_mapped=i;
    }
    printf("SELECT %s current_host_mapped=%d preferred_local_mapped=%d any_device_local=%d\n",
        label,first_mapped==UINT32_MAX?-1:(int)first_mapped,
        preferred_mapped==UINT32_MAX?-1:(int)preferred_mapped,
        first_local==UINT32_MAX?-1:(int)first_local);
    if (first_mapped==UINT32_MAX) {
        fprintf(stderr,"[FAIL] current KUDA allocation policy has no compatible memory type\n");
        vkDestroyBuffer(device,buffer,NULL);vkDestroyDevice(device,NULL);return 1;
    }
    VkMemoryPropertyFlags chosen=memory.memoryTypes[first_mapped].propertyFlags;
    if (!(chosen & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        puts("[INFO] Current allocation is NOT DEVICE_LOCAL. GPU-local buffers with transfer staging merit evaluation.");
    else puts("[INFO] Current mapped allocation is also DEVICE_LOCAL; test bandwidth before changing policy.");
    vkDestroyBuffer(device,buffer,NULL);
    vkDestroyDevice(device,NULL);
    return 0;
}
int main(int argc,char **argv) {
    if (argc!=2 || (strcmp(argv[1],"NVIDIA") && strcmp(argv[1],"AMD"))) {
        fprintf(stderr,"Usage: memory_probe NVIDIA|AMD\n");return 2;
    }
    uint32_t vendor=strcmp(argv[1],"NVIDIA")==0 ? 0x10deu : 0x1002u;
    VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName="KUDA memory topology",.apiVersion=VK_API_VERSION_1_0};
    VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance instance=VK_NULL_HANDLE;
    VkResult vr=vkCreateInstance(&ci,NULL,&instance);
    if (vr!=VK_SUCCESS) {fprintf(stderr,"[FAIL] vkCreateInstance=%d\n",(int)vr);return 1;}
    uint32_t count=0;
    vr=vkEnumeratePhysicalDevices(instance,&count,NULL);
    if (vr!=VK_SUCCESS || !count) {
        fprintf(stderr,"[FAIL] enumerate physical devices=%d count=%u\n",(int)vr,count);
        vkDestroyInstance(instance,NULL);return 1;
    }
    VkPhysicalDevice *devices=calloc(count,sizeof(*devices));
    if (!devices) {vkDestroyInstance(instance,NULL);return 1;}
    vr=vkEnumeratePhysicalDevices(instance,&count,devices);
    if (vr!=VK_SUCCESS) {
        fprintf(stderr,"[FAIL] enumerate device list=%d\n",(int)vr);
        free(devices);vkDestroyInstance(instance,NULL);return 1;
    }
    int found=0,result=1;
    for (uint32_t i=0;i<count;i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[i],&p);
        if (p.vendorID==vendor && (p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                                   p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) {
            result=probe_one(devices[i],argv[1]);found=1;break;
        }
    }
    if (!found) fprintf(stderr,"[FAIL] selected physical GPU vendor not present: 0x%04x\n",vendor);
    free(devices);
    vkDestroyInstance(instance,NULL);
    return result;
}
C

printf '\n========== COMPILE MEMORY TOPOLOGY PROBE =========\n'
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -pedantic -fsyntax-only memory_probe.c
gcc -std=gnu11 -O2 -g -Wall -Wextra -Werror -pedantic memory_probe.c -lvulkan -o memory_probe
echo '[PASS] Native Vulkan memory topology probe compiled under -Werror'

printf 'device,vendor_id,type_index,heap_index,storage_compatible,device_local,host_visible,host_coherent,host_cached,heap_bytes\n' > memory-types.csv
clean=(env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u VK_INSTANCE_LAYERS \
    -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT \
    -u VK_LOADER_DRIVERS_DISABLE -u VK_LOADER_DEBUG -u LD_LIBRARY_PATH)
for spec in 'NVIDIA nvidia_icd.json 0x10de' 'AMD radeon_icd.x86_64.json 0x1002'; do
    read -r label manifest vendor <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    [[ -f "$icd" ]] || { echo "[STOP] Missing ICD: $icd";exit 1; }
    printf '\n========== %s GPU MEMORY TOPOLOGY =========\n' "$label"
    "${clean[@]}" VK_ICD_FILENAMES="$icd" timeout 60s ./memory_probe "$label" > "$label-memory.log" 2>&1 || { cat "$label-memory.log";exit 1; }
    cat "$label-memory.log"
    grep -Fq "vendor=$vendor" "$label-memory.log" || { echo '[STOP] device mismatch';exit 1; }
    grep '^TYPE,' "$label-memory.log" | sed 's/^TYPE,//' >> memory-types.csv
    printf '\n========== %s EXISTING GROUPED BASELINE =========\n' "$label"
    (cd "$BASE" && "${clean[@]}" VK_ICD_FILENAMES="$icd" KUDA_BACKEND=vulkan KUDA_DESCRIPTOR_MODE=auto \
        timeout 180s ./grouped/bench_group "$label" grouped) > "$label-grouped.log" 2>&1 || { cat "$label-grouped.log";exit 1; }
    cat "$label-grouped.log"
    [[ $(grep -c '^GROUP_BENCH ' "$label-grouped.log") == 3 ]] || { echo '[STOP] benchmark output incomplete';exit 1; }
done

printf '\n========== SUMMARY AND NEXT MEMORY DESIGN =========\n'
python3 - <<'PY'
from pathlib import Path
import csv,re
rows=list(csv.DictReader(Path('memory-types.csv').open()))
for name in ('NVIDIA','AMD'):
    lines=Path(name+'-memory.log').read_text()
    m=re.search(r'^SELECT '+name+r' current_host_mapped=(-?\d+) preferred_local_mapped=(-?\d+) any_device_local=(-?\d+)$',lines,re.M)
    if not m:raise SystemExit('[STOP] memory selection summary missing for '+name)
    current,local_mapped,local=map(int,m.groups())
    matches=[r for r in rows if r['device']==name and int(r['type_index'])==current]
    if len(matches)!=1:raise SystemExit('[STOP] ambiguous memory mapping for '+name)
    row=matches[0]
    print(f'{name}: current_type={current}, device_local={row["device_local"]}, host_visible={row["host_visible"]}, host_coherent={row["host_coherent"]}')
    if row['device_local']=='0':
        if local_mapped>=0:print(f'  NEXT: A/B memory type selection (device-local host-mapped type {local_mapped} exists)')
        elif local>=0:print(f'  NEXT: device-local storage plus staging buffer transfers (type {local} available)')
        else:print('  NEXT: device-local memory unavailable; retain current path and inspect driver details')
    else:print('  NEXT: already local; benchmark transfer/bandwidth before changing allocation policy')
print('Saved: memory-types.csv and per-device memory / grouped benchmark logs')
PY
printf '\n========== UPSTREAM STATUS =========\n'
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || { echo '[STOP] Upstream changed';exit 1; }
printf 'RUN_DIR=%s\n' "$OUT"
echo '========== PHASE P5-10 MEMORY TOPOLOGY COMPLETE =========='