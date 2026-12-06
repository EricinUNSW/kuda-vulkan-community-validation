#!/usr/bin/env bash
# KUDA Lab: verify host-build patch and run a hardware-only Vulkan compute probe.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
PATCH="$LAB/patches/0001-kuda-host-build.patch"
mkdir -p "$LAB/build"
OUT=$(mktemp -d "$LAB/build/p5-01.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\n' "$OUT"
echo '========== PATCH BUILD VERIFICATION =========='
git -C "$REPO" rev-parse HEAD
git -C "$REPO" status --short
mkdir "$OUT/patch-tree"
cp -a "$REPO/kuda" "$OUT/patch-tree/"
(cd "$OUT/patch-tree"; git apply --check "$PATCH"; git apply "$PATCH")
for mode in release sanitize; do
    opts=(-DCMAKE_BUILD_TYPE=Release -DKUDA_SANITIZE=OFF)
    if [[ $mode == sanitize ]]; then
        opts=(-DCMAKE_BUILD_TYPE=Debug -DKUDA_SANITIZE=ON)
    fi
    cmake -S "$OUT/patch-tree/kuda/host" -B "$OUT/patch-$mode" "${opts[@]}"
    cmake --build "$OUT/patch-$mode" --parallel 8
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        ctest --test-dir "$OUT/patch-$mode" --output-on-failure -V
done
echo '[PASS] Patch builds and tests without KUDA_SOURCE_DIR override'
cd "$OUT"
echo '========== VULKAN TOOLCHAIN =========='
for tool in gcc glslangValidator spirv-val vulkaninfo; do
    command -v "$tool"
done
test -f /usr/include/vulkan/vulkan.h
cat > vecadd.comp <<'GLSL'
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) buffer Data {
    float a[257];
    float b[257];
    float c[257];
} data;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < 257u) data.c[i] = data.a[i] + data.b[i];
}
GLSL
cat > vk_probe.c <<'C'
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "[FAIL] %s: VkResult=%d\n", #call, (int)r_); exit(1); } } while (0)
#define NEED(cond) do { if (!(cond)) { fprintf(stderr, "[FAIL] %s\n", #cond); exit(1); } } while (0)
enum { N = 257, WORDS = 3*N };

int main(int argc, char **argv) {
    NEED(argc == 3);
    unsigned vendor = (unsigned)strtoul(argv[1], NULL, 0);
    VkApplicationInfo app = { .sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName="KUDA Lab Vulkan probe", .apiVersion=VK_API_VERSION_1_0 };
    VkInstanceCreateInfo ici = { .sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo=&app };
    VkInstance inst;
    VK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t count=0;
    VK(vkEnumeratePhysicalDevices(inst, &count, NULL));
    NEED(count > 0);
    VkPhysicalDevice *devices=calloc(count,sizeof(*devices)); NEED(devices);
    VK(vkEnumeratePhysicalDevices(inst, &count, devices));
    VkPhysicalDevice phys=VK_NULL_HANDLE;
    VkPhysicalDeviceProperties prop={0};
    for (uint32_t i=0;i<count;i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[i],&p);
        printf("DEVICE vendor=0x%04x type=%u name=%s\n",p.vendorID,(unsigned)p.deviceType,p.deviceName);
        if (phys==VK_NULL_HANDLE && p.vendorID==vendor &&
            (p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) {
            phys=devices[i]; prop=p;
        }
    }
    free(devices);
    NEED(phys != VK_NULL_HANDLE);
    printf("SELECTED %s (vendor=0x%04x, device=0x%04x)\n",prop.deviceName,prop.vendorID,prop.deviceID);
    uint32_t nq=0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys,&nq,NULL);
    NEED(nq>0);
    VkQueueFamilyProperties *qs=calloc(nq,sizeof(*qs)); NEED(qs);
    vkGetPhysicalDeviceQueueFamilyProperties(phys,&nq,qs);
    uint32_t family=UINT32_MAX;
    for(uint32_t i=0;i<nq;i++) if(qs[i].queueCount && (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {family=i;break;}
    free(qs); NEED(family!=UINT32_MAX);
    float priority=1.0f;
    VkDeviceQueueCreateInfo qci={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=family,.queueCount=1,.pQueuePriorities=&priority};
    VkDeviceCreateInfo dci={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,.pQueueCreateInfos=&qci};
    VkDevice dev; VK(vkCreateDevice(phys,&dci,NULL,&dev));
    VkQueue queue; vkGetDeviceQueue(dev,family,0,&queue);
    VkDeviceSize bytes=WORDS*sizeof(float);
    VkBufferCreateInfo bci={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=bytes,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer buffer; VK(vkCreateBuffer(dev,&bci,NULL,&buffer));
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev,buffer,&req);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys,&mp);
    uint32_t mt=UINT32_MAX; int coherent=0;
    for(uint32_t i=0;i<mp.memoryTypeCount;i++) {
        VkMemoryPropertyFlags f=mp.memoryTypes[i].propertyFlags;
        if(!(req.memoryTypeBits & (UINT32_C(1)<<i)) || !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
        if(mt==UINT32_MAX || (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            mt=i; coherent=!!(f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if(coherent) break;
    }
    NEED(mt!=UINT32_MAX);
    printf("MEMORY type=%u coherent=%d\n",mt,coherent);
    VkMemoryAllocateInfo mai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=req.size,.memoryTypeIndex=mt};
    VkDeviceMemory mem; VK(vkAllocateMemory(dev,&mai,NULL,&mem));
    VK(vkBindBufferMemory(dev,buffer,mem,0));
    void *mapped; VK(vkMapMemory(dev,mem,0,VK_WHOLE_SIZE,0,&mapped));
    float *p=mapped;
    float expected[N];
    for(unsigned i=0;i<N;i++) {p[i]=(float)i; p[N+i]=(float)(2*i); p[2*N+i]=-1.0f; expected[i]=(float)(3*i);}
    VkMappedMemoryRange range={.sType=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,.memory=mem,.offset=0,.size=VK_WHOLE_SIZE};
    if(!coherent) VK(vkFlushMappedMemoryRanges(dev,1,&range));
    VkDescriptorSetLayoutBinding binding={.binding=0,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo slci={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=1,.pBindings=&binding};
    VkDescriptorSetLayout sl; VK(vkCreateDescriptorSetLayout(dev,&slci,NULL,&sl));
    VkPipelineLayoutCreateInfo plci={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&sl};
    VkPipelineLayout pl; VK(vkCreatePipelineLayout(dev,&plci,NULL,&pl));
    VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1};
    VkDescriptorPoolCreateInfo dpci={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};
    VkDescriptorPool pool; VK(vkCreateDescriptorPool(dev,&dpci,NULL,&pool));
    VkDescriptorSetAllocateInfo dsai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=pool,.descriptorSetCount=1,.pSetLayouts=&sl};
    VkDescriptorSet ds; VK(vkAllocateDescriptorSets(dev,&dsai,&ds));
    VkDescriptorBufferInfo dbi={.buffer=buffer,.offset=0,.range=bytes};
    VkWriteDescriptorSet w={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds,.dstBinding=0,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&dbi};
    vkUpdateDescriptorSets(dev,1,&w,0,NULL);
    FILE *f=fopen(argv[2],"rb"); NEED(f); NEED(fseek(f,0,SEEK_END)==0);
    long len=ftell(f); NEED(len>0 && len%4==0 && len<=16*1024*1024); rewind(f);
    uint32_t *code=malloc((size_t)len); NEED(code); NEED(fread(code,1,(size_t)len,f)==(size_t)len); fclose(f);
    VkShaderModuleCreateInfo smci={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=(size_t)len,.pCode=code};
    VkShaderModule shader; VK(vkCreateShaderModule(dev,&smci,NULL,&shader)); free(code);
    VkComputePipelineCreateInfo pci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=shader,.pName="main"},.layout=pl};
    VkPipeline pipeline; VK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pci,NULL,&pipeline));
    VkCommandPoolCreateInfo cpci={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=family};
    VkCommandPool cp; VK(vkCreateCommandPool(dev,&cpci,NULL,&cp));
    VkCommandBufferAllocateInfo cbai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cp,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
    VkCommandBuffer cmd; VK(vkAllocateCommandBuffers(dev,&cbai,&cmd));
    VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK(vkBeginCommandBuffer(cmd,&begin));
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,NULL);
    vkCmdDispatch(cmd,(N+63)/64,1,1);
    VkMemoryBarrier barrier={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,NULL,0,NULL);
    VK(vkEndCommandBuffer(cmd));
    VkFenceCreateInfo fci={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence; VK(vkCreateFence(dev,&fci,NULL,&fence));
    VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
    VK(vkQueueSubmit(queue,1,&submit,fence));
    VK(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_C(10000000000)));
    if(!coherent) VK(vkInvalidateMappedMemoryRanges(dev,1,&range));
    unsigned correct=0;
    for(unsigned i=0;i<N;i++) {
        if(p[2*N+i]==expected[i]) correct++;
        else fprintf(stderr,"[FAIL] i=%u got=%g expected=%g\n",i,p[2*N+i],expected[i]);
    }
    printf("[%s] %s VectorAdd: %u/%u correct\n",correct==N?"PASS":"FAIL",prop.deviceName,correct,N);
    vkDestroyFence(dev,fence,NULL); vkDestroyCommandPool(dev,cp,NULL);
    vkDestroyPipeline(dev,pipeline,NULL); vkDestroyShaderModule(dev,shader,NULL);
    vkDestroyDescriptorPool(dev,pool,NULL); vkDestroyPipelineLayout(dev,pl,NULL);
    vkDestroyDescriptorSetLayout(dev,sl,NULL); vkUnmapMemory(dev,mem);
    vkDestroyBuffer(dev,buffer,NULL); vkFreeMemory(dev,mem,NULL);
    vkDestroyDevice(dev,NULL); vkDestroyInstance(inst,NULL);
    return correct==N?0:1;
}
C
glslangValidator -V --target-env vulkan1.0 -o vecadd.spv vecadd.comp
spirv-val --target-env vulkan1.0 vecadd.spv
sha256sum vecadd.spv
gcc -std=c11 -O2 -g -Wall -Wextra -Werror vk_probe.c -lvulkan -o vk_probe
echo '========== HARDWARE COMPUTE =========='
status=0
for spec in 'NVIDIA 0x10de nvidia_icd.json' 'AMD 0x1002 radeon_icd.x86_64.json'; do
    read -r name vendor manifest <<< "$spec"
    echo "========== $name =========="
    icd="/usr/share/vulkan/icd.d/$manifest"
    if [[ ! -r "$icd" ]]; then echo "[FAIL] Missing $icd"; status=1; continue; fi
    if env -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE \
        VK_ICD_FILENAMES="$icd" timeout 30s ./vk_probe "$vendor" vecadd.spv; then
        echo "[PASS] $name hardware dispatch"
    else
        echo "[FAIL] $name hardware dispatch"; status=1
    fi
done
echo '========== UPSTREAM INTEGRITY =========='
git -C "$REPO" status --short
printf 'RUN_DIR=%s\n' "$OUT"
if (( status )); then echo '[FAIL] Not all hardware probes passed'; exit 1; fi
echo '========== PHASE P5-01 COMPLETE =========='