#!/usr/bin/env bash
# Audit the verified M2 build without modifying upstream or previous artifacts.
set -euo pipefail
LAB="$HOME/kuda-lab"
REPO="$LAB/upstream-projects"
SRC="$REPO/kuda/libs/kuda"
PREV="${1:-$LAB/build/p5-04.z27DJj}"
BASE=10ad462790b4ad101bee3f07a3b177040aaf855a
[[ $(git -C "$REPO" rev-parse HEAD) == "$BASE" ]]
[[ -z $(git -C "$REPO" status --porcelain) ]]
for f in backend_vulkan.c shader_images.h test_vulkan.c test_chain.c test_transformer.c vecadd.spv gemm.spv relu.spv rmsnorm.spv softmax.spv silu.spv rope.spv; do
    [[ -f "$PREV/$f" ]] || { echo "Missing $PREV/$f"; exit 1; }
done
OUT=$(mktemp -d "$LAB/build/p5-05.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\nM2_SOURCE=%s\n' "$OUT" "$PREV"
cd "$OUT"
for f in backend_vulkan.c shader_images.h test_vulkan.c test_chain.c test_transformer.c vecadd.spv gemm.spv relu.spv rmsnorm.spv softmax.spv silu.spv rope.spv; do cp "$PREV/$f" .; done
cp "$LAB/host-port/tests/"{smoke,api_regression}.c .
sha256sum backend_vulkan.c *.spv
printf '\n========== VALIDATION LAYER =========\n'
if ! dpkg-query -W -f='${Status}\n' vulkan-validationlayers 2>/dev/null | grep -qx 'install ok installed'; then
    echo 'Missing validation layer. Run: sudo apt install --no-install-recommends vulkan-validationlayers'; exit 1
fi
# Instrument a separate copy, explicitly enabling core and synchronization validation.
python3 - <<'PY'
from pathlib import Path
s=Path('backend_vulkan.c').read_text()
def replace(old,new):
    global s
    assert s.count(old)==1, old
    s=s.replace(old,new,1)
replace('static VkInstance instance;', '''static VkInstance instance;
static VkDebugUtilsMessengerEXT audit_messenger;
static VKAPI_ATTR VkBool32 VKAPI_CALL audit_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
    (void)type; (void)user;
    fprintf(stderr,"[VVL %s] %s\\n",
        severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "ERROR" : "WARN",
        data->pMessage);
    return VK_FALSE;
}''')
replace('static void finish_instance(void) { if(instance) vkDestroyInstance(instance,NULL); instance=VK_NULL_HANDLE; }', '''static void finish_instance(void) {
    if(instance && audit_messenger) {
        PFN_vkDestroyDebugUtilsMessengerEXT destroy = (PFN_vkDestroyDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance,"vkDestroyDebugUtilsMessengerEXT");
        if(destroy) destroy(instance,audit_messenger,NULL);
        audit_messenger=VK_NULL_HANDLE;
    }
    if(instance) vkDestroyInstance(instance,NULL);
    instance=VK_NULL_HANDLE;
}''')
replace('    if(vkCreateInstance(&ci,NULL,&instance)!=VK_SUCCESS) return 0;', '''    const char *layer="VK_LAYER_KHRONOS_validation";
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
    if(vr!=VK_SUCCESS) {fprintf(stderr,"[AUDIT] vkCreateInstance failed: %d\\n",(int)vr);return 0;}
    if(ci.enabledLayerCount) {
        PFN_vkCreateDebugUtilsMessengerEXT create=(PFN_vkCreateDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance,"vkCreateDebugUtilsMessengerEXT");
        if(!create || create(instance,&debug,NULL,&audit_messenger)!=VK_SUCCESS) {
            fprintf(stderr,"[AUDIT] debug messenger failed\\n");finish_instance();return 0;
        }
        puts("[AUDIT] validation layer and synchronization validation requested successfully");
    }''')
Path('backend_audit.c').write_text(s)
PY
cat > test_isolation.c <<'C'
#include <kuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define EXPECT(call,want) do{CUresult rc=(call);if(rc!=(want)){fprintf(stderr,"FAIL line %d: %s got=%d want=%d\n",__LINE__,#call,rc,(want));exit(1);}checks++;}while(0)
#define OK(call) EXPECT(call,KUDA_SUCCESS)
#define NEED(x) do{if(!(x)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);exit(1);}checks++;}while(0)
static unsigned checks;
int main(int argc,char **argv){
    NEED(argc==2);CUdevice dev;CUcontext a,b;CUdeviceptr p,q,r;CUmodule mod;CUfunction f;char name[256];
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));
    NEED(!strncmp(name,"KUDA Vulkan: ",13)&&strstr(name,argv[1]));
    OK(kuCtxCreate(&a,0,dev));OK(kuMemAlloc(&p,64));OK(kuMemAlloc(&q,64));OK(kuMemAlloc(&r,64));
    uint8_t src[64],out[64];for(unsigned i=0;i<64;i++)src[i]=(uint8_t)i;
    OK(kuMemcpyHtoD(p,src,64));OK(kuMemsetD8(q,0,64));OK(kuMemcpyDtoD(q+4,p+8,16));
    OK(kuMemcpyDtoH(out,q,64));for(unsigned i=0;i<64;i++)NEED(out[i]==(i>=4&&i<20?src[i+4]:0));
    OK(kuMemcpyDtoD(p+4,p,32));OK(kuMemcpyDtoH(out,p,64));for(unsigned i=0;i<32;i++)NEED(out[i+4]==src[i]);
    EXPECT(kuMemcpyHtoD(p+63,src,2),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyDtoH(out,p+63,2),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyDtoD(q,p+63,2),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemsetD32(p+1,0,1),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemsetD32(p,0,SIZE_MAX/4+1),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree(p+4),KUDA_ERROR_INVALID_VALUE);
    OK(kuModuleLoad(&mod,"vecadd.spv"));OK(kuModuleGetFunction(&f,mod,"vec_add"));
    unsigned n=4;void *args[]={&p,&q,&r,&n};
    OK(kuCtxCreate(&b,0,dev));CUdeviceptr other;OK(kuMemAlloc(&other,64));
    EXPECT(kuMemcpyHtoD(p,src,4),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree(p),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(f,1,1,1,64,1,1,0,NULL,args,NULL),KUDA_ERROR_INVALID_CONTEXT);
    OK(kuCtxSetCurrent(a));EXPECT(kuMemcpyDtoH(out,other,4),KUDA_ERROR_INVALID_VALUE);
    CUdeviceptr offset=p+4;void *offsetargs[]={&offset,&q,&r,&n};
    EXPECT(kuLaunchKernel(f,1,1,1,64,1,1,0,NULL,offsetargs,NULL),KUDA_ERROR_NOT_SUPPORTED);
    void *aliasargs[]={&p,&q,&p,&n};
    EXPECT(kuLaunchKernel(f,1,1,1,64,1,1,0,NULL,aliasargs,NULL),KUDA_ERROR_NOT_SUPPORTED);
    OK(kuMemFree(p));EXPECT(kuMemcpyDtoH(out,p,4),KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree(p),KUDA_ERROR_INVALID_VALUE);
    OK(kuCtxDestroy(a));OK(kuCtxSetCurrent(b));EXPECT(kuMemcpyDtoH(out,q,4),KUDA_ERROR_INVALID_VALUE);
    OK(kuCtxDestroy(b));
    printf("[PASS] Context isolation, copy bounds, offsets, stale addresses: %u checks\n",checks);return 0;
}
C
cat > bench_dispatch.c <<'C'
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#define OK(x) do{CUresult rc=(x);if(rc!=KUDA_SUCCESS){fprintf(stderr,"FAIL %s: %d\n",#x,rc);exit(1);}}while(0)
static double now(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))exit(1);return t.tv_sec*1e6+t.tv_nsec/1e3;}
static int cmp(const void *a,const void *b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
int main(int argc,char **argv){
    if(argc!=2)return 1;CUdevice dev;CUcontext ctx;CUmodule mod;CUfunction f;char name[256];
    OK(kuInit(0));OK(kuDeviceGet(&dev,0));OK(kuDeviceGetName(name,sizeof(name),dev));
    if(strncmp(name,"KUDA Vulkan: ",13)||!strstr(name,argv[1]))return 1;
    OK(kuCtxCreate(&ctx,0,dev));OK(kuModuleLoad(&mod,"vecadd.spv"));OK(kuModuleGetFunction(&f,mod,"vec_add"));
    const unsigned sizes[]={1,4099,262144};
    for(unsigned j=0;j<3;j++){
        unsigned n=sizes[j];size_t bytes=(size_t)n*4;CUdeviceptr a,b,c;
        OK(kuMemAlloc(&a,bytes));OK(kuMemAlloc(&b,bytes));OK(kuMemAlloc(&c,bytes));OK(kuMemsetD8(a,0,bytes));OK(kuMemsetD8(b,0,bytes));
        void *args[]={&a,&b,&c,&n};unsigned grid=(n+63)/64;double samples[100];
        for(unsigned i=0;i<110;i++){double t=now();OK(kuLaunchKernel(f,grid,1,1,64,1,1,0,NULL,args,NULL));double dt=now()-t;if(i>=10)samples[i-10]=dt;}
        qsort(samples,100,sizeof(double),cmp);float check=1;OK(kuMemcpyDtoH(&check,c+bytes-4,4));if(check!=0)return 1;
        printf("BENCH n=%u samples=100 p50_us=%.3f p95_us=%.3f min_us=%.3f\n",n,(samples[49]+samples[50])/2,samples[94],samples[0]);
        OK(kuMemFree(a));OK(kuMemFree(b));OK(kuMemFree(c));
    }OK(kuCtxDestroy(ctx));return 0;
}
C
# Fix benchmark formatting so -Werror does not warn about misleading indentation.
sed -i 's/if(argc!=2)return 1;CUdevice/if(argc!=2)return 1;\n    CUdevice/' bench_dispatch.c
printf '\n========== BUILD AUDIT BINARIES ==========\n'
for mode in release sanitize; do
    mkdir "$mode"
    flags=(-std=gnu11 -g -Wall -Wextra -I"$SRC/include" -I"$SRC/src")
    links=()
    if [[ $mode == sanitize ]]; then
        flags+=(-O1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -fno-pie)
        links+=(-fsanitize=address,undefined -no-pie)
    else flags+=(-O2); fi
    objects=()
    for name in api backend_sim bsp_default cubin fatbin launch mem module occupancy qmd stream; do
        gcc "${flags[@]}" -c "$SRC/src/$name.c" -o "$mode/$name.o"
        objects+=("$mode/$name.o")
    done
    ar rcs "$mode/libkuda.a" "${objects[@]}"
    gcc "${flags[@]}" -Werror -c backend_audit.c -o "$mode/backend.o"
    for name in smoke api_regression test_vulkan test_chain test_transformer test_isolation bench_dispatch; do
        gcc "${flags[@]}" -Werror "$name.c" "$mode/backend.o" "$mode/libkuda.a" "${links[@]}" -lvulkan -lm -o "$mode/$name"
    done
done
printf '\n========== EXECUTE AUDIT =========\n'
status=0
# Run each independent test even if another fails. Keep driver diagnostics intact.
run() {
    local label=$1;shift
    local log="$OUT/$label.log"
    if "$@" > "$log" 2>&1; then
        cat "$log"
        if grep -Eq '\[VVL ERROR\]|Validation Error:|SYNC-HAZARD|ERROR: (AddressSanitizer|LeakSanitizer)|runtime error:' "$log"; then
            echo "[FAIL] $label diagnostics";status=1
        else echo "[PASS] $label";fi
    else cat "$log";echo "[FAIL] $label exit status nonzero";status=1;fi
}
clean_env=(env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u VK_INSTANCE_LAYERS -u VK_LAYER_ENABLES -u VK_LAYER_DISABLES -u VK_LAYER_SETTINGS_PATH -u VK_LOADER_LAYERS_ENABLE -u VK_LOADER_LAYERS_DISABLE -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE)
for t in smoke api_regression; do
    run "cpu-sanitize-$t" "${clean_env[@]}" ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 timeout 90s "./sanitize/$t"
done
for spec in 'NVIDIA NVIDIA nvidia_icd.json 0x10de' 'AMD AMD radeon_icd.x86_64.json 0x1002'; do
    read -r label needle manifest vendor <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    [[ -r "$icd" ]] || { echo "Missing $icd";status=1;continue; }
    gpu_env=("${clean_env[@]}" KUDA_BACKEND=vulkan VK_ICD_FILENAMES="$icd")
    for t in test_vulkan test_chain test_transformer test_isolation; do
        args=("$needle");[[ $t != test_vulkan ]] || args+=(vecadd.spv)
        run "$label-validation-$t" "${gpu_env[@]}" KUDA_AUDIT_VALIDATION=1 timeout 90s "./release/$t" "${args[@]}"
        grep -Fq 'validation layer and synchronization validation requested successfully' "$OUT/$label-validation-$t.log" && grep -Fq "vendor=$vendor" "$OUT/$label-validation-$t.log" || { echo "[FAIL] validation/device marker missing";status=1; }
        run "$label-sanitize-$t" "${gpu_env[@]}" ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 timeout 90s "./sanitize/$t" "${args[@]}"
        grep -Fq "vendor=$vendor" "$OUT/$label-sanitize-$t.log" || { echo '[FAIL] device marker missing';status=1; }
    done
    echo "========== $label SYNCHRONOUS LAUNCH BENCHMARK (no validation/sanitizer) =========="
    run "$label-bench" "${gpu_env[@]}" timeout 90s ./release/bench_dispatch "$needle"
done
printf '\n========== CUDA CONDA DISCOVERY (read only) ==========\n'
conda_bin=${CONDA_EXE:-}
if [[ ! -x $conda_bin ]]; then conda_bin=$(type -P conda || true);fi
if [[ ! -x $conda_bin ]]; then
    for p in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda" "$HOME/mambaforge/bin/conda" /opt/conda/bin/conda;do
        if [[ -x $p ]];then conda_bin=$p;break;fi
    done
fi
if [[ -x $conda_bin ]] && "$conda_bin" env list --json > conda-envs.json; then
    python3 - <<'PY'
import json,subprocess
from pathlib import Path
for raw in json.loads(Path('conda-envs.json').read_text()).get('envs',[]):
    p=Path(raw);print('ENV:',p)
    nvcc=p/'bin/nvcc'
    if nvcc.is_file():
        print('NVCC:',nvcc,flush=True)
        try: subprocess.run([str(nvcc),'--version'],timeout=15,check=False)
        except (OSError,subprocess.TimeoutExpired) as e: print('NVCC probe:',e)
    for h in [p/'include/cuda.h',*p.glob('targets/*/include/cuda.h')]:
        if h.is_file():print('HEADER:',h)
    for lib in [p/'lib/libcudart.so',*p.glob('targets/*/lib/libcudart.so')]:
        if lib.exists():print('RUNTIME:',lib)
PY
else echo '[INFO] Conda executable not discovered; no CUDA installation or environment change attempted.';fi
printf '\n========== SUMMARY =========\n'
for f in *-validation-*.log;do printf '%s: errors=%s warnings=%s\n' "$f" "$(grep -c '\[VVL ERROR\]' "$f" || true)" "$(grep -c '\[VVL WARN\]' "$f" || true)";done
printf 'RUN_DIR=%s\n' "$OUT"
git -C "$REPO" status --short
[[ -z $(git -C "$REPO" status --porcelain) ]] || status=1
if ((status));then echo '========== P5-05 REVIEW REQUIRED ==========';exit 1;fi
echo '========== PHASE P5-05 COMPLETE =========='