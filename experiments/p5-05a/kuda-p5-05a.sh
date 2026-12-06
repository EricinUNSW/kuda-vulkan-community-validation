#!/usr/bin/env bash
# Isolate Vulkan Loader ASan failure; preserve all existing artifacts.
set -euo pipefail
LAB="$HOME/kuda-lab"
PREV="${1:-$LAB/build/p5-05.nGiYgU}"
[[ -d "$PREV/sanitize" && -f "$PREV/backend_audit.c" ]] || { echo "Missing P5-05 directory: $PREV"; exit 1; }
OUT=$(mktemp -d "$LAB/build/p5-05a.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\nAUDIT_SOURCE=%s\n' "$OUT" "$PREV"
cd "$OUT"
echo '========== LOADER AND COMPILER =========='
dpkg-query -W libvulkan1 libvulkan-dev vulkan-validationlayers || true
readlink -f /lib/x86_64-linux-gnu/libvulkan.so.1
gcc --version | head -n 1
ldd "$PREV/sanitize/test_vulkan"
echo '========== ORIGINAL PROBE =========='
sed -n '54,100p' "$PREV/backend_audit.c"
cat > loader_mre.c <<'C'
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    VkApplicationInfo app = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName="KUDA experimental BSP",.apiVersion=VK_API_VERSION_1_0};
    VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance instance=VK_NULL_HANDLE;
    fputs("[MRE] before vkCreateInstance\n",stderr);
    VkResult r=vkCreateInstance(&ci,NULL,&instance);
    if(r!=VK_SUCCESS){fprintf(stderr,"[MRE] vkCreateInstance: %d\n",(int)r);return 2;}
    fputs("[MRE] instance created\n",stderr);
    uint32_t count=0;
    r=vkEnumeratePhysicalDevices(instance,&count,NULL);
    if(r!=VK_SUCCESS||!count){vkDestroyInstance(instance,NULL);return 3;}
    VkPhysicalDevice *devices=calloc(count,sizeof(*devices));
    if(!devices){vkDestroyInstance(instance,NULL);return 4;}
    r=vkEnumeratePhysicalDevices(instance,&count,devices);
    if(r==VK_SUCCESS)for(uint32_t i=0;i<count;i++){
        VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(devices[i],&p);
        printf("DEVICE vendor=0x%04x device=0x%04x type=%d %s\n",p.vendorID,p.deviceID,p.deviceType,p.deviceName);
    }
    free(devices);vkDestroyInstance(instance,NULL);
    if(r!=VK_SUCCESS)return 5;
    puts("[PASS] standalone Vulkan Loader MRE");return 0;
}
C
gcc -std=c11 -Wall -Wextra -Werror -O2 loader_mre.c -lvulkan -o loader_mre_release
gcc -std=c11 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -fno-pie -no-pie loader_mre.c -lvulkan -o loader_mre_asan
# Old loaders do not support VK_LOADER_LAYERS_DISABLE. Discover manifest-specific disable switches.
python3 - <<'PY' > implicit-disable.txt
import json, os, re, sys
from pathlib import Path
home=Path.home()
roots={Path('/etc'),Path('/usr/local/etc'),Path('/usr/share'),Path('/usr/local/share'),home/'.config',home/'.local/share'}
for var,default in [('XDG_CONFIG_DIRS','/etc/xdg'),('XDG_DATA_DIRS','/usr/local/share:/usr/share'),('XDG_CONFIG_HOME',str(home/'.config')),('XDG_DATA_HOME',str(home/'.local/share'))]:
    roots.update(Path(x) for x in os.environ.get(var,default).split(':') if x)
settings={}
for root in sorted(roots):
    for p in sorted((root/'vulkan/implicit_layer.d').glob('*.json')):
        try: data=json.loads(p.read_text())
        except (OSError,ValueError) as e: print(f'[MANIFEST ERROR] {p}: {e}',file=sys.stderr);continue
        for layer in [data.get('layer',{}),*data.get('layers',[])]:
            if not isinstance(layer,dict) or not layer: continue
            print(f'[IMPLICIT] {p}: {layer.get("name")} disable={layer.get("disable_environment")}',file=sys.stderr)
            for key,value in layer.get('disable_environment',{}).items():
                if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',key) and isinstance(value,str) and '\n' not in value:
                    if key in settings and settings[key]!=value: raise SystemExit('Conflicting implicit layer switches: '+key)
                    settings[key]=value
for key,value in sorted(settings.items()): print(f'{key}={value}')
PY
mapfile -t disable < implicit-disable.txt
printf 'Implicit layer disable switches:\n'; cat implicit-disable.txt
clean=(env -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u VK_INSTANCE_LAYERS -u VK_LAYER_ENABLES -u VK_LAYER_DISABLES -u VK_LAYER_SETTINGS_PATH -u VK_LOADER_LAYERS_ENABLE -u VK_LOADER_LAYERS_DISABLE -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE -u VK_ICD_FILENAMES -u VK_LOADER_DEBUG)
asan=(ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1)
run() {
    local label=$1; shift
    local rc=0
    timeout 90s "$@" > "$OUT/$label.log" 2>&1 || rc=$?
    if ((rc==0)) && ! grep -Eq 'ERROR: (AddressSanitizer|LeakSanitizer)|runtime error:|AddressSanitizer:DEADLYSIGNAL' "$OUT/$label.log"; then
        echo "[PASS] $label"; grep -E 'DEVICE |\[PASS\]|\[Vulkan BSP\]' "$OUT/$label.log" || true; return 0
    fi
    echo "[FAIL] $label rc=$rc (full log: $OUT/$label.log)"
    sed -n '1,32p' "$OUT/$label.log"
    return 1
}
echo '========== STANDALONE MRE MATRIX =========='
run auto-release "${clean[@]}" ./loader_mre_release || true
run auto-asan "${clean[@]}" "${asan[@]}" ./loader_mre_asan || true
run auto-noimplicit-asan "${clean[@]}" "${disable[@]}" "${asan[@]}" ./loader_mre_asan || true
status=0
for spec in 'NVIDIA NVIDIA nvidia_icd.json 0x10de' 'AMD AMD radeon_icd.x86_64.json 0x1002'; do
    read -r label needle manifest vendor <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    [[ -r "$icd" ]] || { echo "Missing $icd";status=1;continue; }
    isolated=("${clean[@]}" "VK_ICD_FILENAMES=$icd")
    run "$label-release" "${isolated[@]}" ./loader_mre_release || true
    selected=()
    if run "$label-asan" "${isolated[@]}" "${asan[@]}" ./loader_mre_asan && grep -Fq "vendor=$vendor" "$OUT/$label-asan.log"; then
        selected=("${isolated[@]}")
    fi
    if run "$label-noimplicit-asan" "${isolated[@]}" "${disable[@]}" "${asan[@]}" ./loader_mre_asan && grep -Fq "vendor=$vendor" "$OUT/$label-noimplicit-asan.log"; then
        if ((${#selected[@]}==0)); then selected=("${isolated[@]}" "${disable[@]}"); fi
    fi
    if ((${#selected[@]}==0));then
        echo "[BLOCKED] $label: standalone sanitized Vulkan instance did not pass; KUDA retest deferred";status=1;continue
    fi
    echo "========== $label KUDA SANITIZER RETEST =========="
    for t in test_vulkan test_chain test_transformer test_isolation; do
        args=("$needle"); [[ $t != test_vulkan ]] || args+=(vecadd.spv)
        if ! (cd "$PREV"; run "$label-kuda-$t" "${selected[@]}" "${asan[@]}" KUDA_BACKEND=vulkan "./sanitize/$t" "${args[@]}"); then status=1;fi
        if ! grep -Fq "vendor=$vendor" "$OUT/$label-kuda-$t.log";then echo '[FAIL] expected GPU marker missing';status=1;fi
    done
done
echo '========== SUMMARY =========='
for f in "$OUT"/*.log; do
    [[ $f != "$OUT/run.log" ]] || continue
    printf '%s: ' "${f##*/}"
    grep -m1 -E 'ERROR: (AddressSanitizer|LeakSanitizer)|runtime error:|AddressSanitizer:DEADLYSIGNAL|\[PASS\] standalone Vulkan Loader MRE|\[PASS\] KUDA Vulkan fixed-ABI regression|\[PASS\] Multi-module GEMM/ReLU chain|\[PASS\] Transformer operator chain|\[PASS\] Context isolation' "$f" || true
done
printf 'RUN_DIR=%s\n' "$OUT"
if ((status));then echo '========== P5-05A REVIEW REQUIRED ==========';exit 1;fi
echo '========== P5-05A KUDA SANITIZER RETEST PASSED =========='