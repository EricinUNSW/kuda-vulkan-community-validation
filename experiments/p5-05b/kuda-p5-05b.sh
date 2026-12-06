#!/usr/bin/env bash
# Restore the KUDA sanitizer audit with an isolated upstream Vulkan Loader.
set -euo pipefail
LAB="$HOME/kuda-lab"
AUDIT="$LAB/build/p5-05.nGiYgU"
MRE="$LAB/build/p5-05a.kn8Zwo"
TAG=v1.3.279
[[ -x "$MRE/loader_mre_asan" && -x "$MRE/loader_mre_release" && -x "$AUDIT/sanitize/test_vulkan" ]] || { echo 'Missing previous audit artifacts'; exit 1; }
OUT=$(mktemp -d "$LAB/build/p5-05b.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
printf 'RUN_DIR=%s\nAUDIT=%s\nLOADER_TAG=%s\n' "$OUT" "$AUDIT" "$TAG"
# This deliberately does not install or replace the system loader.
DEP="$OUT/deps"
mkdir -p "$DEP"
for tool in git cmake gcc g++; do command -v "$tool"; done
printf '========== PINNED UPSTREAM SOURCES ==========\n'
git clone --depth 1 --branch "$TAG" https://github.com/KhronosGroup/Vulkan-Headers.git "$DEP/headers"
git clone --depth 1 --branch "$TAG" https://github.com/KhronosGroup/Vulkan-Loader.git "$DEP/loader"
for p in headers loader; do printf '%s ' "$p"; git -C "$DEP/$p" rev-parse HEAD; done
printf '========== PRIVATE HEADERS ==========\n'
cmake -S "$DEP/headers" -B "$DEP/headers-build" -DCMAKE_INSTALL_PREFIX="$DEP/headers-install"
cmake --build "$DEP/headers-build" --parallel 4
cmake --install "$DEP/headers-build"
printf '========== PRIVATE LOADER (COMPUTE ONLY) ==========\n'
cmake -S "$DEP/loader" -B "$DEP/loader-build" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DVULKAN_HEADERS_INSTALL_DIR="$DEP/headers-install" \
    -DCMAKE_INSTALL_PREFIX="$DEP/loader-install" \
    -DBUILD_TESTS=OFF -DBUILD_WERROR=OFF \
    -DBUILD_WSI_XCB_SUPPORT=OFF -DBUILD_WSI_XLIB_SUPPORT=OFF \
    -DBUILD_WSI_WAYLAND_SUPPORT=OFF -DBUILD_WSI_DIRECTFB_SUPPORT=OFF
cmake --build "$DEP/loader-build" --parallel 8
cmake --install "$DEP/loader-build"
LIB=$(find "$DEP/loader-install" -name libvulkan.so.1 -print -quit)
[[ -n "$LIB" && -e "$LIB" ]] || { echo '[FAIL] private loader not found'; exit 1; }
LIBDIR=$(dirname "$LIB")
printf 'PRIVATE_LOADER=%s\n' "$(readlink -f "$LIB")"
sha256sum "$(readlink -f "$LIB")"
clean=(env -u KUDA_AUDIT_VALIDATION -u KUDA_BACKEND -u VK_INSTANCE_LAYERS -u VK_LAYER_PATH -u VK_ADD_LAYER_PATH -u VK_LAYER_SETTINGS_PATH -u VK_LOADER_LAYERS_ENABLE -u VK_LOADER_LAYERS_DISABLE -u VK_LOADER_LAYERS_ALLOW -u VK_DRIVER_FILES -u VK_ADD_DRIVER_FILES -u VK_ICD_FILENAMES -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE -u VK_LOADER_DEBUG -u LD_PRELOAD "LD_LIBRARY_PATH=$LIBDIR")
asan=(ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1)
printf '========== LINK VERIFICATION ==========\n'
for binary in "$MRE/loader_mre_asan" "$AUDIT/sanitize/test_vulkan" "$AUDIT/sanitize/test_chain" "$AUDIT/sanitize/test_transformer" "$AUDIT/sanitize/test_isolation"; do
    line=$("${clean[@]}" ldd "$binary" | grep 'libvulkan.so.1 =>')
    printf '%s: %s\n' "${binary##*/}" "$line"
    [[ "$line" == *"$LIBDIR/libvulkan.so.1"* ]] || { echo '[FAIL] private loader was not selected'; exit 1; }
done
run() {
    local label=$1; shift
    local rc=0
    timeout 120s "$@" > "$OUT/$label.log" 2>&1 || rc=$?
    if ((rc == 0)) && ! grep -Eq 'ERROR: (AddressSanitizer|LeakSanitizer)|runtime error:|AddressSanitizer:DEADLYSIGNAL' "$OUT/$label.log"; then
        printf '[PASS] %s\n' "$label"
        grep -E 'DEVICE |\[PASS\]|\[Vulkan BSP\]' "$OUT/$label.log" || true
        return 0
    fi
    printf '[FAIL] %s rc=%s (log: %s/%s.log)\n' "$label" "$rc" "$OUT" "$label"
    sed -n '1,48p' "$OUT/$label.log"
    return 1
}
status=0
for spec in 'NVIDIA nvidia_icd.json 0x10de' 'AMD radeon_icd.x86_64.json 0x1002'; do
    read -r label manifest vendor <<< "$spec"
    icd="/usr/share/vulkan/icd.d/$manifest"
    [[ -r "$icd" ]] || { echo "[FAIL] missing $icd"; status=1; continue; }
    isolated=("${clean[@]}" "VK_ICD_FILENAMES=$icd")
    echo "========== $label PRIVATE LOADER MRE =========="
    if ! run "$label-release" "${isolated[@]}" "$MRE/loader_mre_release" || ! grep -Fq "vendor=$vendor" "$OUT/$label-release.log"; then
        echo '[BLOCKED] release MRE failed or wrong device'; status=1; continue
    fi
    selected=()
    if run "$label-asan" "${isolated[@]}" "${asan[@]}" "$MRE/loader_mre_asan" && grep -Fq "vendor=$vendor" "$OUT/$label-asan.log"; then
        selected=("${isolated[@]}")
    elif run "$label-noimplicit-asan" "${isolated[@]}" 'VK_LOADER_LAYERS_DISABLE=~implicit~' "${asan[@]}" "$MRE/loader_mre_asan" && grep -Fq "vendor=$vendor" "$OUT/$label-noimplicit-asan.log"; then
        selected=("${isolated[@]}" 'VK_LOADER_LAYERS_DISABLE=~implicit~')
        echo '[NOTE] implicit layers disabled only for this process; no sanitizer suppression'
    fi
    if ((${#selected[@]}==0)); then echo "[BLOCKED] $label MRE did not pass"; status=1; continue; fi
    echo "========== $label KUDA FULL SANITIZER RETEST =========="
    for t in test_vulkan test_chain test_transformer test_isolation; do
        args=("$label"); [[ $t != test_vulkan ]] || args+=(vecadd.spv)
        if ! (cd "$AUDIT"; run "$label-kuda-$t" "${selected[@]}" "${asan[@]}" KUDA_BACKEND=vulkan "./sanitize/$t" "${args[@]}"); then status=1; fi
        if ! grep -Fq "vendor=$vendor" "$OUT/$label-kuda-$t.log"; then echo '[FAIL] expected GPU marker missing'; status=1; fi
    done
done
printf '========== SYSTEM LOADER (UNCHANGED) ==========\n'
readlink -f /lib/x86_64-linux-gnu/libvulkan.so.1
dpkg-query -W libvulkan1
printf 'RUN_DIR=%s\n' "$OUT"
if ((status)); then echo '========== P5-05B REVIEW REQUIRED =========='; exit 1; fi
echo '========== P5-05B PRIVATE LOADER SANITIZER RETEST PASSED =========='