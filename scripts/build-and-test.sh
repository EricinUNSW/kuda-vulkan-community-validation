#!/usr/bin/env bash
# Build the pinned upstream KUDA core, compile the experimental Vulkan BSP,
# then run portable D2D and online-KV tests. No machine-specific paths.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_SHA="10ad462790b4ad101bee3f07a3b177040aaf855a"
UPSTREAM_URL="https://github.com/MisaZhu/ewokos.projects.git"
BUILD_DIR="${KUDA_BUILD_DIR:-$ROOT/.build}"
DEPS_DIR="$BUILD_DIR/deps"
UPSTREAM_DIR="${KUDA_UPSTREAM_DIR:-$DEPS_DIR/ewokos.projects}"
CC="${CC:-cc}"
AR="${AR:-ar}"

for tool in git "$CC" "$AR" python3; do
    command -v "$tool" >/dev/null 2>&1 || { echo "[STOP] missing prerequisite: $tool" >&2; exit 2; }
done
mkdir -p "$BUILD_DIR" "$DEPS_DIR" "$BUILD_DIR/core-objects" "$BUILD_DIR/results"

if [[ ! -d "$UPSTREAM_DIR/.git" ]]; then
    if [[ -n "${KUDA_UPSTREAM_DIR:-}" ]]; then
        echo "[STOP] KUDA_UPSTREAM_DIR is not a Git checkout: $UPSTREAM_DIR" >&2
        exit 2
    fi
    echo "[INFO] fetching upstream KUDA baseline $BASE_SHA"
    git clone --filter=blob:none --no-checkout --sparse "$UPSTREAM_URL" "$UPSTREAM_DIR"
    git -C "$UPSTREAM_DIR" sparse-checkout set LICENSE kuda/libs/kuda
    git -C "$UPSTREAM_DIR" fetch --depth 1 origin "$BASE_SHA"
    git -C "$UPSTREAM_DIR" checkout --detach FETCH_HEAD
fi
ACTUAL_SHA="$(git -C "$UPSTREAM_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_SHA" != "$BASE_SHA" ]]; then
    echo "[STOP] upstream baseline mismatch: expected $BASE_SHA, got $ACTUAL_SHA" >&2
    echo "       Use a separate checkout at the pinned commit; this script will not rewrite an existing checkout." >&2
    exit 2
fi

KUDA_DIR="$UPSTREAM_DIR/kuda/libs/kuda"
SRC_DIR="$KUDA_DIR/src"
INC_DIR="$KUDA_DIR/include"
for required in "$SRC_DIR/internal.h" "$SRC_DIR/api.c" "$INC_DIR/kuda.h" "$UPSTREAM_DIR/LICENSE"; do
    [[ -r "$required" ]] || { echo "[STOP] missing upstream input: $required" >&2; exit 2; }
done

# Match upstream's own Makefile source selection: the legacy Orin/GA10B
# backend files are intentionally excluded from the split core library.
rm -f "$BUILD_DIR/core-objects"/*.o "$BUILD_DIR/libkuda.a"
count=0
while IFS= read -r -d '' source; do
    base="$(basename "$source")"
    case "$base" in backend_ga10b.c|backend_orin.c|ga10b.c) continue ;; esac
    object="$BUILD_DIR/core-objects/${base%.c}.o"
    "$CC" -std=gnu11 -O2 -Wall -Wextra \
        -I"$INC_DIR" -I"$SRC_DIR" \
        -c "$source" -o "$object"
    count=$((count+1))
done < <(find "$SRC_DIR" -maxdepth 1 -type f -name '*.c' -print0 | sort -z)
[[ "$count" -gt 0 ]] || { echo '[STOP] no upstream core sources selected' >&2; exit 2; }
"$AR" rcs "$BUILD_DIR/libkuda.a" "$BUILD_DIR"/core-objects/*.o

echo "[PASS] built upstream KUDA core from $count C translation units"

if [[ -n "${VULKAN_CFLAGS:-}" ]]; then
    read -r -a VULKAN_CFLAGS_ARRAY <<< "$VULKAN_CFLAGS"
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists vulkan; then
    read -r -a VULKAN_CFLAGS_ARRAY <<< "$(pkg-config --cflags vulkan)"
else
    VULKAN_CFLAGS_ARRAY=()
fi
if [[ -n "${VULKAN_LIBS:-}" ]]; then
    read -r -a VULKAN_LIBS_ARRAY <<< "$VULKAN_LIBS"
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists vulkan; then
    read -r -a VULKAN_LIBS_ARRAY <<< "$(pkg-config --libs vulkan)"
else
    VULKAN_LIBS_ARRAY=(-lvulkan)
fi

COMMON_FLAGS=(-std=gnu11 -O2 -Wall -Wextra -Werror -I"$INC_DIR" -I"$SRC_DIR" -I"$ROOT/include" "${VULKAN_CFLAGS_ARRAY[@]}")
"$CC" "${COMMON_FLAGS[@]}" -c "$ROOT/src/backend_regions.c" -o "$BUILD_DIR/backend_regions.o"

for test_name in test_d2d_regions test_d2d_edges test_online_regions; do
    "$CC" "${COMMON_FLAGS[@]}" "$ROOT/tests/$test_name.c" \
        "$BUILD_DIR/backend_regions.o" "$BUILD_DIR/libkuda.a" \
        "${VULKAN_LIBS_ARRAY[@]}" -lm -o "$BUILD_DIR/$test_name"
done
cp "$ROOT/shaders/kv_append.spv" "$ROOT/shaders/attention_shared.spv" "$BUILD_DIR/"
echo '[PASS] experimental BSP and focused tests compile/link with -Werror'

if [[ "${KUDA_BUILD_ONLY:-0}" == 1 || "${KUDA_RUN_TESTS:-1}" == 0 ]]; then
    echo "[INFO] build-only mode; artifacts are in $BUILD_DIR"
    exit 0
fi

run_env() {
    local mode="$1"; shift
    local args=(env
        -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u KUDA_DESCRIPTOR_MODE
        -u KUDA_MEMORY_MODE -u KUDA_READBACK_MODE -u KUDA_D2D_MODE
        -u KUDA_D2D_TRACE -u KUDA_GROW_COPY -u KUDA_ONLINE_CASES
        -u KUDA_ONLINE_SAMPLES -u KUDA_EXPECT_DEVICE
        KUDA_BACKEND=vulkan KUDA_MEMORY_MODE=auto KUDA_READBACK_MODE=auto
        KUDA_D2D_MODE="$mode" KUDA_D2D_TRACE=1)
    [[ "${KUDA_AUDIT_VALIDATION:-0}" != 1 ]] || args+=(KUDA_AUDIT_VALIDATION=1)
    [[ -z "${KUDA_EXPECT_DEVICE:-}" ]] || args+=(KUDA_EXPECT_DEVICE="$KUDA_EXPECT_DEVICE")
    "${args[@]}" "$@"
}

cd "$BUILD_DIR"
for mode in cpu gpu; do
    for test_name in test_d2d_regions test_d2d_edges; do
        log="$BUILD_DIR/results/${mode}-${test_name}.log"
        echo "[RUN] $mode $test_name"
        if run_env "$mode" "./$test_name" >"$log" 2>&1; then
            cat "$log"
        else
            cat "$log" >&2
            echo "[FAIL] $mode $test_name (see $log)" >&2
            exit 1
        fi
    done
done

ONLINE_CASES="${KUDA_ONLINE_CASES:-bench}"
ONLINE_SAMPLES="${KUDA_ONLINE_SAMPLES:-1}"
for route in cpu_calls gpu_calls cpu_regions gpu_regions; do
    mode="${route%%_*}"
    style="${route#*_}"
    log="$BUILD_DIR/results/${route}-online-grow.log"
    echo "[RUN] $route online_grow cases=$ONLINE_CASES samples=$ONLINE_SAMPLES"
    if run_env "$mode" env KUDA_GROW_COPY="$style" \
        KUDA_ONLINE_CASES="$ONLINE_CASES" KUDA_ONLINE_SAMPLES="$ONLINE_SAMPLES" \
        ./test_online_regions online_grow >"$log" 2>&1; then
        cat "$log"
    else
        cat "$log" >&2
        echo "[FAIL] $route online_grow (see $log)" >&2
        exit 1
    fi
done

echo "[PASS] focused P5-26 validation complete; logs: $BUILD_DIR/results"
