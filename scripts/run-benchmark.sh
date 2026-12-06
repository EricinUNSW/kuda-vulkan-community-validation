#!/usr/bin/env bash
# Two-round A/B/B/A benchmark for CPU/GPU scalar calls and CPU/GPU regions.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${KUDA_BUILD_DIR:-$ROOT/.build}"
TAG="${KUDA_DEVICE_TAG:-gpu}"
TAG="$(printf '%s' "$TAG" | tr -cs 'A-Za-z0-9_-' '_')"

KUDA_BUILD_ONLY=1 "$ROOT/scripts/build-and-test.sh"
mkdir -p "$BUILD_DIR/results"
cd "$BUILD_DIR"

run_env() {
    local mode="$1" style="$2"; shift 2
    local args=(env
        -u KUDA_BACKEND -u KUDA_AUDIT_VALIDATION -u KUDA_DESCRIPTOR_MODE
        -u KUDA_MEMORY_MODE -u KUDA_READBACK_MODE -u KUDA_D2D_MODE
        -u KUDA_D2D_TRACE -u KUDA_GROW_COPY -u KUDA_ONLINE_CASES
        -u KUDA_ONLINE_SAMPLES -u KUDA_EXPECT_DEVICE
        KUDA_BACKEND=vulkan KUDA_MEMORY_MODE=auto KUDA_READBACK_MODE=auto
        KUDA_D2D_MODE="$mode" KUDA_D2D_TRACE=1 KUDA_GROW_COPY="$style"
        KUDA_ONLINE_CASES=bench KUDA_ONLINE_SAMPLES="${KUDA_ONLINE_SAMPLES:-7}")
    [[ "${KUDA_AUDIT_VALIDATION:-0}" != 1 ]] || args+=(KUDA_AUDIT_VALIDATION=1)
    [[ -z "${KUDA_EXPECT_DEVICE:-}" ]] || args+=(KUDA_EXPECT_DEVICE="$KUDA_EXPECT_DEVICE")
    "${args[@]}" "$@"
}

round1=(cpu_calls gpu_calls cpu_regions gpu_regions gpu_regions cpu_regions gpu_calls cpu_calls)
round2=(gpu_regions cpu_regions gpu_calls cpu_calls cpu_calls gpu_calls cpu_regions gpu_regions)
for round in 1 2; do
    if [[ "$round" == 1 ]]; then order=("${round1[@]}"); else order=("${round2[@]}"); fi
    step=0
    for route in "${order[@]}"; do
        step=$((step+1))
        mode="${route%%_*}"; style="${route#*_}"
        log="$BUILD_DIR/results/${TAG}-r${round}-p${step}-${route}.log"
        echo "[BENCH] device_tag=$TAG round=$round pass=$step route=$route"
        if command -v timeout >/dev/null 2>&1; then
            if run_env "$mode" "$style" timeout "${KUDA_BENCH_TIMEOUT:-900}s" \
                ./test_online_regions online_grow >"$log" 2>&1; then cat "$log"; else cat "$log" >&2; exit 1; fi
        else
            if run_env "$mode" "$style" ./test_online_regions online_grow >"$log" 2>&1; then cat "$log"; else cat "$log" >&2; exit 1; fi
        fi
    done
done
python3 "$ROOT/scripts/summarize-benchmark.py" "$BUILD_DIR/results" "$TAG"
echo "[PASS] benchmark logs and CSV are in $BUILD_DIR/results"
