#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if grep -R -n -E '\$HOME/kuda-lab|/home/[^/]+/|/Users/[^/]+/|/usr/share/vulkan/icd\.d|p5-[0-9]+\.[A-Za-z0-9]+' \
    --exclude=check-portability.sh "$ROOT/scripts" "$ROOT/src" "$ROOT/tests"; then
    echo '[FAIL] machine-specific path or experiment-run directory found' >&2
    exit 1
fi
echo '[PASS] no personal home paths, fixed lab paths, or fixed Vulkan ICD paths in executable sources'
