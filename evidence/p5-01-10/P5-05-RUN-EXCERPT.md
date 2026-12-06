# P5-05 / P5-05a / P5-05b retained run-output excerpt (sanitized)

This is a curated excerpt from the locally retained terminal outputs. It is not a replacement for the complete per-test log bundle. User home-directory paths have been omitted.

## P5-05: CPU regression and release-mode GPU validation

CPU-side checks reported:

```text
[PASS] Device initialization
Device name: EwokOS KUDA sim (CPU)
[PASS] Context creation
[PASS] Device memory allocation
[PASS] Host-to-device copy
[PASS] Module and function loading
[PASS] Kernel launch and synchronization
[PASS] VectorAdd: 257/257 correct
[PASS] Resource cleanup
========== ALL SMOKE TESTS PASSED ==========
[PASS] cpu-sanitize-smoke
TOTAL CHECKS PASSED: 131
[PASS] cpu-sanitize-api_regression
```

The Vulkan release-mode tests reported successful hardware dispatch and correctness on the following two devices:

- NVIDIA GeForce RTX 4070 Laptop GPU — vendor 0x10DE, device 0x2860.
- AMD RADV integrated GPU, reported as AMD Unknown (RADV RAPHAEL_MENDOCINO) — vendor 0x1002, device 0x164E.

The reported release-mode tests were:

- `test_vulkan`: fixed-ABI VectorAdd and buffer guard checks.
- `test_chain`: GEMM → ReLU multi-dispatch chain.
- `test_transformer`: RMSNorm/RoPE/SiLU/Softmax operator chain and numerical reference checks.
- `test_isolation`: context isolation, copy bounds, offsets and stale-address checks.

The retained summary reported zero Vulkan validation errors and warnings for each of those four release-mode test categories on both devices:

```text
AMD-validation-test_chain.log: errors=0 warnings=0
AMD-validation-test_isolation.log: errors=0 warnings=0
AMD-validation-test_transformer.log: errors=0 warnings=0
AMD-validation-test_vulkan.log: errors=0 warnings=0
NVIDIA-validation-test_chain.log: errors=0 warnings=0
NVIDIA-validation-test_isolation.log: errors=0 warnings=0
NVIDIA-validation-test_transformer.log: errors=0 warnings=0
NVIDIA-validation-test_vulkan.log: errors=0 warnings=0
```

The Transformer numerical checks reported maximum absolute errors in the approximate (10^{-8}) to (10^{-7}) range for the tested shapes/operators. These are correctness checks for this small fixed-ABI test set, not evidence of production model accuracy.

## P5-05 synchronous launch baseline

The run reported the following P50 CPU-observed synchronous launch latencies (100 measured samples after warm-up):

| Device | Elements | P50 | P95 |
|---|---:|---:|---:|
| NVIDIA RTX 4070 Laptop | 1 | 524.788 μs | 546.159 μs |
| NVIDIA RTX 4070 Laptop | 4,099 | 525.974 μs | 548.533 μs |
| NVIDIA RTX 4070 Laptop | 262,144 | 699.320 μs | 727.816 μs |
| AMD RADV integrated | 1 | 144.851 μs | 194.718 μs |
| AMD RADV integrated | 4,099 | 146.039 μs | 207.778 μs |
| AMD RADV integrated | 262,144 | 203.028 μs | 231.523 μs |

These measurements are end-to-end synchronous launch-path latency as observed by the host. They include submission and waiting costs; they are not isolated GPU shader execution times.

## Sanitizer failures are disclosed, not hidden

The P5-05 run did **not** pass its Vulkan GPU tests under ASan. The CPU sanitizer smoke and API regression checks passed, but the GPU sanitizer variants returned nonzero. P5-05a then ran an independent Vulkan Loader minimum reproducer: Release execution passed, while ASan execution reproduced a heap-use-after-free in the Vulkan loader's `vkCreateInstance` initialization path for both the NVIDIA and AMD ICDs. P5-05b repeated the investigation with a privately built loader; Release minimum-reproducer runs passed, but ASan still did not pass.

Therefore:

- the release-mode Vulkan validation/correctness tests are reported as passing on the two tested devices;
- the GPU ASan path is **not** reported as passing;
- the Loader/driver initialization investigation narrowed the fault location but did not provide a complete sanitizer-clean resolution;
- reviewers should inspect the full scripts and challenge whether the fault is truly external to KUDA.

## Provenance and limitations

This excerpt is derived from the P5-05, P5-05a and P5-05b terminal-output materials supplied with the project. It is a curated summary, not an independently reproduced run. The full original per-test logs were not included in this public archive, and the original workstation paths have intentionally been omitted.