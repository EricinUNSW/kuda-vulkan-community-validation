# Contributing validation results

This repository is an independent community-validation companion, not an official upstream branch. Reports that confirm, contradict, or narrow the claims are useful. Critical review is explicitly welcome.

## Please include

1. GPU model and vendor/device ID (for example, from `vulkaninfo --summary`).
2. GPU driver and Vulkan loader versions.
3. OS/distribution and kernel version.
4. C compiler and version.
5. Whether `VK_LAYER_KHRONOS_validation` and synchronization validation were enabled.
6. The exact upstream commit. The P5 phase scripts generally pin `10ad462790b4ad101bee3f07a3b177040aaf855a`.
7. The exact command, environment variables, and script revision used.
8. Relevant raw logs, validation messages, and generated CSV summaries.
9. For performance comparisons, the raw per-sample times, sample count, spread, warm-up policy, and exact timing boundaries.
10. For P5-01–P5-10, identify the phase and whether you used the archived workstation script unchanged or adapted it for a clean environment.

## Review topics

- P5-01–P5-05: host build, Vulkan BSP integration, fixed shader ABI, device memory bounds, operator correctness, and validation-layer results.
- P5-05a/b: ASan/Vulkan Loader reproduction and whether the root cause is actually external to KUDA.
- P5-06–P5-08: command/descriptor resource ownership, reset/update ordering, and whether A/B measurements are statistically meaningful.
- P5-09: barrier scopes, queue submission semantics, resource lifetime, error handling, and behavior when a batch is interrupted.
- P5-10: memory-type selection, heap interpretation, host visibility/coherency, and the distinction between diagnostic output and allocator optimization.
- P5-26: region validation, copy bounds/overlap, error atomicity, synchronization, and online KV-growth benchmark methodology.

## Privacy and reproducibility

Before attaching logs, remove personal usernames, home-directory paths, access tokens, serial numbers, device UUIDs, and unrelated system information. Keep compiler diagnostics, GPU model/vendor/device IDs, driver versions, timings, validation messages, and relevant error context intact.

Do not replace the pinned upstream baseline with a newer `main` without recording the new commit and treating it as a separate comparison. Do not report only a speedup ratio: include underlying times, sample count, spread, and whether the timing is migration-only, dispatch-only, or end-to-end.

The P5-01–P5-10 scripts are archival and some depend on phase-specific directories under `$HOME/kuda-lab/build/`. See [the P5-01–P5-10 evidence matrix](docs/P5-01-10-EVIDENCE-MATRIX.md) before attempting reproduction.

## Suggested issue titles

- `P5-01–P5-10 review: <GPU model> / <driver> / <phase>`
- `P5-26 review: <GPU model> / <driver> / D2D regions`
