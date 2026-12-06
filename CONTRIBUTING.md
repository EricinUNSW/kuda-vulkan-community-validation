# Contributing validation results

This repository is a community validation companion, not an official upstream branch. Reports that confirm or contradict the results are useful.

## Please include

1. GPU model and vendor/device ID (for example, from `vulkaninfo --summary`).
2. GPU driver and Vulkan loader versions.
3. OS/distribution and kernel version.
4. C compiler and version.
5. Whether `VK_LAYER_KHRONOS_validation` was enabled.
6. The exact command and environment variables used.
7. The relevant raw log files and generated CSV summaries.
8. Whether the upstream commit was exactly `10ad462790b4ad101bee3f07a3b177040aaf855a`.

## Privacy and reproducibility

Before attaching logs, remove personal usernames, home-directory paths, access tokens, serial numbers, and unrelated system information. Keep the actual compiler diagnostics, GPU identifiers, timings, and validation messages intact.

Do not replace the pinned upstream baseline with a newer `main` without recording the new commit and treating it as a separate comparison. Do not report only a speedup ratio: include the underlying times, sample count, spread, and whether the timing is migration-only or end-to-end.

## Suggested issue title

`Validation: <GPU model> / <driver> / P5-26 D2D regions`
