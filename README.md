# KUDA Linux Vulkan BSP — Community Validation Patchset

**Status:** experimental, independently maintained, seeking review and reproduction.

This repository contains an AI-assisted experimental Linux/Vulkan backend snapshot and a focused validation suite intended for review against the KUDA library in [`MisaZhu/ewokos.projects`](https://github.com/MisaZhu/ewokos.projects), pinned to upstream commit [`10ad462790b4ad101bee3f07a3b177040aaf855a`](https://github.com/MisaZhu/ewokos.projects/commit/10ad462790b4ad101bee3f07a3b177040aaf855a).

It is **not** an official fork, is not maintained by the upstream author, and has not been endorsed or integrated by the upstream project. No write access to the upstream repository was used or assumed. The intent is to publish a reviewable patch proposal, make the experiments easier to reproduce, and invite upstream maintainers and other GPU users to verify the results.

## What is included

The main contribution in this snapshot is the P5-26 synchronous multi-region D2D extension:

- `src/backend_gpu_d2d.c` — P5-25 backend baseline, pinned by SHA-256.
- `patches/p5-26-backend.patch` — P5-26 change from scalar Vulkan buffer copy submission to a vector of `VkBufferCopy` regions.
- `src/backend_regions.c` — final backend after applying that patch.
- `src/history/` — P5-16, P5-21B, P5-23, and P5-25 backend snapshots for provenance and diff review.
- `include/d2d_regions_api.h` — experimental opt-in API declaration.
- `tests/test_d2d_regions.c` — exact-copy, invalid-argument, bounds, overlap, no-side-effect-on-error, and legacy scalar API checks.
- `tests/test_d2d_edges.c` — scalar D2D alignment, overlap, bounds, and policy regression checks.
- `tests/test_online_regions.c` — online KV-growth test comparing scalar calls and multi-region copies.
- `scripts/build-and-test.sh` — fetches the pinned upstream KUDA core into a local build directory, builds it with the host compiler, then builds and runs the focused tests.
- `scripts/run-benchmark.sh` — repeatable two-round A/B/B/A benchmark runner; outputs raw logs and CSV summaries.

Supporting P5-21B/P5-23 test sources, shader source/SPIR-V, and historical patches are included for context. The P5-26 path remains the focus of the executable clean-room test runner; earlier P5-01–P5-10 experiments are archived separately as historical source-generation and validation scripts, not wired into that runner.

## Additional archive: P5-01–P5-10 Vulkan backend bring-up

The repository now also includes the earlier KUDA Vulkan backend work:

- [P5-01–P5-10 technical report](docs/P5-01-10-TECHNICAL-REVIEW.md)
- [Evidence and reproducibility matrix](docs/P5-01-10-EVIDENCE-MATRIX.md)
- [Sanitized P5-05 validation/sanitizer run excerpt](evidence/p5-01-10/P5-05-RUN-EXCERPT.md)
- [VUDA prior-art comparison](docs/P5-01-10-PRIOR-ART.md)
- [Archived phase scripts](experiments/)
- [Public request for adversarial review — Issue #2](https://github.com/EricinUNSW/kuda-vulkan-community-validation/issues/2)

The strongest P5-specific contributions are the KUDA backend-provider integration (P5-02), GPU-resident multi-operator execution (P5-03/P5-04), and experimental synchronous grouped submission (P5-09). The archive also preserves the validation and optimization experiments. It does **not** claim that P5-06–P5-10 produced proven speedups: the final logs/CSVs were not retained in the reviewed materials.

The P5-01–P5-10 scripts are historical experiment artifacts, not a fresh-clone reproduction suite. Several depend on workstation paths and previous phase output directories; P5-01 also references a host-build patch that is not included. These limitations are documented rather than hidden.

## Main technical idea

During online KV-cache capacity growth, a packed allocation can contain many independent regions that need to be copied from the old allocation to the new one. The earlier scalar path submits and waits for each region separately. P5-26 adds `kuda_vk_d2d_regions()` so the caller can validate a vector of regions up front and submit them in one Vulkan `vkCmdCopyBuffer` command with multiple `VkBufferCopy` entries.

The old `kuMemcpyDtoD()` API remains unchanged. The new API is experimental and synchronous. It requires exact allocation bases for distinct source and destination allocations, 4-byte-aligned offsets and lengths, nonzero lengths, disjoint destination ranges, and 1–256 regions. CPU copy remains the default; `KUDA_D2D_MODE=gpu` opts into a single Vulkan submit.

This is a submission-granularity optimization, not a new memory technology and not a claim that GPU D2D is always faster. The reported measurements show that the migration phase can improve substantially while end-to-end gains are smaller and workload-dependent.

## Upstream baseline and integration intent

- Upstream repository: <https://github.com/MisaZhu/ewokos.projects>
- KUDA subtree: `kuda/libs/kuda`
- Pinned baseline: `10ad462790b4ad101bee3f07a3b177040aaf855a`
- Proposed destination: the upstream KUDA Linux BSP / experimental backend area, subject to maintainer review.

The new symbols `kuda_vk_d2d_regions`, the `d2d_regions_api.h` declaration, and the P5-26 region-submit path are not present in the pinned upstream baseline. The backend is a cumulative P5-21B–P5-26 experimental snapshot; it should be reviewed as a whole rather than applying the P5-26 patch to upstream `main` directly.

## Build and test

The scripts do not rely on the original workstation's `$HOME/kuda-lab` tree, pre-created experiment directories, fixed temporary directory names, or NVIDIA/AMD ICD manifest paths. By default they create `.build/` inside this repository and fetch only the relevant upstream KUDA subtree at the pinned commit.

Requirements:

- Linux host with a C compiler, GNU `ar`, Git, Python 3, and Bash.
- Vulkan development headers and loader/library.
- A Vulkan-capable GPU and a working ICD for hardware tests.
- Optional: `pkg-config` and `VK_LAYER_KHRONOS_validation` for validation-layer checks.

On Debian/Ubuntu, the typical packages are `build-essential git python3 pkg-config libvulkan-dev vulkan-tools`; install the validation-layer package separately if you intend to set `KUDA_AUDIT_VALIDATION=1`.

Run the focused test matrix:

```bash
./scripts/check-portability.sh
./scripts/build-and-test.sh
```

The default online-growth run uses the three representative benchmark shapes with one sample each. For the broader 27-shape correctness matrix:

```bash
KUDA_ONLINE_CASES=all KUDA_ONLINE_SAMPLES=1 ./scripts/build-and-test.sh
```

To require a particular device-name substring:

```bash
KUDA_EXPECT_DEVICE='NVIDIA' ./scripts/build-and-test.sh
```

To select a particular Vulkan ICD, pass the path supplied by your own system; no vendor-specific path is assumed by the scripts:

```bash
VK_ICD_FILENAMES='/path/to/your/icd.json' ./scripts/build-and-test.sh
```

If the upstream checkout already exists at the exact pinned commit, it can be reused without being modified:

```bash
KUDA_UPSTREAM_DIR='/path/to/your/ewokos.projects' ./scripts/build-and-test.sh
```

The script refuses a different upstream commit rather than silently building against a moving target. It compiles the core from the upstream C sources using the source-selection rule in the upstream `kuda/libs/kuda/Makefile` (excluding the legacy Orin/GA10B files that the upstream Makefile itself filters out).

For repeatable benchmark runs:

```bash
KUDA_DEVICE_TAG=my-gpu \
KUDA_EXPECT_DEVICE='NVIDIA' \
KUDA_AUDIT_VALIDATION=1 \
./scripts/run-benchmark.sh
```

`KUDA_AUDIT_VALIDATION=1` is optional and requires the Vulkan validation layer and debug extensions to be installed. The benchmark runner uses two A/B/B/A rounds and seven samples per representative shape by default. Override with `KUDA_ONLINE_SAMPLES` if needed. Raw logs and CSV summaries are written under `.build/results/` and are intentionally not committed automatically.

## Reported results — not yet independently reproduced from this repository

The current report records P5-26 results on one NVIDIA GeForce RTX 4070 Laptop GPU and one AMD RADV device. The benchmark values are summarized in [`docs/P5-26-RESULTS.md`](docs/P5-26-RESULTS.md). They are transcribed from the maintainer-provided technical report; the original per-run P5-26 log bundle was not included in this initial public snapshot. Treat the figures as reported local results pending independent reproduction.

Important limits:

- The tests generate Q/K/V inputs on the CPU; this is not a complete autoregressive LLM inference benchmark.
- Migration timing includes allocation, initial clearing, D2D copies, freeing, and stale-pointer verification; it is not raw GPU-copy bandwidth.
- The measured hardware set is narrow. Results do not establish compatibility with every NVIDIA, AMD, Intel, or other GPU.
- The Vulkan BSP is synchronous and experimental; it is not a complete CUDA Driver API implementation or a production-ready backend.

## AI authorship and disclosure

See [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md). In brief: the implementation, test adaptations, build scripts, and documentation in this repository were generated or materially developed with ChatGPT (GPT-6) under the repository owner's direction. The repository owner supplied the project context and reports having run the experiments on local hardware. The initial snapshot has not been independently rebuilt or run by the packaging process in this environment.

## Contributing validation

Please open an issue with the GPU model, vendor/device ID, driver, OS, compiler version, validation-layer status, exact command, and sanitized logs. Do not upload logs containing personal home-directory paths, usernames, tokens, or other private data. See [`CONTRIBUTING.md`](CONTRIBUTING.md).
