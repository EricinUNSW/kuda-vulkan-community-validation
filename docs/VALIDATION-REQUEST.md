# Request for independent validation: KUDA P5-26 multi-region D2D

This is an independent, AI-assisted experimental patchset against `MisaZhu/ewokos.projects` KUDA, pinned to `10ad462790b4ad101bee3f07a3b177040aaf855a`. It is not an official upstream branch and has not been endorsed or merged by the upstream maintainer.

The main proposal is an opt-in synchronous API, `kuda_vk_d2d_regions()`, which validates a vector of source/destination regions and can submit them in one Vulkan `vkCmdCopyBuffer` command. The existing scalar `kuMemcpyDtoD()` API remains unchanged; CPU copy remains the default.

The maintainer-provided report records migration-stage improvements on one NVIDIA and one AMD RADV test device, but the initial repository snapshot does not contain the raw P5-26 run logs. Independent reproduction is therefore particularly valuable.

Please report:

- GPU model and vendor/device ID;
- driver, Vulkan loader, OS, and compiler versions;
- whether Vulkan validation layers were enabled;
- the exact commands and environment variables;
- whether the baseline commit matched the pin;
- raw logs and CSV summaries, after removing personal paths and unrelated private data;
- any correctness, build, portability, or performance regressions.

The default focused tests are documented in `README.md`. For a full A/B/B/A benchmark, use `scripts/run-benchmark.sh`.
