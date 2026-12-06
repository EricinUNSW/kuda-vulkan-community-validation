# Portability audit

The original local experiment scripts are useful provenance but are not suitable for direct publication unchanged. They refer to workstation-specific state, including:

- `$HOME/kuda-lab`;
- fixed run directories such as `build/p5-21b.DTeHSg`, `build/p5-25.LlPPdZ`, and `build/p5-05.nGiYgU`;
- fixed Vulkan ICD manifest paths under `/usr/share/vulkan/icd.d/`;
- artifacts produced by earlier local stages that were not part of the script's own inputs.

Those original scripts are deliberately not included as runnable entry points.

The published scripts instead:

- derive the repository root from the script's own location;
- use a repository-local `.build/` directory by default;
- allow `KUDA_BUILD_DIR` and `KUDA_UPSTREAM_DIR` overrides;
- fetch the exact upstream commit into a separate sparse checkout when no checkout is supplied;
- verify the commit before compiling;
- compile the upstream KUDA core using the source selection in its own Makefile;
- use the Vulkan loader/ICD discovery configured by the tester, without hard-coded NVIDIA/AMD manifest locations;
- allow optional `KUDA_EXPECT_DEVICE` matching instead of requiring the labels `NVIDIA` or `AMD`;
- write logs to `.build/results/`, which is git-ignored.

The initial public package intentionally excludes original workstation logs because they contain personal path and username information. New logs should be generated on the tester's own machine and sanitized before sharing.

Run `scripts/check-portability.sh` to check executable sources for common personal-path and fixed-ICD patterns. This check is a guardrail, not a proof that the software runs on every Linux distribution or GPU.
