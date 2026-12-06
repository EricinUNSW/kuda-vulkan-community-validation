# Upstream baseline and scope

Target repository: <https://github.com/MisaZhu/ewokos.projects>

Target subtree: `kuda/libs/kuda`

Pinned commit: `10ad462790b4ad101bee3f07a3b177040aaf855a`

The pin is deliberate. The experiment scripts originally refused to run if the local upstream checkout moved away from this commit or had local modifications. The portable scripts retain the exact-commit check and build from a separate checkout by default.

The pinned KUDA subtree already contains the KUDA Driver-API-style core, CPU simulator, and existing Orin/GA10B-related code. The parent repository also has a separate Vulkan implementation. This contribution should therefore be described narrowly: it is an experimental Linux Vulkan BSP integration and an incremental multi-region D2D/KV-growth optimization, not the invention of Vulkan GPU compute or of Attention.

The P5-26 API and implementation are not present in the pinned upstream source tree. The new function is opt-in and does not replace `kuMemcpyDtoD()`.

No commits, branches, issues, or pull requests have been created in the upstream repository by this project.
