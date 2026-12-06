# Patch history

The files in this directory preserve selected historical diffs from the local P5 development sequence:

- `p5-21b-integration.patch`: extends the P5-16 autopolicy backend with the trusted Attention/KV shader registry and updates the shader registry header.
- `p5-23-backend.patch`: adds aligned subregion/packed-allocation handling for the trusted Attention kernels.
- `p5-26-backend.patch`: converts scalar D2D submission into multi-region submission and adds the experimental API implementation.

The matching intermediate source snapshots are retained under `src/history/`. These patches are provenance and review aids; the portable build script compiles the final P5-26 backend snapshot, not the entire historical chain. The P5-26 patch applies to `src/backend_gpu_d2d.c`, the bundled P5-25 base, and produces the content in `src/backend_regions.c`.
