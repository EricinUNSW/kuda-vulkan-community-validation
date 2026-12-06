# Source provenance and content hashes

The final backend snapshot is reproducible from the P5-25 base and the bundled P5-26 unified diff. The patch is applied to the base file in place; the resulting source is named `backend_regions.c` in this repository.

| Artifact | SHA-256 | Meaning |
|---|---|---|
| `src/backend_gpu_d2d.c` | `735e564a71380050b903ad728a3aea7f173e67a3a5ead8566dce7cbcccf47173` | P5-25 base backend |
| `patches/p5-26-backend.patch` | `dc100ec7d7baa46dbbef35678d232b8d2613fbf5b948052adbc67616a04e04ba` | P5-26 backend diff |
| `src/backend_regions.c` | `96de1f6c820e3c9281b58f6c9f92916623d25e9bd837ea1feff44f2903442723` | generated P5-26 backend; matches the P5-26 script's pinned expected hash |
| `tests/test_online_kv.c` | `005c06cbff130274791ef2a5d3805bcbf5dcec5b6c008056b8f7b74a662ea819` | P5-24 online-growth test before P5-26 adaptation |

The published API header corrects the original comment that implied offsets must be nonzero. The implementation accepts zero offsets; it requires 4-byte alignment and a nonzero byte count. The published focused tests also remove the requirement that a device name contain the literal string `NVIDIA` or `AMD`; an optional expected-device substring can be supplied through `KUDA_EXPECT_DEVICE`.
