# P5-26 reported results

These values are transcribed from the maintainer-provided KUDA P5-10–P5-26 technical report. The raw P5-26 per-run logs and generated CSV files were not attached to the initial public repository snapshot. They are therefore presented as **reported local results**, not as results independently reproduced by this repository packaging process.

## End-to-end online-growth time

| Device | Heads × Dim × Tokens | GPU Calls | GPU Regions | Reported improvement |
|---|---:|---:|---:|---:|
| NVIDIA | 1 × 16 × 9 | 976 μs | 762 μs | 1.28× |
| NVIDIA | 4 × 64 × 65 | 10.60 ms | 6.75 ms | 1.57× |
| NVIDIA | 8 × 128 × 127 | 41.07 ms | 27.29 ms | 1.51× |
| AMD | 1 × 16 × 9 | 1.065 ms | 734 μs | 1.45× |
| AMD | 4 × 64 × 65 | 15.14 ms | 10.29 ms | 1.47× |
| AMD | 8 × 128 × 127 | 88.46 ms | 78.06 ms | 1.13× |

## Migration-stage time

| Device | Heads × Dim × Tokens | GPU Calls | GPU Regions | Reported improvement |
|---|---:|---:|---:|---:|
| NVIDIA | 1 × 16 × 9 | 412 μs | 218 μs | 1.89× |
| NVIDIA | 4 × 64 × 65 | 4.55 ms | 1.17 ms | 3.88× |
| NVIDIA | 8 × 128 × 127 | 11.41 ms | 1.99 ms | 5.74× |
| AMD | 1 × 16 × 9 | 412 μs | 118 μs | 3.49× |
| AMD | 4 × 64 × 65 | 5.84 ms | 867 μs | 6.74× |
| AMD | 8 × 128 × 127 | 12.28 ms | 1.83 ms | 6.70× |

## Interpretation and limits

For eight heads, one growth event involves 48 copy regions. Across four growth events, the report compares 192 scalar GPU submissions with four batched submissions. The primary effect is reducing overly fine submission/wait granularity, not increasing raw memory bandwidth.

The migration-stage timings include allocation, initial clearing, D2D copies, freeing, and stale-pointer verification. They are not pure GPU-copy timings. The online Q/K/V inputs are CPU-generated; this is not a complete autoregressive LLM inference benchmark. The largest AMD case has only about 1.13× end-to-end improvement despite a much larger migration-stage improvement, illustrating how other costs dilute the gain.

The report identifies one NVIDIA GeForce RTX 4070 Laptop GPU and one AMD RADV device. The AMD log label was `AMD Unknown (RADV RAPHAEL_MENDOCINO)`; it should not be generalized to all AMD discrete GPUs. No broad cross-architecture compatibility claim is made.

The community benchmark runner in `scripts/run-benchmark.sh` is intended to regenerate comparable measurements and produce raw logs and CSVs for review.
