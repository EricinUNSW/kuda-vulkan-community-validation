#!/usr/bin/env python3
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv, re, sys

if len(sys.argv) != 3:
    raise SystemExit(f"usage: {sys.argv[0]} RESULTS_DIR DEVICE_TAG")
results_dir = Path(sys.argv[1])
tag = sys.argv[2]
pat = re.compile(r"([A-Za-z0-9_]+)=([^ ]+)")
shapes = ((1, 16, 9), (4, 64, 65), (8, 128, 127))
routes = ("cpu_calls", "gpu_calls", "cpu_regions", "gpu_regions")
records = defaultdict(list)
for path in sorted(results_dir.glob(f"{tag}-r*-p*-*.log")):
    route = path.stem.split("-", 4)[-1]
    if route not in routes:
        continue
    rows = [dict(pat.findall(line)) for line in path.read_text(errors="replace").splitlines()
            if line.startswith("KUDA_ONLINE_RESULT ")]
    if len(rows) != 3:
        raise SystemExit(f"{path}: expected 3 KUDA_ONLINE_RESULT rows, got {len(rows)}")
    seen = set()
    for row in rows:
        shape = tuple(int(row[k]) for k in ("heads", "dim", "tokens"))
        if shape not in shapes or shape in seen:
            raise SystemExit(f"{path}: unexpected/duplicate shape {shape}")
        seen.add(shape)
        if row.get("policy") != "online_grow" or row.get("cache_ok") != "1" or row.get("guard_ok") != "1":
            raise SystemExit(f"{path}: failed correctness markers: {row}")
        if float(row["max_abs_error"]) > 2e-4:
            raise SystemExit(f"{path}: numeric error exceeds 2e-4: {row}")
        records[(route, shape)].append(row)

summary = []
for route in routes:
    for shape in shapes:
        runs = records[(route, shape)]
        if len(runs) != 4:
            raise SystemExit(f"{route} {shape}: expected four A/B/B/A samples, got {len(runs)}")
        migration = [float(x["migration_p50_us"]) for x in runs]
        total = [float(x["total_p50_us"]) for x in runs]
        p95 = [float(x["total_p95_us"]) for x in runs]
        summary.append({
            "device_tag": tag, "route": route, "heads": shape[0], "dim": shape[1], "tokens": shape[2],
            "runs": 4, "samples_per_run": runs[0]["samples"],
            "growth_events": runs[0]["grows"],
            "migration_p50_us": f"{median(migration):.3f}",
            "total_p50_us": f"{median(total):.3f}",
            "total_p95_us": f"{median(p95):.3f}",
            "migration_spread_pct": f"{100*(max(migration)-min(migration))/median(migration):.1f}",
            "total_spread_pct": f"{100*(max(total)-min(total))/median(total):.1f}",
            "max_abs_error": f"{max(float(x['max_abs_error']) for x in runs):.9g}",
        })

summary_path = results_dir / f"{tag}-d2d-regions-summary.csv"
with summary_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader(); writer.writerows(summary)

comparison = []
for shape in shapes:
    by_route = {route: next(x for x in summary if x["route"] == route and
                            (x["heads"], x["dim"], x["tokens"]) == shape) for route in routes}
    calls = by_route["gpu_calls"]; regions = by_route["gpu_regions"]
    comparison.append({
        "device_tag": tag, "heads": shape[0], "dim": shape[1], "tokens": shape[2],
        "gpu_calls_migration_us": calls["migration_p50_us"],
        "gpu_regions_migration_us": regions["migration_p50_us"],
        "migration_speedup_calls_over_regions_x": f"{float(calls['migration_p50_us'])/float(regions['migration_p50_us']):.3f}",
        "gpu_calls_total_us": calls["total_p50_us"],
        "gpu_regions_total_us": regions["total_p50_us"],
        "total_speedup_calls_over_regions_x": f"{float(calls['total_p50_us'])/float(regions['total_p50_us']):.3f}",
        "gpu_regions_spread_pct": regions["total_spread_pct"],
    })
comparison_path = results_dir / f"{tag}-d2d-regions-comparison.csv"
with comparison_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(comparison[0]))
    writer.writeheader(); writer.writerows(comparison)
print(f"[PASS] wrote {summary_path} and {comparison_path}")
