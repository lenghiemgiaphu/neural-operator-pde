"""Aggregate runs/**/metrics.json into mean +/- std tables over seeds."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--runs", default="runs")
parser.add_argument("--out", default="results/tables")
args = parser.parse_args()

groups = defaultdict(dict)  # key -> {seed: value}
for path in sorted(Path(args.runs).rglob("metrics.json")):
    m = json.loads(path.read_text())
    for row in m.get("test", []):
        key = (m["name"], m["parameters"], row["split"], row["resolution"],
               row["lag"], row["ood_time"], row["mode"])
        if m["seed"] in groups[key]:
            raise SystemExit(f"duplicate seed for {key}: {path}")
        groups[key][m["seed"]] = row["rel_l2"]
if not groups:
    raise SystemExit("no finished runs with test metrics")

header = ["name", "parameters", "split", "resolution", "lag", "ood_time", "mode",
          "n_seeds", "mean_rel_l2", "std_rel_l2"]
rows = []
for key, by_seed in sorted(groups.items()):
    values = list(by_seed.values())
    std = statistics.stdev(values) if len(values) > 1 else float("nan")
    rows.append([*key, len(values), statistics.fmean(values), std])

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
with open(out / "results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)
lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
for r in rows:
    cells = [*map(str, r[:-2]), f"{r[-2]:.4e}", f"{r[-1]:.1e}"]
    lines.append("| " + " | ".join(cells) + " |")
(out / "results.md").write_text("\n".join(lines) + "\n")
short = sum(1 for r in rows if r[7] < 3)
print(f"wrote {len(rows)} rows to {out}; {short} rows have fewer than 3 seeds")
