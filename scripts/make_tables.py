"""Aggregate runs/**/metrics.json into mean +/- std tables over seeds.

validation.* holds best validation errors: use it to choose models.
results.* holds test errors, only for runs that were explicitly tested.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

RUN_KEY = ["pde", "name", "parameters"]
TEST_KEY = [*RUN_KEY, "split", "resolution", "lag", "start", "ood_time", "mode"]


def add(groups, key, seed, value, path):
    if seed in groups[key]:
        raise SystemExit(f"duplicate seed for {key}: {path}")
    groups[key][seed] = value


def write_table(groups, key_names, value_name, stem: Path) -> int:
    """Write stem.csv and stem.md; return how many rows have fewer than 3 seeds."""
    header = [*key_names, "n_seeds", f"mean_{value_name}", f"std_{value_name}"]
    rows = []
    for key, by_seed in sorted(groups.items(), key=lambda item: [str(k) for k in item[0]]):
        values = list(by_seed.values())
        std = statistics.stdev(values) if len(values) > 1 else float("nan")
        rows.append([*key, len(values), statistics.fmean(values), std])
    with open(f"{stem}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        cells = [*map(str, r[:-2]), f"{r[-2]:.4e}", f"{r[-1]:.1e}"]
        lines.append("| " + " | ".join(cells) + " |")
    Path(f"{stem}.md").write_text("\n".join(lines) + "\n")
    return sum(1 for r in rows if r[-3] < 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="results/tables")
    args = parser.parse_args()

    val, test = defaultdict(dict), defaultdict(dict)  # key -> {seed: value}
    for path in sorted(Path(args.runs).rglob("metrics.json")):
        m = json.loads(path.read_text())
        run = tuple(m[k] for k in RUN_KEY)
        add(val, run, m["seed"], m["best_val"], path)
        for row in m.get("test", []):
            add(test, run + tuple(row[k] for k in TEST_KEY[3:]), m["seed"], row["rel_l2"], path)
    if not val:
        raise SystemExit("no runs found")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, groups, keys in (("validation", val, RUN_KEY), ("results", test, TEST_KEY)):
        if groups:
            short = write_table(groups, keys, "rel_l2", out / name)
            print(f"{name}: {len(groups)} rows, {short} with fewer than 3 seeds")


if __name__ == "__main__":
    main()
