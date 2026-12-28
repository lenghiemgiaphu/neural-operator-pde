"""Train every run of a sweep file for every seed. Safe to restart: finished runs are skipped.

With ``--workers N`` runs are independent processes with one CPU thread each. Runs start in
file order, so list the slowest first.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import yaml

from nopde.data.generate import generate_all
from nopde.train import train
from nopde.utils.config import load_config


def load_sweep(path: Path) -> list[dict]:
    """One full config per (run, seed)."""
    sweep = yaml.safe_load(path.read_text())
    names = [r["name"] for r in sweep["runs"]]
    if len(names) != len(set(names)):
        raise ValueError("run names in a sweep must be unique")
    return [load_config(path.parent / run["config"],
                        [*run.get("set", []), f"name={run['name']}", f"seed={seed}"])
            for run in sweep["runs"] for seed in sweep["seeds"]]


def run_one(cfg: dict, device: str, run_test: bool, single_thread: bool) -> str:
    if single_thread:
        torch.set_num_threads(1)
    run_dir = f"runs/{cfg['pde']}/{cfg['name']}/seed{cfg['seed']}"
    result = train(cfg, run_dir, device=device, run_test=run_test)
    return f"{run_dir}: best_val {result['best_val']:.4e}, {result['train_seconds'] / 60:.0f} min"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--test", action="store_true",
                        help="also score the test splits (only after model selection)")
    args = parser.parse_args()
    configs = load_sweep(Path(args.sweep))
    for cfg in configs:
        generate_all(cfg, workers=args.workers)
    failed = 0
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        jobs = {pool.submit(run_one, cfg, args.device, args.test, args.workers > 1): cfg
                for cfg in configs}
        for job in as_completed(jobs):
            try:
                print("DONE", job.result(), flush=True)
            except Exception as exc:  # one diverged run must not stop the others
                failed += 1
                cfg = jobs[job]
                print(f"FAILED {cfg['name']} seed {cfg['seed']}: {exc!r}", flush=True)
    if failed:
        raise SystemExit(f"{failed} of {len(configs)} runs failed")


if __name__ == "__main__":
    main()
