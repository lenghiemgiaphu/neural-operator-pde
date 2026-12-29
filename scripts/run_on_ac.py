"""Train sweeps only while a Windows laptop is on AC power. Run from the project root:

    python scripts/run_on_ac.py --sweep configs/a.yaml configs/b.yaml --workers 7

Runs start in file order, one CPU thread each; finished runs are skipped, partial ones resume.
On battery nothing new starts and running runs stop right after their next checkpoint; they
resume when AC returns. A run that dies without a Python error was killed from outside:
nothing is restarted, the others stop at their next checkpoint, and the exit code is 2.
Do not start two copies with the same sweep: they would write to the same run folders.
"""
import argparse
import ctypes
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

PAUSED, FAILED = 75, 3  # exit codes of a worker


class PowerStatus(ctypes.Structure):
    """SYSTEM_POWER_STATUS of the Windows API."""
    _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]


def on_ac() -> bool:
    """True on mains power. NOPDE_FAKE_AC names a file whose existence means AC (for testing)."""
    if os.environ.get("NOPDE_FAKE_AC"):
        return Path(os.environ["NOPDE_FAKE_AC"]).exists()
    status = PowerStatus()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    return status.ac == 1


class MemoryStatus(ctypes.Structure):
    """MEMORYSTATUSEX of the Windows API."""
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in
        ("total_phys", "avail_phys", "total_commit", "avail_commit", "total_virtual",
         "avail_virtual", "avail_extended")]


def free_commit_gb() -> float:
    """Memory that programs can still reserve. Without a pagefile it runs out before RAM does."""
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.avail_commit / 2**30


def run_dir(cfg: dict) -> str:
    return f"runs/{cfg['pde']}/{cfg['name']}/seed{cfg['seed']}"


def finished(cfg: dict) -> bool:
    path = Path(run_dir(cfg)) / "metrics.json"
    return path.exists() and json.loads(path.read_text())["epochs_done"] == cfg["train"]["epochs"]


class PauseRun(Exception):
    pass


def work(cfg: dict, stop) -> None:
    """Train one run; leave right after a checkpoint if AC is lost or ``stop`` is set."""
    import torch

    import nopde.train as nopde_train

    torch.set_num_threads(1)
    write = nopde_train._atomic_write

    def write_then_check(path, fn):
        write(path, fn)
        if path.name == "last.pt" and (stop.is_set() or not on_ac()):
            raise PauseRun

    nopde_train._atomic_write = write_then_check
    try:
        result = nopde_train.train(cfg, run_dir(cfg), device="cpu")
        print(f"DONE {run_dir(cfg)}: best_val {result['best_val']:.4e}, "
              f"{result['train_seconds'] / 60:.0f} min", flush=True)
    except PauseRun:
        sys.exit(PAUSED)
    except Exception:
        traceback.print_exc()
        sys.exit(FAILED)


def say(message: str) -> None:
    print(time.strftime("%m-%d %H:%M:%S"), message, flush=True)


def main() -> None:
    from run_sweep import load_sweep

    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--poll", type=float, default=10, help="seconds between checks")
    parser.add_argument("--min-free-gb", type=float, default=0,
                        help="start a run only while this much memory can still be reserved")
    args = parser.parse_args()

    todo = [c for path in args.sweep for c in load_sweep(Path(path)) if not finished(c)]
    running, stop = {}, mp.Event()
    failed, killed, was_ac = 0, False, None
    say(f"SUPERVISOR pid {os.getpid()} in {Path.cwd()}: {len(todo)} runs to do")
    while running or (todo and not killed):
        ac = on_ac()
        if ac != was_ac:
            say(f"POWER {'AC' if ac else 'battery'}")
            was_ac = ac
        for proc in [p for p in running if p.exitcode is not None]:
            cfg = running.pop(proc)
            if proc.exitcode == PAUSED:
                say(f"PAUSED {run_dir(cfg)}")
                todo.insert(0, cfg)
            elif proc.exitcode == FAILED:
                say(f"FAILED {run_dir(cfg)}")
                failed += 1
            elif proc.exitcode != 0:
                say(f"KILLED {run_dir(cfg)} exit {proc.exitcode}")
                killed = True
                stop.set()
        # One start per poll: each run briefly needs several GB while it loads its data.
        if (ac and not killed and todo and len(running) < args.workers
                and free_commit_gb() >= args.min_free_gb):
            cfg = todo.pop(0)
            proc = mp.Process(target=work, args=(cfg, stop))
            proc.start()
            running[proc] = cfg
            say(f"START {run_dir(cfg)} pid {proc.pid}")
        time.sleep(args.poll)
    say(f"END killed={killed} failed={failed} left={len(todo)}")
    sys.exit(2 if killed else 1 if failed else 0)


if __name__ == "__main__":
    main()
