"""Apply the criteria fixed in docs/decisions.md to the finished indicator tables.

    python scripts/verdicts.py --split test_shift

Only reads results/indicator/<split>_{main,ratio,width,failure}.md, so it cannot change a number.
Writes results/indicator/<split>_verdicts.md. All numbers are compared as printed there.
"""
import argparse
import re
from pathlib import Path

MODELS = ("fno", "unet", "cnn")
WIDE = "trial_fno_w32_m12_lr3e-3"  # best validation error in configs/trial_ns_width.yaml


def numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+", text)]


def section(text: str, start: str) -> str:
    """The part of a table file from the heading ``start`` to the next ``## `` heading."""
    return text.split(f"\n## {start}", 1)[1].split("\n## ", 1)[0]


def first_rows(text: str) -> dict[str, list[float]]:
    """Numbers of the first row of each main model: the summary table comes first."""
    return {m: numbers(re.search(rf"^\| {m} \|(.*)$", text, re.M).group(1)) for m in MODELS}


def verdicts(main: str, ratio: str, width: str, failure: str) -> list[tuple[str, str, str, bool]]:
    """(claim, criterion, numbers, met) for every claim."""
    b = first_rows(section(main, "burgers"))  # bad, 5 AUROCs, difference low/high, gain, low/high
    f = first_rows(section(failure, "navier_stokes"))  # D, rho, low, high, roughness, gap, low, high
    h2 = {k: numbers(re.search(rf"^{k}: .*Spearman (.*?\])", ratio, re.M).group(1))
          for k in ("all", "burgers only", "navier_stokes only")}
    rows = [numbers(line.split("|", 3)[3]) for line in width.splitlines()
            if re.match(r"\| fno \| \d", line)]
    wide = numbers(re.search(rf"^\| {WIDE} \| 0 \|(.*)$", width, re.M).group(1))
    r, rho = [row[1] for row in rows], [row[2] for row in rows]
    f4 = {p: numbers(re.search(rf"^\| {p} \|(.*?)\]", section(failure, "What goes"), re.M).group(1))
          for p in ("burgers", "navier_stokes")}

    def per_model(form):
        return "; ".join(f"{m}: {form(m)}" for m in MODELS)

    return [
        ("H1 (Burgers)", "AUROC of D >= 0.95 for each model, and lower end of the interval of "
         "(AUROC D - AUROC ensemble spread) > -0.02",
         per_model(lambda m: f"{b[m][1]:.3f}, difference [{b[m][6]:.3f}, {b[m][7]:.3f}]"),
         all(b[m][1] >= 0.95 and b[m][6] > -0.02 for m in MODELS)),
        ("H2", "Spearman of validation r and within-condition rho has an interval below 0, also "
         "inside Burgers alone",
         "; ".join(f"{k}: {v[0]:.2f} [{v[1]:.3f}, {v[2]:.3f}]" for k, v in h2.items()),
         h2["all"][2] < 0 and h2["burgers only"][2] < 0),
        ("H3 (Navier-Stokes)", "best wide FNO has a smaller validation r and a larger "
         "within-condition rho than fno seed 0, and both lie outside the range of the fno seeds "
         "(the rule applied on dev_shift)",
         f"r: wide {wide[1]:.3f}, seed 0 {r[0]:.3f}, seeds {min(r):.3f} to {max(r):.3f}; "
         f"rho: wide {wide[2]:.3f}, seed 0 {rho[0]:.3f}, seeds {min(rho):.3f} to {max(rho):.3f}",
         wide[1] < min(r) and wide[2] > max(rho)),
        ("H4 (Burgers)", "rejecting the 20 % largest D gives at least 80 % of the drop of the "
         "oracle, for each model",
         per_model(lambda m: f"{b[m][8]:.2f} [{b[m][9]:.3f}, {b[m][10]:.3f}]"),
         all(b[m][8] >= 0.8 for m in MODELS)),
        ("F2 (Navier-Stokes)", "pooled AUROC of D >= 0.85, and upper end of the interval of rho "
         "inside the viscosity conditions < 0.5, for each model",
         per_model(lambda m: f"AUROC {f[m][0]:.3f}, rho {f[m][1]:.2f} "
                             f"[{f[m][2]:.3f}, {f[m][3]:.3f}]"),
         all(f[m][0] >= 0.85 and f[m][3] < 0.5 for m in MODELS)),
        ("F3 (Navier-Stokes)", "pooled AUROC of roughness >= that of D - 0.05, for each model",
         per_model(lambda m: f"{f[m][4]:.3f} against {f[m][0]:.3f}, difference {f[m][5]:+.3f} "
                             f"[{f[m][6]:.3f}, {f[m][7]:.3f}]"),
         all(f[m][5] >= -0.05 for m in MODELS)),
        ("F4 (both PDEs)", "Spearman of phi and rho D < -0.5 and upper end of its interval < 0, "
         "in each PDE",
         "; ".join(f"{p}: {v[0]:.2f} [{v[1]:.3f}, {v[2]:.3f}]" for p, v in f4.items()),
         all(v[0] < -0.5 and v[2] < 0 for v in f4.values())),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test_shift")
    split = parser.parse_args().split
    folder = Path("results/indicator")
    texts = [(folder / f"{split}_{k}.md").read_text(encoding="utf-8")
             for k in ("main", "ratio", "width", "failure")]
    lines = [f"# Verdicts on {split}", "",
             "Criteria: `docs/decisions.md`, fixed in commits 8235719 (H1 to H4) and 8288ed0 "
             "(F2 to F4). F1 of the final analysis is H1 and H4. Intervals are 95 % bootstrap.", "",
             "| claim | fixed criterion | numbers | verdict |", "|---|---|---|---|"]
    lines += [f"| {c} | {k} | {n} | {'met' if ok else 'not met'} |"
              for c, k, n, ok in verdicts(*texts)]
    lines += ["", "Notes", "",
              "- H3 as worded in the hypotheses names no margin; the seed range was added when dev_shift "
              "was judged. Against fno seed 0 alone, compare the numbers in the row.",
              "- F3 is decided by the difference itself, not by its interval.",
              "- The networks and the shift conditions are the same as on dev_shift; only the "
              "trajectories are new.", ""]
    (folder / f"{split}_verdicts.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
