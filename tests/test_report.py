"""Cheap checks of report/main.tex that do not need LaTeX."""
import re
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "report"
TEX = (REPORT / "main.tex").read_text(encoding="utf-8")


def test_no_pending_text_except_the_authors():
    left = [line for line in TEX.splitlines() if r"\pending{" in line]
    assert all(line.startswith(r"\author{") for line in left), left


def test_every_citation_reference_and_figure_exists():
    entries = set(re.findall(r"^@\w+\{([^,]+),", (REPORT / "refs.bib").read_text(encoding="utf-8"), re.M))
    cited = {key for keys in re.findall(r"\\cite\{([^}]+)\}", TEX) for key in keys.split(",")}
    assert cited == entries
    labels = set(re.findall(r"\\label\{([^}]+)\}", TEX))
    assert set(re.findall(r"\\ref\{([^}]+)\}", TEX)) <= labels
    figures = [name for name in re.findall(r"\\figurefile\{([^}#]+)\}", TEX) if name[0] != "\\"]
    assert len(figures) == 3
    assert all((REPORT.parent / "results/figures" / f"{name}.pdf").exists() for name in figures)


def test_figure_copies_match_the_results():
    copies = sorted((REPORT / "figures").glob("*.pdf"))
    assert len(copies) == 3
    for copy in copies:
        assert copy.read_bytes() == (REPORT.parent / "results/figures" / copy.name).read_bytes(), copy.name
