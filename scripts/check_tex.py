"""Reject stale references, protruding formulas, missing glyphs, and broken figures."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "paper/.build"


def main(name):
    path = BASE / name
    log = path.with_suffix(".log").read_text(errors="replace")
    issues = re.findall(
        r"^(?:! |Overfull |Missing character:|LaTeX Warning:|Package (?:natbib|hyperref) Warning:|pdfTeX warning .*destination).*$",
        log,
        flags=re.MULTILINE,
    )
    if issues:
        raise ValueError("\n".join(issues))
    if re.search(r"^Warning--", path.with_suffix(".blg").read_text(), re.MULTILINE):
        raise ValueError("Check BibTeX warnings")
    pdf = path.with_suffix(".pdf")
    text = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True)
    if "??" in text or "speculativeverifier" not in "".join(text.lower().split()):
        raise ValueError("Invalid title or unresolved cross-reference")
    if "Daoyu Dong" not in text.split("\f")[0] or "Anonymous authors" in text:
        raise ValueError("Incorrect author byline")
    metadata = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    if not re.search(r"^Author:\s*Daoyu Dong\s*$", metadata, re.MULTILINE):
        raise ValueError("Incorrect PDF author metadata")
    print(f"Checked {pdf.name} ({text.count(chr(12))} pages)")


if __name__ == "__main__":
    main(sys.argv[1])
