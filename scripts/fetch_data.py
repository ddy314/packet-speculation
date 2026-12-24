"""Fetch only the listed, pinned public splits."""

import argparse
import json
from pathlib import Path

from fetch_models import ROOT, fetch_file

DATA = json.loads((ROOT / "config/datasets.json").read_text())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", default=list(DATA))
    args = parser.parse_args()
    cache = ROOT / "tmp/datasets"
    cache.mkdir(parents=True, exist_ok=True)
    for key in args.sets:
        pin = DATA[key]
        url = f"https://huggingface.co/datasets/{pin['repo']}/resolve/{pin['revision']}/{pin['path']}"
        fetch_file(url, cache / (key + Path(pin["path"]).suffix), pin, 1)
