"""Compute extra public-randomness, draft-temperature and calibration controls."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.controls import controls
from src.laws import law
from src.paths import path_batches
from src.prompts import ROOT


@torch.inference_mode()
def replay(pair):
    folder = ROOT / "results/controls"
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    parts = []
    for j, (meta, sub, x) in enumerate(
        path_batches(ROOT / "tmp/paths/main" / pair, 64)
    ):
        x = x.cuda()
        p, q = [law(x[:, i], **meta["law"]) for i in range(2)]
        y = torch.tensor([r["tokens"][t] for r, t in sub], device="cuda")
        vals = controls(p, q, y)
        arr = torch.stack(list(vals.values())).cpu().numpy()
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite statistic")
        out = {
            "key": [r["key"] for r, t in sub],
            "t": np.array([t for r, t in sub], dtype=np.int16),
        }
        for k, name in enumerate(vals):
            out[name] = arr[k].astype(np.float32)
        parts.append(pa.table(out))
        if j % 100 == 0:
            print(pair, j, round(time.monotonic() - start, 2), flush=True)
    table = pa.concat_tables(parts).sort_by([("key", "ascending"), ("t", "ascending")])
    data = pq.read_table(
        ROOT / "results/main" / (pair + ".parquet"), columns=["key", "t"]
    )
    if not data.equals(table.select(["key", "t"])):
        raise ValueError("Missing paths")
    pq.write_table(
        table,
        folder / (pair + ".parquet"),
        compression="zstd",
        compression_level=9,
        use_dictionary=["key"],
    )
    print("Ready", pair, len(table), time.monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="+")
    for name in parser.parse_args().pairs:
        replay(name)
