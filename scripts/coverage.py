"""Compute the rest of the feasible low-cardinality sparse encodings on cached paths."""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.credit_stats import extra_sizes
from src.laws import law
from src.paths import path_batches
from src.prompts import ROOT
from src.statistics import get


@torch.inference_mode()
def extend(pair, chunk):
    start = time.monotonic()
    output = ROOT / "results/coverage"
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"{pair}.parquet"
    frames = []
    for j, (meta, sub, raw) in enumerate(
        path_batches(ROOT / "tmp/paths/main" / pair, chunk)
    ):
        logits = raw.cuda()
        p, q = [law(logits[:, k], **meta["law"]) for k in range(2)]
        y = torch.tensor([r["tokens"][t] for r, t in sub], device="cuda")
        py = get(p, y)
        stats = {"p": py, "q": get(q, y)}
        for temp in (100, 50, 70, 85):
            if temp == 100:
                new = q
            else:
                w = q.pow(100 / temp)
                new = w / w.sum(-1, keepdim=True)
            stats.update(extra_sizes(new, py, y, temp))
        arr = torch.stack(list(stats.values())).cpu().numpy().astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Invalid ratios")
        values = {
            "key": [r["key"] for r, t in sub],
            "t": np.array([t for r, t in sub], dtype=np.int16),
        }
        frames.append(pa.table({**values, **dict(zip(stats, arr, strict=True))}))
        if not j % 100:
            print(pair, j, round(time.monotonic() - start, 2), flush=True)
    rows = pa.concat_tables(frames).sort_by([("key", "ascending"), ("t", "ascending")])
    keys = ["key", "t", "p", "q"]
    if not pq.read_table(ROOT / "results/main" / path.name, columns=keys).equals(
        rows.select(keys)
    ):
        raise ValueError("Path mismatch")
    part = path.with_suffix(".partial")
    pq.write_table(
        rows.drop(["p", "q"]),
        part,
        compression="zstd",
        compression_level=9,
        use_dictionary=["key"],
    )
    os.replace(part, path)
    print("Ready", pair, len(rows), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", nargs="+")
    p.add_argument("--chunk", type=int, default=128)
    a = p.parse_args()
    for pair in a.pairs:
        extend(pair, a.chunk)
