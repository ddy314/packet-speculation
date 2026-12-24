"""Compute conditional statistics for bounded and full block verification."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.credit_stats import credit
from src.laws import law
from src.paths import path_batches
from src.prompts import ROOT


@torch.inference_mode()
def replay(pair, label, chunk):
    folder = ROOT / "results" / ("credit" if label == "main" else "credit-" + label)
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    parts = []
    history = {}
    for j, (meta, sub, x) in enumerate(
        path_batches(ROOT / "tmp/paths" / label / pair, chunk)
    ):
        x = x.cuda()
        p, q = [law(x[:, i], **meta["law"]) for i in range(2)]
        y = torch.tensor([r["tokens"][t] for r, t in sub], device="cuda")
        vals = credit(p, q, y, sub, history)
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
        ROOT / "results" / label / (pair + ".parquet"),
        columns=["key", "t", "p", "q", "packed64_6", "packed128_11"],
    )
    if not data.select(["key", "t"]).equals(table.select(["key", "t"])):
        raise ValueError("Missing paths")
    if not np.array_equal(data["p"].to_numpy(), table["target_mass"].to_numpy()):
        raise ValueError("Target probability changed")
    for cap, k in ((64, 6), (128, 11)):
        raw = table[f"rk{cap}_{k}_100"].to_numpy()
        if not np.allclose(
            np.minimum(raw, 1.0),
            data[f"packed{cap}_{k}"].to_numpy(),
            atol=1e-6,
            rtol=1e-6,
        ):
            raise ValueError("Inconsistent packed control")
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
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--label", default="main")
    args = parser.parse_args()
    for name in args.pairs:
        replay(name, args.label, args.chunk)
