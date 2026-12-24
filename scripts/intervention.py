"""Recover all original draws and record transfer and concentration counterfactuals."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.intervention import attributes
from src.laws import law
from src.paths import path_batches
from src.prompts import ROOT


@torch.inference_mode()
def main(pair):
    start = time.monotonic()
    folder = ROOT / "results/intervention"
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, (meta, sub, data) in enumerate(
        path_batches(ROOT / "tmp/paths/main" / pair, 64)
    ):
        logits = data.cuda()
        p, q = [law(logits[:, j], **meta["law"]) for j in range(2)]
        y = torch.tensor([r["tokens"][t] for r, t in sub], device="cuda")
        vals = attributes(p, q, y)
        arr = torch.stack(list(vals.values()), 0).cpu().numpy()
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite statistic")
        out = {
            "key": [r["key"] for r, t in sub],
            "t": np.array([t for r, t in sub], dtype=np.int16),
        }
        for j, name in enumerate(vals):
            out[name] = arr[j].astype(np.float32)
        parts.append(pa.table(out))
        if i % 160 == 0:
            print(pair, i, round(time.monotonic() - start, 2), flush=True)
    table = pa.concat_tables(parts).sort_by([("key", "ascending"), ("t", "ascending")])
    ref = pq.read_table(
        ROOT / "results/main" / (pair + ".parquet"), columns=["key", "t", "full"]
    )
    if any(not ref[k].equals(table[k]) for k in ("key", "t")) or not np.allclose(
        ref["full"].to_numpy(), table["raw"].to_numpy(), atol=1e-7, rtol=0
    ):
        raise ValueError("Target paths do not coincide")
    pq.write_table(
        table,
        folder / (pair + ".parquet"),
        compression="zstd",
        compression_level=9,
        use_dictionary=["key"],
    )
    print("Verified", pair, len(table), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="+")
    for pair in parser.parse_args().pairs:
        main(pair)
