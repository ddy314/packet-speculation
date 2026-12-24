"""Compute compact conditional statistics, including controls and target-draw checks."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.laws import law, quantile
from src.paths import path_batches
from src.prompts import PAIRS, ROOT, keyed_seed
from src.statistics import stats


@torch.inference_mode()
def score(args):
    start = time.monotonic()
    folder = ROOT / "results" / args.label
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (args.pair + args.suffix + ".parquet")
    uniforms = {}
    parts = []
    root = ROOT / "tmp/paths" / args.label / args.pair
    seen = set()
    for meta, sub, logits in path_batches(root, args.chunk):
        for r in meta["records"]:
            if r["key"] not in uniforms:
                seed = keyed_seed(r["key"], meta["args"]["seed"])
                uniforms[r["key"]] = np.random.default_rng(seed).random(
                    meta["args"]["horizon"]
                )
        x = logits.to(args.device)
        p = law(x[:, 0], **meta["law"])
        spec = meta["law"].copy()
        if args.draft_temp is not None:
            spec["temperature"] = args.draft_temp
        q = law(x[:, 1], **spec)
        y = torch.tensor([r["tokens"][t] for r, t in sub], device=args.device)
        u = torch.tensor(
            [uniforms[r["key"]][t] for r, t in sub],
            dtype=torch.float64,
            device=args.device,
        )
        if not torch.equal(quantile(p, u), y):
            raise ValueError(
                "Cannot recover the emitted target ID from the archived logits"
            )
        values = stats(p, q, y)
        flat = torch.stack(list(values.values()), 0).cpu().numpy()
        if not np.isfinite(flat).all():
            raise ValueError("Nonfinite statistic")
        data = {
            "key": [r["key"] for r, t in sub],
            "t": np.array([t for r, t in sub], dtype=np.int16),
            "ended": [r["ended"] and t + 1 == r["n"] for r, t in sub],
            "trimmed": [r["trimmed"] for r, t in sub],
        }
        for i, name in enumerate(values):
            data[name] = flat[i].astype(np.float32)
        parts.append(pa.table(data))
        sig = meta["records"][0]["key"]
        if sig not in seen:
            seen.add(sig)
            print(
                args.pair,
                len(seen),
                sig,
                f"{time.monotonic() - start:.1f}s",
                flush=True,
            )
    if not parts:
        raise ValueError(root)
    table = pa.concat_tables(parts).sort_by([("key", "ascending"), ("t", "ascending")])
    if len(uniforms) != meta["args"]["n"] * len(meta["args"]["datasets"]):
        raise ValueError("Incomplete paths")
    path = target.with_suffix(".tmp")
    pq.write_table(
        table, path, compression="zstd", compression_level=9, use_dictionary=["key"]
    )
    path.replace(target)
    print(target, len(table), len(uniforms), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pair", choices=PAIRS)
    ap.add_argument("label")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--draft-temp", type=float)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    if a.draft_temp is not None and not a.suffix:
        ap.error("Choose a suffix for a secondary drafter")
    score(a)
