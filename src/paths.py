"""Iterate cached on-policy logit pairs in exactly the order in which they were drawn."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import zstandard as zstd


def path_batches(root, chunk=64):
    for path in sorted(Path(root).glob("batch-*.json")):
        meta = json.loads(path.read_text())
        rows = meta["records"]
        v = meta["vocab"]
        idx = [
            (r, t) for t in range(max(x["n"] for x in rows)) for r in rows if t < r["n"]
        ]
        with (
            path.with_suffix(".zst").open("rb") as f,
            zstd.ZstdDecompressor().stream_reader(f) as stream,
        ):
            for j in range(0, len(idx), chunk):
                sub = idx[j : j + chunk]
                n = len(sub) * 2 * v * 2
                data = bytearray(n)
                if stream.readinto(data) != n:
                    raise OSError(f"{path} truncated")
                logits = torch.frombuffer(data, dtype=torch.bfloat16).view(
                    len(sub), 2, v
                )
                yield meta, sub, logits
            if stream.read(1):
                raise OSError(f"{path} extra bytes")
