"""Make a compact experiment inventory and a private archive of generated token IDs.

The redistributable index contains prompt keys, lengths, content digests and
repetition statistics. Raw text and generated IDs stay in the run archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import zipfile
from importlib.metadata import version

import numpy as np
import pandas as pd
import zstandard as zstd

from src.link import digest
from src.prompts import PAIRS, ROOT


def repeated(tokens, k=4):
    if len(tokens) < k:
        return 0.0
    grams = list(zip(*[tokens[j:] for j in range(k)]))
    return 1.0 - len(set(grams)) / len(grams)


def load(pair, label):
    local = ROOT / "tmp/paths" / label / pair
    remote = ROOT / "tmp/chunks" / label / pair
    if local.is_dir():
        for f in sorted(local.glob("batch-*.json")):
            row = json.loads(f.read_text())
            env = {k: row[k] for k in ("torch", "transformers", "device")}
            env.update(
                {
                    k: version(k)
                    for k in (
                        "numpy",
                        "pyarrow",
                        "tokenizers",
                        "bitsandbytes",
                        "zstandard",
                        "accelerate",
                    )
                }
            )
            env.update(python=platform.python_version())
            setup = dict(row["args"], nf4=pair == "q8", precision="bf16")
            yield (
                setup,
                env,
                row["vocab"],
                row["records"],
                hashlib.sha256(f.read_bytes()).hexdigest(),
            )
    elif remote.is_dir():
        for f in sorted(remote.glob("*.zip")):
            with zipfile.ZipFile(f) as z:
                row = json.loads(z.read("paths.json"))
            yield (
                row["setup"],
                row["environment"],
                row["vocab"],
                row["records"],
                hashlib.sha256(f.read_bytes()).hexdigest(),
            )
    else:
        raise FileNotFoundError((label, pair))


def archive(pair, label):
    inventory = []
    paths = []
    parts = []
    meta = None
    for j, (setup, env, vocab, records, digest_part) in enumerate(load(pair, label)):
        info = {
            "setup": setup,
            "environment": env,
            "vocab": vocab,
            "models": PAIRS[pair],
        }
        if meta is None:
            meta = info
        if meta != info:
            raise ValueError("Environment changed across batches")
        parts.append({"index": j, "sha256": digest_part})
        for row in records:
            tokens = row["tokens"]
            if not (
                len(tokens) == row["n"] and min(tokens) >= 0 and max(tokens) < vocab
            ):
                raise ValueError("Invalid token record")
            key = row["key"]
            inventory.append(
                {
                    "batch": j,
                    "key": key,
                    "prompt_sha256": row["sha256"],
                    "length": row["prompt_length"],
                    "trimmed": row["trimmed"],
                    "n": row["n"],
                    "ended": row["ended"],
                    "repeated4": repeated(tokens),
                    "output_sha256": digest(tokens),
                }
            )
            paths.append(row)
    table = pd.DataFrame(inventory).sort_values("key")
    d = pd.read_parquet(
        ROOT / "results" / label / (pair + ".parquet"),
        columns=["key", "t", "ended", "trimmed"],
    )
    if list(np.repeat(table.key.values, table.n)) != list(d.key):
        raise ValueError("Observed paths disagree with the evaluation file")
    for k in ["ended", "trimmed"]:
        if not np.array_equal(d.groupby("key")[k].max(), table[k]):
            raise ValueError(f"Mismatched {k}")
    if (
        table.key.duplicated().any()
        or len(table) != len(meta["setup"]["datasets"]) * meta["setup"]["n"]
    ):
        raise ValueError("Incomplete or duplicated prompt IDs")
    out = ROOT / "results/index" / label
    out.mkdir(exist_ok=True, parents=True)
    table.to_csv(out / (pair + ".csv"), index=False, float_format="%.10f")
    (out / (pair + ".json")).write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )
    private = ROOT / "artifacts/run-archive" / label
    private.mkdir(exist_ok=True, parents=True)
    tmp = private / (pair + ".partial")
    data = json.dumps(
        {"meta": meta, "parts": parts, "paths": paths},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    with tmp.open("wb") as f:
        f.write(zstd.ZstdCompressor(level=9, write_checksum=True).compress(data))
        f.flush()
        os.fsync(f.fileno())
    if zstd.ZstdDecompressor().decompress(tmp.read_bytes()) != data:
        raise OSError("Archival readback failed")
    tmp.replace(private / (pair + ".json.zst"))
    print(
        label,
        pair,
        len(table),
        len(d),
        int(table.ended.sum()),
        round(table.repeated4.mean(), 4),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("pairs", nargs="+")
    a = p.parse_args()
    for name in a.pairs:
        archive(name, a.label)
