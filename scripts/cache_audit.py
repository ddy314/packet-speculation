"""Numerical causality and KV rollback check on paired, forced continuations."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from contextlib import redirect_stdout

import numpy as np

from src.prompts import MODELS, PAIRS, ROOT, choose, keyed_seed, render

PLAN = (0, 4, 2, 3, 1, 4, 0, 3, 2, 1)


def quantile(p, u):
    c = p.cumsum(dtype=np.float64)
    return int(np.searchsorted(c, u * c[-1], side="right").clip(max=len(p) - 1))


def distance(p, q, u):
    return {
        "tv": float(np.abs(p - q).sum() * 0.5),
        "max": float(np.abs(p - q).max()),
        "leading_flip": int(p.argmax() != q.argmax()),
        "same_coin_change": int(quantile(p, u) != quantile(q, u)),
        "bitwise_same": int(np.array_equal(p, q)),
    }


def trial(net, prefix, seed, aligned=False):
    from src.engine import Decoder
    from src.protocol import Outcome

    if aligned:
        from src.aligned import AlignedDecoder

        Decoder = AlignedDecoder
    rng = np.random.default_rng(seed)
    dec = Decoder(net)
    dec.begin(prefix)
    uniforms = rng.random(sum(PLAN) + len(PLAN) + 4)
    reference, ids = [], []
    for u in uniforms:
        p = dec.probabilities()[0]
        x = quantile(p, u)
        reference.append(p)
        ids.append(x)
        dec.commit(Outcome(0, x))
    first, second = Decoder(net), Decoder(net)
    first.begin(prefix)
    second.begin(prefix)
    t, rows = 0, []
    for j, k in enumerate(PLAN):
        a = ids[t : t + 4]
        b = list(a)
        for m in range(k, 4):
            a[m] = (a[m] + 1) % first.vocab
            b[m] = (b[m] + 13) % first.vocab
        pa = first.probabilities(a)
        pb = second.probabilities(b)
        for m in range(k + 1):
            u = uniforms[t + m]
            for kind, x, y in [
                ("suffix", pa[m], pb[m]),
                ("shape", pa[m], reference[t + m]),
            ]:
                rows.append(
                    {
                        "call": j,
                        "slot": m,
                        "matched": k,
                        "t": t + m,
                        "kind": kind,
                        **distance(x, y, u),
                    }
                )
        chosen = Outcome(k, ids[t + k])
        first.commit(chosen)
        second.commit(chosen)
        t += k + 1
        assert first.committed == second.committed == len(prefix) + t
    return rows, ids


def server(a):
    import torch
    from transformers import AutoTokenizer

    from scripts.generate import model

    name = PAIRS[a.pair][0]
    tok = AutoTokenizer.from_pretrained(MODELS / name, local_files_only=True)
    dtype = torch.float16 if a.precision == "fp16" else torch.bfloat16
    net = model(name, a.nf4, dtype, direct=True)
    with torch.inference_mode():
        for j, entry in enumerate(choose("instruct", a.n, skip=a.skip)):
            if j < a.start:
                continue
            prefix = render(tok, entry["prompt"])[0]
            key = entry["key"]
            data, path = trial(net, prefix, keyed_seed(key, a.seed), a.aligned)
            r = {
                "key": key,
                "index": j,
                "n": len(prefix),
                "path": path,
                "rows": data,
                "pair": a.pair,
                "precision": a.precision,
                "seed": a.seed,
                "nf4": a.nf4,
                "skip": a.skip,
                "aligned": a.aligned,
            }
            print(json.dumps(r, allow_nan=False), file=sys.__stdout__, flush=True)


def client(a):
    import pandas as pd

    from src.link import digest

    tag = a.pair + ("-aligned" if a.aligned else "")
    part = ROOT / "tmp/cache" / tag
    part.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results/cache"
    out.mkdir(parents=True, exist_ok=True)
    keys = [e["key"] for e in choose("instruct", a.n, skip=a.skip)]
    fields = ("pair", "precision", "nf4", "skip", "seed", "aligned")

    def check(row, j):
        if (
            any(row[k] != vars(a)[k] for k in fields)
            or row["key"] != keys[j]
            or row["index"] != j
            or len(row["rows"]) != 2 * (sum(PLAN) + len(PLAN))
            or not all(np.isfinite(t["tv"]) for t in row["rows"])
        ):
            raise ValueError("Invalid numerical audit record")

    start = 0
    while start < a.n and (part / f"{start:04}.json").exists():
        check(json.loads((part / f"{start:04}.json").read_text()), start)
        start += 1
    if start < a.n:
        opts = [
            "scripts/cache_audit.py",
            a.pair,
            "--serve",
            "--start",
            str(start),
            "--n",
            str(a.n),
            "--skip",
            str(a.skip),
            "--seed",
            str(a.seed),
            "--precision",
            a.precision,
        ]
        if a.nf4:
            opts.append("--nf4")
        if a.aligned:
            opts.append("--aligned")
        if a.session:
            cmd = [
                "colab",
                "ssh",
                "-s",
                a.session,
                "--",
                "cd /content/packet && env PYTHONPATH=.deps:. USE_TF=0 USE_FLAX=0 "
                "OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 "
                "PYTORCH_ALLOC_CONF=expandable_segments:True python -u "
                + shlex.join(opts),
            ]
        else:
            cmd = [sys.executable, "-u", *opts]
        with subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
        ) as proc:
            for line in proc.stdout:
                row = json.loads(line)
                check(row, start)
                f = part / f"{start:04}.partial"
                with f.open("wb") as sink:
                    sink.write(line)
                    sink.flush()
                    os.fsync(sink.fileno())
                f.replace(f.with_suffix(".json"))
                print(a.pair, start, row["key"], flush=True)
                start += 1
            if proc.wait() or start != a.n:
                raise RuntimeError("Interrupted audit, rerun to resume")
    samples = []
    for j in range(a.n):
        r = json.loads((part / f"{j:04}.json").read_text())
        for row in r["rows"]:
            samples.append(
                {
                    **{k: r[k] for k in (*fields, "index", "key", "n")},
                    "digest": digest(r["path"]),
                    **row,
                }
            )
    df = pd.DataFrame(samples)
    df.to_csv(out / f"{tag}.csv", index=False, float_format="%.14g")
    print(
        df.groupby("kind")[
            ["tv", "max", "same_coin_change", "leading_flip", "bitwise_same"]
        ]
        .agg(["mean", "max"])
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", choices=PAIRS)
    p.add_argument("--session")
    p.add_argument("--aligned", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--nf4", action="store_true")
    p.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    p.add_argument("--skip", type=int, default=288)
    p.add_argument("--seed", type=int, default=4192)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=16)
    args = p.parse_args()
    if args.serve:
        with redirect_stdout(sys.stderr):
            server(args)
    else:
        client(args)
