"""Run a pinned pair on a GPU. Stream one checksummed archive per completed batch."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from contextlib import redirect_stdout
from hashlib import sha256

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from scripts.generate import generate, model
from src.laws import law, quantile
from src.prompts import PAIRS, ROOT, keyed_seed, prepare
from src.statistics import stats


def write_part(path, meta, table):
    tmp = path.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as f:
        f.writestr(
            "paths.json", json.dumps(meta, sort_keys=True, separators=(",", ":")) + "\n"
        )
        out = io.BytesIO()
        pq.write_table(
            table, out, compression="zstd", compression_level=4, use_dictionary=["key"]
        )
        f.writestr("statistics.parquet", out.getvalue())
    tmp.replace(path)


def stream(key, path):
    data = path.read_bytes()
    header = f"PART {key} {len(data)} {sha256(data).hexdigest()}\n".encode()
    out = sys.__stdout__.buffer
    out.write(header)
    out.write(data)
    out.flush()


@torch.inference_mode()
def batch(nets, rows, tok, params, opts, dtype):
    raw = io.BytesIO()
    started = time.monotonic()
    v = generate(*nets, rows, tok.pad_token_id, params.horizon, opts, params.seed, raw)
    elapsed = time.monotonic() - started
    idx = [(r, t) for t in range(max(x["n"] for x in rows)) for r in rows if t < r["n"]]
    uniforms = {
        r["key"]: np.random.default_rng(keyed_seed(r["key"], params.seed)).random(
            params.horizon
        )
        for r in rows
    }
    data = torch.frombuffer(raw.getbuffer(), dtype=dtype).view(len(idx), 2, v)
    parts = []
    history = {}
    for i in range(0, len(idx), params.chunk):
        sub = idx[i : i + params.chunk]
        logits = data[i : i + params.chunk].cuda()
        p = law(logits[:, 0], **opts)
        q = law(logits[:, 1], **opts)
        y = torch.tensor([r["tokens"][t] for r, t in sub], device="cuda")
        u = torch.tensor(
            [uniforms[r["key"]][t] for r, t in sub], dtype=torch.float64, device="cuda"
        )
        if not torch.equal(y, quantile(p, u)):
            raise ValueError("Target draw mismatch")
        results = {}
        replicate = params.label == "credit" or params.label.startswith(
            "credit-stress-"
        )
        if not replicate:
            results.update(stats(p, q, y))
        if params.credit or replicate:
            from src.credit_stats import credit

            extra = credit(p, q, y, sub, history, extend=True)
            prefix = "" if replicate else "crd_"
            results.update({prefix + k: v for k, v in extra.items()})
        if params.label == "main" or params.label.startswith("credit-stress-"):
            from src.controls import controls

            prefix = "ctr_" if params.label == "main" else ""
            results.update({prefix + k: v for k, v in controls(p, q, y).items()})
        if params.label == "main":
            from src.intervention import attributes

            results.update({"int_" + k: v for k, v in attributes(p, q, y).items()})
        flat = torch.stack(list(results.values()), 0).cpu().numpy()
        if not np.isfinite(flat).all():
            raise ValueError("Nonfinite statistic")
        out = {
            "key": [r["key"] for r, t in sub],
            "t": np.array([t for r, t in sub], dtype=np.int16),
            "ended": [r["ended"] and t + 1 == r["n"] for r, t in sub],
            "trimmed": [r["trimmed"] for r, t in sub],
        }
        for j, name in enumerate(results):
            out[name] = flat[j].astype(np.float32)
        parts.append(pa.table(out))
    return pa.concat_tables(parts), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", choices=PAIRS)
    parser.add_argument("label")
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=71832)
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="bf16")
    parser.add_argument("--nf4", action="store_true")
    parser.add_argument("--credit", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--until", type=int)
    parser.add_argument("--save-only", action="store_true")
    args = parser.parse_args()
    desc = {
        k: v for k, v in vars(args).items() if k not in {"start", "until", "save_only"}
    }
    if not args.credit:
        desc.pop("credit")
    dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    opts = {"temperature": args.temp, "top_p": args.top_p, "top_k": args.top_k}
    dest = ROOT / "tmp/chunks" / args.label / args.pair
    dest.mkdir(parents=True, exist_ok=True)
    tok, records = prepare(args.pair, args.datasets, args.n, args.skip)
    env = json.loads((ROOT / "tmp/environment.json").read_text())
    weights = None
    print("Starting", desc, len(records), flush=True)
    for k, ix in enumerate(range(0, len(records), args.batch)):
        if k < args.start or (args.until is not None and k >= args.until):
            continue
        subset = records[ix : ix + args.batch]
        path = dest / f"{k:05}.zip"
        if path.exists():
            with zipfile.ZipFile(path) as f:
                prev = json.loads(f.read("paths.json"))
                if prev["setup"] != desc:
                    raise ValueError("Output exists with different parameters")
        else:
            if weights is None:
                weights = tuple(
                    model(name, args.nf4 and j == 0, dtype=dtype, direct=True)
                    for j, name in enumerate(PAIRS[args.pair])
                )
            t0 = time.monotonic()
            table, generation = batch(weights, subset, tok, args, opts, dtype)
            meta = {
                "setup": desc,
                "environment": env,
                "records": subset,
                "elapsed": time.monotonic() - t0,
                "generate": generation,
                "vocab": weights[0].config.vocab_size,
            }
            write_part(path, meta, table)
            print(
                "Batch",
                k,
                len(table),
                f"{meta['elapsed']:.2f}s",
                f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB",
                flush=True,
            )
        if not args.save_only:
            stream(k, path)
    sys.__stdout__.write("DONE\n")
    sys.__stdout__.flush()


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        main()
