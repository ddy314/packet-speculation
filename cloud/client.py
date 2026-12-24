"""Receive each remote batch immediately, verify it and atomically install it locally."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shlex
import subprocess
import time
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.prompts import PAIRS, ROOT


def inspect(blob, key=None):
    with zipfile.ZipFile(io.BytesIO(blob), "r") as z:
        if set(z.namelist()) != {"paths.json", "statistics.parquet"}:
            raise ValueError("Unexpected archive members")
        meta = json.loads(z.read("paths.json"))
        tab = pq.read_table(io.BytesIO(z.read("statistics.parquet")))
    records = meta["records"]
    positions = [
        (r["key"], t)
        for t in range(max(r["n"] for r in records))
        for r in records
        if t < r["n"]
    ]
    actual = list(zip(tab["key"].to_pylist(), tab["t"].to_pylist(), strict=True))
    if positions != actual or not all(len(r["tokens"]) == r["n"] for r in records):
        raise ValueError(f"Misaligned batch {key}")
    for col in tab.column_names:
        if (
            col not in ("key", "t", "ended", "trimmed")
            and not np.isfinite(tab[col].to_numpy()).all()
        ):
            raise ValueError(f"Non-finite {col} in {key}")
    return meta, tab


def reference_label(label):
    if label == "credit":
        return "main"
    if label.startswith("credit-stress-"):
        return label.removeprefix("credit-")
    return None


def verify_replica(meta, tab, batch, original):
    with zipfile.ZipFile(original) as z:
        source = json.loads(z.read("paths.json"))
        archived = pq.read_table(
            io.BytesIO(z.read("statistics.parquet")), columns=["p", "q"]
        )
    if meta["records"] != source["records"]:
        raise ValueError(f"Generated IDs differ in {batch}")
    if not np.array_equal(tab["target_mass"].to_numpy(), archived["p"].to_numpy()):
        raise ValueError(f"Replicated target probabilities differ in {batch}")
    if not np.allclose(
        tab["ratio"].to_numpy() * archived["p"].to_numpy(),
        archived["q"].to_numpy(),
        rtol=5e-7,
        atol=1e-20,
    ):
        raise ValueError(f"Replicated draft probabilities differ in {batch}")


def collect(folder, pair, label):
    all_tables = []
    configs = []
    recorded = []
    for k, z in enumerate(sorted(folder.glob("*.zip"))):
        if z.stem != f"{k:05}":
            raise ValueError("Missing batch")
        b = z.read_bytes()
        meta, table = inspect(b, k)
        desc = meta["setup"]
        if (
            desc["pair"] != pair
            or desc["label"] != label
            or (configs and configs[0] != desc)
        ):
            raise ValueError("Incompatible settings")
        configs.append(desc)
        all_tables.append(table)
        recorded.append(
            {
                "id": k,
                "sha256": hashlib.sha256(b).hexdigest(),
                "prompts": len(meta["records"]),
                "positions": len(table),
            }
        )
    if not configs:
        raise ValueError("No data")
    expected = desc["n"] * len(desc["datasets"])
    out = pa.concat_tables(all_tables).sort_by(
        [("key", "ascending"), ("t", "ascending")]
    )
    if (
        len(set(out["key"].to_pylist())) != expected
        or sum(row["prompts"] for row in recorded) != expected
    ):
        raise ValueError("Prompt coverage mismatch")
    ref = reference_label(label)
    if ref is not None:
        main = ROOT / "results" / ref / (pair + ".parquet")
        primary = pq.read_table(main, columns=["key", "t", "p", "q"])
        if not primary.select(["key", "t"]).equals(out.select(["key", "t"])):
            raise ValueError("Replicated path lengths differ")
        if not np.array_equal(out["target_mass"].to_numpy(), primary["p"].to_numpy()):
            raise ValueError("Replicated target probabilities differ")
        if not np.allclose(
            out["ratio"].to_numpy() * primary["p"].to_numpy(),
            primary["q"].to_numpy(),
            rtol=5e-7,
            atol=1e-20,
        ):
            raise ValueError("Replicated draft probabilities differ")
        for k, z in enumerate(sorted(folder.glob("*.zip"))):
            original = ROOT / "tmp/chunks" / ref / pair / z.name
            with zipfile.ZipFile(z) as a, zipfile.ZipFile(original) as b:
                if (
                    json.loads(a.read("paths.json"))["records"]
                    != json.loads(b.read("paths.json"))["records"]
                ):
                    raise ValueError(f"Generated IDs differ in {k}")
        out = out.drop(["ended", "trimmed"])
    credit_dest = "credit" if label == "main" else "credit-" + label
    for prefix, kind in (
        ("ctr_", "controls"),
        ("int_", "intervention"),
        ("crd_", credit_dest),
    ):
        cols = [k for k in out.column_names if k.startswith(prefix)]
        if not cols:
            continue
        aux = out.select(["key", "t", *cols]).rename_columns(
            ["key", "t", *[n[len(prefix) :] for n in cols]]
        )
        directory = ROOT / "results" / kind
        directory.mkdir(parents=True, exist_ok=True)
        aux_part = directory / (pair + ".partial")
        pq.write_table(
            aux,
            aux_part,
            compression="zstd",
            compression_level=9,
            use_dictionary=["key"],
        )
        aux_part.replace(directory / (pair + ".parquet"))
        out = out.drop(cols)
    target = ROOT / "results" / label
    target.mkdir(parents=True, exist_ok=True)
    partial = target / f"{pair}.partial"
    pq.write_table(
        out, partial, compression="zstd", compression_level=9, use_dictionary=["key"]
    )
    partial.replace(target / f"{pair}.parquet")
    (folder / "manifest.json").write_text(
        json.dumps({"setup": desc, "archive": recorded}, indent=2) + "\n"
    )
    print(
        "Verified", pair, label, expected, "prompts", len(out), "positions", flush=True
    )


def run(session, pair, label, options, until=None):
    folder = ROOT / "tmp/chunks" / label / pair
    folder.mkdir(parents=True, exist_ok=True)
    start = 0
    while (folder / f"{start:05}.zip").is_file():
        prior = folder / f"{start:05}.zip"
        meta, table = inspect(prior.read_bytes(), start)
        ref = reference_label(label)
        if ref is not None:
            verify_replica(
                meta, table, start, ROOT / "tmp/chunks" / ref / pair / prior.name
            )
        start += 1
    if not session:
        return collect(folder, pair, label)
    remote = [
        "python",
        "-u",
        "cloud/worker.py",
        pair,
        label,
        *options,
        "--start",
        str(start),
    ]
    if until is not None:
        remote += ["--until", str(until)]
    cmd = (
        "cd /content/packet && env PYTHONPATH=.deps:. USE_TF=0 USE_FLAX=0 "
        "OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True "
        "HF_HUB_DISABLE_PROGRESS_BARS=1 " + shlex.join(remote)
    )
    proc = subprocess.Popen(
        ["colab", "ssh", "-s", session, "--", cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
    )
    done = False
    try:
        while True:
            line = proc.stdout.readline(1024)
            if line == b"DONE\n":
                done = True
                break
            if not line:
                break
            if not line.startswith(b"PART "):
                raise ValueError(f"Unexpected stream header {line[:96]!r}")
            _, key, size, digest = line.decode().strip().split()
            if int(key) != start or not 0 < int(size) <= 256 * 1024**2:
                raise ValueError("Malformed header")
            blob = proc.stdout.read(int(size))
            if len(blob) != int(size) or hashlib.sha256(blob).hexdigest() != digest:
                raise OSError("Transfer truncated")
            meta, table = inspect(blob, key)
            if meta["setup"]["pair"] != pair or meta["setup"]["label"] != label:
                raise ValueError("Wrong part")
            part = folder / f"{start:05}.partial"
            with part.open("wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            dest = part.with_suffix(".zip")
            part.replace(dest)
            ref = reference_label(label)
            if ref is not None:
                verify_replica(
                    meta, table, start, ROOT / "tmp/chunks" / ref / pair / dest.name
                )
            print(
                time.strftime("%F %T"),
                "local",
                start,
                len(table),
                digest[:12],
                flush=True,
            )
            start += 1
    finally:
        proc.stdout.close()
        status = proc.wait()
    if status or not done:
        raise RuntimeError(f"Interrupted at {start}. Rerun to resume.")
    if until is None:
        collect(folder, pair, label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session")
    parser.add_argument("--until", type=int)
    parser.add_argument("pair", choices=PAIRS)
    parser.add_argument("label")
    parser.add_argument("options", nargs=argparse.REMAINDER)
    ns = parser.parse_args()
    run(ns.session, ns.pair, ns.label, ns.options, ns.until)
