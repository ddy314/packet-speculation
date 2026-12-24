"""Fetch pinned safetensors and tokenizer files. Verify LFS and ordinary git objects."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "config/models.json").read_text())
CACHE = Path(os.environ.get("PACKET_MODELS", ROOT / "tmp/models"))
CHUNK = 16 * 1024**2


def valid(path, pin):
    if not path.is_file() or path.stat().st_size != pin["size"]:
        return False
    with path.open("rb") as f:
        if "sha256" in pin:
            return hashlib.file_digest(f, "sha256").hexdigest() == pin["sha256"]
        obj = f"blob {pin['size']}\0".encode() + f.read()
        return hashlib.sha1(obj).hexdigest() == pin["git_blob"]


def fetch_file(url, path, pin, workers):
    if valid(path, pin):
        return
    size = pin["size"]

    def fetch_part(start):
        stop = min(start + CHUNK, size)
        part = path.with_name(f"{path.name}.chunk-{start}")
        if part.exists() and part.stat().st_size == stop - start:
            return part
        temp = part.with_suffix(".partial-" + str(start))
        for attempt in range(7):
            cmd = [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "120",
                "-o",
                str(temp),
                "-r",
                f"{start}-{stop - 1}",
                f"{url}?download=true&part={start}&attempt={attempt}",
            ]
            if (
                subprocess.run(cmd, check=False).returncode == 0
                and temp.stat().st_size == stop - start
            ):
                temp.replace(part)
                return part
            time.sleep(1 + attempt * 2)
        raise RuntimeError(f"Could not download {url} at {start}")

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        offsets = range(0, size, CHUNK)
        parts = list(pool.map(fetch_part, offsets))
    stub = path.with_suffix(".assembling")
    with stub.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    for part in parts:
        part.unlink()
    if not valid(stub, pin):
        raise ValueError(f"Checksum mismatch for {url}")
    stub.replace(path)
    print("Verified", path, flush=True)


def fetch_model(name, workers):
    meta = MODELS[name]
    base = f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}"
    dst = CACHE / name
    dst.mkdir(parents=True, exist_ok=True)
    for file, pin in meta["files"].items():
        fetch_file(f"{base}/{file}", dst / file, pin, workers)
    print("Ready", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(MODELS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for name in args.names:
        fetch_model(name, args.workers)
