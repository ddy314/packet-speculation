"""Install only the large data files of a matching release into a source tree.

Every input has a SHA-256 entry in the checked-out repository. No code is
executed or unpacked from the download. Existing records are checked in place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET = "reproduction.tar.gz"
URL = "https://github.com/ddy314/packet-speculation/releases/download/v1/" + ASSET


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def missing(root):
    want = {}
    for row in (root / "results/checksums.sha256").read_text().splitlines():
        digest, key = row.split("  ", 1)
        p = root / key
        if (
            re.fullmatch(r"[a-f0-9]{64}", digest) is None
            or not re.fullmatch(
                r"results/[\w-]+(?:/[\w-]+)*/[\w-]+\.(parquet|csv|json)", key
            )
            or p.resolve() != p
        ):
            raise ValueError(f"Unexpected checksum entry {key}")
        if p.is_file():
            if sha(p) != digest:
                raise ValueError(
                    f"{key} differs from this release, leaving it untouched"
                )
        elif key.endswith(".parquet"):
            want["packet-speculation/" + key] = (p, digest)
        else:
            raise FileNotFoundError(f"Restore {key} from the source repository")
    return want


def download(root):
    expected = json.loads((root / "artifacts/release.json").read_text())[ASSET]
    folder = root / "tmp"
    folder.mkdir(exist_ok=True)
    out = folder / ASSET
    if out.exists() and sha(out) == expected["sha256"]:
        return out
    part = out.with_suffix(".part")
    if part.exists() and part.stat().st_size >= expected["bytes"]:
        part.unlink()
    subprocess.run(
        ["curl", "-fL", "--retry", "4", "-C", "-", "-o", str(part), URL], check=True
    )
    if part.stat().st_size != expected["bytes"] or sha(part) != expected["sha256"]:
        raise ValueError("Data archive does not match artifacts/release.json")
    part.replace(out)
    return out


def install(root, archive=None):
    want = missing(root)
    if not want:
        print("All input records present and verified")
        return
    if archive is None:
        archive = download(root)
    with tempfile.TemporaryDirectory(dir=root / "results") as temp:
        staged = []
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                if member.name not in want:
                    continue
                dest, digest = want.pop(member.name)
                if not member.isfile() or not 0 < member.size <= 256 * 1024**2:
                    raise ValueError(f"Invalid data record {member.name}")
                part = Path(temp) / str(len(staged))
                with stream.extractfile(member) as data, part.open("wb") as out:
                    shutil.copyfileobj(data, out)
                if sha(part) != digest:
                    raise ValueError(f"Incorrect checksum on {dest.name}")
                staged.append((part, dest))
        if want:
            raise ValueError(f"Missing record {next(iter(want))}")
        for part, dest in staged:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(part, dest)
    print(f"Installed {len(staged)} verified data files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Use an existing reproduction.tar.gz"
    )
    install(ROOT, parser.parse_args().archive)
