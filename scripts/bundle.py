"""Make deterministic manuscript and offline-reproduction tarballs.

Both archives use an allowlist. Intermediate model weights, prompt text,
generated IDs, activity logs and PDF build logs are deliberately excluded.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
DEST = ROOT / "artifacts"
EPOCH = 1798070400


def manuscript():
    files = {}
    for pattern in ("*.tex", "*.bib", "tables/*.tex", "figures/*.pdf"):
        for p in sorted(PAPER.glob(pattern)):
            if p.name == "iclr-preview.tex":
                continue
            files[p.relative_to(PAPER).as_posix()] = p
    files["paper.bbl"] = PAPER / ".build/paper.bbl"
    return files


def reproducibility():
    out = {}
    for pattern in (
        ".gitattributes",
        ".gitignore",
        "Makefile",
        "CITATION.cff",
        "README.md",
        "README.zh-CN.md",
        "requirements*.txt",
        "config/*.json",
        "docs/*.md",
        "docs/exchange.png",
        "native/*.cpp",
        "native/*.sh",
        "scripts/*.py",
        "scripts/*.sh",
        "src/*.py",
        "cloud/*.py",
        "cloud/*.sh",
        "tests/*.py",
        "results/**/*.csv",
        "results/**/*.json",
        "results/**/*.parquet",
        "results/checksums.sha256",
        "paper/*.tex",
        "paper/*.bib",
        "paper/figures/*.pdf",
        "paper/tables/*.tex",
        "paper/iclr/*.bst",
        "paper/iclr/*.sty",
        "artifacts/paper.pdf",
        "artifacts/iclr-preview.pdf",
    ):
        for p in sorted(ROOT.glob(pattern)):
            out["packet-speculation/" + p.relative_to(ROOT).as_posix()] = p
    required = (
        "README.md",
        "README.zh-CN.md",
        "results/checksums.sha256",
        "artifacts/paper.pdf",
        "artifacts/iclr-preview.pdf",
        "scripts/verify.py",
    )
    for key in required:
        if "packet-speculation/" + key not in out:
            raise FileNotFoundError(key)
    return out


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(name, members):
    target = DEST / (name + ".tar.gz")
    tmp = target.with_suffix(".part")
    with tmp.open("wb") as stream:
        with (
            gzip.GzipFile(
                filename="", fileobj=stream, mode="wb", mtime=EPOCH, compresslevel=4
            ) as gz,
            tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as tar,
        ):
            for key, p in sorted(members.items()):
                if p.is_symlink() or not p.is_file() or ROOT not in p.resolve().parents:
                    raise ValueError(f"Unexpected input {p}")
                info = tarfile.TarInfo(key)
                info.mode = 0o755 if key.endswith(".sh") else 0o644
                info.size = p.stat().st_size
                info.mtime = EPOCH
                with p.open("rb") as src:
                    tar.addfile(info, src)
        stream.flush()
        os.fsync(stream.fileno())
    seen = set()
    with tarfile.open(tmp, "r|gz") as tar:
        for info in tar:
            path = members[info.name]
            if (
                not info.isfile()
                or info.name in seen
                or info.size != path.stat().st_size
            ):
                raise ValueError("Unexpected archive entry")
            h = hashlib.sha256()
            with tar.extractfile(info) as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != digest(path):
                raise ValueError(f"Readback failed on {info.name}")
            seen.add(info.name)
    if seen != set(members):
        raise ValueError("Missing archive entry")
    tmp.replace(target)
    print(target.name, len(members), "files", target.stat().st_size, "bytes")
    return target


def main():
    DEST.mkdir(exist_ok=True)
    items = [DEST / "paper.pdf"]
    if (DEST / "iclr-preview.pdf").is_file():
        items.append(DEST / "iclr-preview.pdf")
    items.append(archive("paper-source", manuscript()))
    items.append(archive("reproduction", reproducibility()))
    manifest = {p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in items}
    (DEST / "release.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
