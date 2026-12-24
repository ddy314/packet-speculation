"""A data release must never replace local work or unpack arbitrary members."""

import hashlib
import io
import tarfile

import pytest

from scripts.records import install


def fixture(root, damage=False):
    results = root / "results"
    results.mkdir()
    checks = []
    path = root / "test.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name in ("main/one.parquet", "credit/two.parquet", "audit/test.json"):
            key = "results/" + name
            body = name.encode()
            checks.append(hashlib.sha256(body).hexdigest() + "  " + key)
            if name.endswith(".json"):
                (root / key).parent.mkdir()
                (root / key).write_bytes(body)
            if damage and name.startswith("credit/"):
                body += b"!"
            item = tarfile.TarInfo("packet-speculation/" + key)
            item.size = len(body)
            archive.addfile(item, io.BytesIO(body))
        archive.addfile(tarfile.TarInfo("packet-speculation/unwanted.txt"))
    (results / "checksums.sha256").write_text("\n".join(checks) + "\n")
    return path


def test_install_and_recheck(tmp_path):
    install(tmp_path, fixture(tmp_path))
    assert not (tmp_path / "unwanted.txt").exists()
    source = tmp_path / "results/main/one.parquet"
    assert source.read_bytes() == b"main/one.parquet"
    install(tmp_path)  # Already complete, no network access.
    source.write_bytes(b"my copy")
    with pytest.raises(ValueError, match="leaving it untouched"):
        install(tmp_path)
    assert source.read_bytes() == b"my copy"


def test_validate_whole_set_before_extraction(tmp_path):
    with pytest.raises(ValueError, match="Incorrect checksum"):
        install(tmp_path, fixture(tmp_path, damage=True))
    assert not list(tmp_path.rglob("*.parquet"))
