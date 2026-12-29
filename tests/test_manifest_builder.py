import hashlib
import json
import os
import subprocess
import sys

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "manifest-builder.py")


def build(folder, *extra):
    return subprocess.run([sys.executable, SCRIPT, str(folder), "m", "repo", "rev", "2.5bpw", *extra],
                          cwd = folder, capture_output = True, text = True)


def test_an_exl3_folder_gets_a_manifest_of_its_shards(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 10)
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "model.safetensors").write_bytes(b"x" * 10)
    assert build(tmp_path, "--replica", "copy").returncode == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["shards"] == [{
        "file": "model.safetensors", "bytes": 10,
        "sha256": hashlib.sha256(b"x" * 10).hexdigest(),
        "replicas": [str(tmp_path), str(tmp_path / "copy")]}]
    assert "expert_index" not in manifest


@pytest.mark.parametrize("copy", [None, b"x" * 9])
def test_a_copy_that_is_missing_or_short_is_refused(tmp_path, copy):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 10)
    (tmp_path / "copy").mkdir()
    if copy:
        (tmp_path / "copy" / "model.safetensors").write_bytes(copy)
    failed = build(tmp_path, "--replica", "copy")
    assert failed.returncode != 0 and "copy/model.safetensors" in failed.stderr
    assert not (tmp_path / "manifest.json").exists()
