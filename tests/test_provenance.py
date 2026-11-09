from fraudshift.experiments.provenance import build_manifest, sha256_file, verify_manifest


def test_manifest_detects_changed_and_missing_files(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "a.bin").write_bytes(b"model-a")
    (tmp_path / "artifacts" / "b.json").write_text("{}")
    manifest = build_manifest(tmp_path, ["artifacts"], label="t")
    assert set(manifest["files"]) == {"artifacts/a.bin", "artifacts/b.json"}
    assert verify_manifest(tmp_path, manifest)["ok"] == ["artifacts/a.bin", "artifacts/b.json"]

    (tmp_path / "artifacts" / "a.bin").write_bytes(b"model-X")  # same size, different content
    (tmp_path / "artifacts" / "b.json").unlink()
    result = verify_manifest(tmp_path, manifest)
    assert result["changed"] == ["artifacts/a.bin"]
    assert result["missing"] == ["artifacts/b.json"]


def test_sha256_matches_known_value(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
