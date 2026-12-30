import hashlib
import io
import sys
from pathlib import Path
from unittest.mock import patch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import download_model


def test_retry_and_verified_install(tmp_path, monkeypatch):
    payload = b"known model"
    monkeypatch.setattr(download_model, "SHA256", hashlib.sha256(payload).hexdigest())
    with patch.object(download_model, "urlopen", side_effect=[OSError("network"), io.BytesIO(payload)]) as request:
        download_model.download(tmp_path / "model.onnx", retries=1)
    assert request.call_count == 2
    assert (tmp_path / "model.onnx").read_bytes() == payload
    assert not list(tmp_path.glob("*.part"))


def test_mismatch_and_interrupt_leave_existing_outputs_untouched(tmp_path, monkeypatch):
    target = tmp_path / "model.onnx"
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        download_model.download(target)
    assert target.read_bytes() == b"existing"
    target.unlink()
    with patch.object(download_model, "urlopen", return_value=io.BytesIO(b"bad")):
        with pytest.raises(ValueError, match="SHA-256"):
            download_model.download(target, retries=0)
    assert not target.exists()
    with patch.object(download_model, "urlopen", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            download_model.download(target)
    assert not target.exists()
    assert not list(tmp_path.glob("*.part"))


def test_openimages_retry_reserves_each_attempt(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import fetch_openimages

    class Response(io.BytesIO):
        def __init__(self, payload, length):
            super().__init__(payload)
            self.headers = {"Content-Length": str(length)}

    # Both attempts reserve their declared size; the first GET is truncated.
    replies = [Response(b"", 4), Response(b"ab", 4),
               Response(b"", 4), Response(b"abcd", 4)]
    monkeypatch.setattr(fetch_openimages.urllib.request, "urlopen", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(fetch_openimages, "valid_jpeg", lambda path: path.exists() and path.read_bytes() == b"abcd")
    args = SimpleNamespace(images=tmp_path, retries=1, timeout=1)
    budget = fetch_openimages.Budget(tmp_path / "ledger.json", 8)
    assert fetch_openimages.download({"id": "sample"}, args, budget) == ("sample", None)
    assert budget.state["reserved_bytes"] == 8
    assert (tmp_path / "sample.jpg").read_bytes() == b"abcd"
    assert not (tmp_path / "sample.jpg.part").exists()


def test_openimages_budget_stops_before_get(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import fetch_openimages

    class Head(io.BytesIO):
        headers = {"Content-Length": "4"}
    calls = []
    def open_head(*args, **kwargs):
        calls.append(1)
        return Head()
    monkeypatch.setattr(fetch_openimages.urllib.request, "urlopen", open_head)
    args = SimpleNamespace(images=tmp_path, retries=0, timeout=1)
    budget = fetch_openimages.Budget(tmp_path / "ledger.json", 3)
    assert fetch_openimages.download({"id": "sample"}, args, budget)[1] == "budget exhausted before GET"
    assert len(calls) == 1
    assert not (tmp_path / "sample.jpg").exists()


def test_offline_bootstrap_and_existing_records_are_immutable(tmp_path, monkeypatch):
    import json
    import fetch_openimages
    images = tmp_path / "images"
    images.mkdir()
    (images / "cal.jpg").write_bytes(b"cal")
    (images / "eval.jpg").write_bytes(b"eval")
    rows = [{"id": "cal", "split": "calibration"}, {"id": "eval", "split": "eval"}]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"rows": rows}))
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps(rows))  # legacy selection without fingerprints
    fingerprints = tmp_path / "fingerprints.json"
    args = ["--offline", "--manifest", str(manifest), "--images", str(images),
            "--calibration", str(tmp_path / "calibration"), "--selected", str(selected),
            "--fingerprints", str(fingerprints), "--ledger", str(tmp_path / "ledger")]
    monkeypatch.setattr(fetch_openimages, "valid_jpeg", lambda p: p.exists())
    monkeypatch.setattr(fetch_openimages.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network access"))
    original_selected = selected.read_bytes()
    assert fetch_openimages.main(args) == 0
    original_fingerprints = fingerprints.read_bytes()
    assert selected.read_bytes() == original_selected
    (images / "eval.jpg").write_bytes(b"changed eval")
    with pytest.raises(ValueError, match="fingerprint manifest differs"):
        fetch_openimages.main(args)
    assert fingerprints.read_bytes() == original_fingerprints
    assert selected.read_bytes() == original_selected
    manifest.write_text(json.dumps({"rows": list(reversed(rows))}))
    with pytest.raises(ValueError, match="selection differs"):
        fetch_openimages.main(args)
    assert selected.read_bytes() == original_selected


def test_offline_missing_image_never_calls_network(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import fetch_openimages
    monkeypatch.setattr(fetch_openimages.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network access"))
    result = fetch_openimages.download({"id": "missing"}, SimpleNamespace(images=tmp_path, offline=True), None)
    assert "missing image in offline mode" in result[1]


def test_prepare_model_exclusive_atomic_output(tmp_path, monkeypatch):
    import prepare_model
    target = tmp_path / "model.onnx"
    monkeypatch.setattr(prepare_model.onnx, "save", lambda model, path: Path(path).write_bytes(b"new"))
    target.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        prepare_model.publish(object(), target)
    assert target.read_bytes() == b"old"
    target.unlink()
    prepare_model.publish(object(), target)
    assert target.read_bytes() == b"new"
