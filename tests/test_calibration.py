import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from calibration_inputs import fingerprint, validate


def setup_sample(tmp_path):
    source = tmp_path / "images"
    calibration = tmp_path / "calibration"
    source.mkdir()
    calibration.mkdir()
    (source / "cal.jpg").write_bytes(b"calibration")
    (source / "eval.jpg").write_bytes(b"evaluation")
    (calibration / "cal.jpg").write_bytes(b"calibration")
    rows = [{"id": "cal", "split": "calibration"}, {"id": "eval", "split": "eval"}]
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps(rows))
    manifest = tmp_path / "fingerprints.json"
    manifest.write_text(json.dumps(fingerprint(rows, source)))
    return source, calibration, selected, manifest


def test_valid_and_extra_supported_extension(tmp_path):
    source, calibration, selected, manifest = setup_sample(tmp_path)
    assert len(validate(calibration, selected, source, manifest)) == 1
    (calibration / "unexpected.PNG").write_bytes(b"extra")
    with pytest.raises(ValueError, match="exactly match"):
        validate(calibration, selected, source, manifest)


def test_changed_image_and_selection_fail(tmp_path):
    source, calibration, selected, manifest = setup_sample(tmp_path)
    (calibration / "cal.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate(calibration, selected, source, manifest)
    (source / "eval.jpg").write_bytes(b"changed source")
    with pytest.raises(ValueError, match="changed since download"):
        validate(calibration, selected, source, manifest)


def test_duplicate_across_splits_rejected(tmp_path):
    source, _, selected, _ = setup_sample(tmp_path)
    (source / "eval.jpg").write_bytes(b"calibration")
    with pytest.raises(ValueError, match="disjoint"):
        fingerprint(json.loads(selected.read_text()), source)
