import hashlib
import json

import pytest

from pathlib import Path

from backend.report import digest, interval_table, read_csv, verify_analysis, verify_protected


def test_summary_preserves_identifiers_and_converts_rates(tmp_path):
    source = tmp_path / "metrics.csv"
    source.write_text("message_id,system,n,spam_f1,ham_fpr,causal_interpretation\n0000123,C,10,0.98,,False\n")
    row = read_csv(source)[0]
    assert row["message_id"] == "0000123"
    assert row["n"] == 10
    assert row["spam_f1"] == 0.98
    assert row["ham_fpr"] is None
    assert row["causal_interpretation"] is False
    rendered = interval_table([{"unit": "group", "scope": "matched", "left": "C", "right": "B",
                                "change_type": "substitution", "metric": "spam_f1", "estimate": 0.0007,
                                "ci_low": -0.0002, "ci_high": 0.0016}])
    assert "0.070" in rendered and "[-0.020, 0.160]" in rendered


def test_reporting_rejects_changed_original_inputs(tmp_path):
    original = tmp_path / "model"
    original.write_bytes(b"frozen artifact")
    manifest = tmp_path / "protected.json"
    manifest.write_text(json.dumps({str(original): hashlib.sha256(original.read_bytes()).hexdigest()}))
    assert str(original) in verify_protected(manifest)
    original.write_bytes(b"changed artifact")
    with pytest.raises(ValueError, match="Protected original inputs changed"):
        verify_protected(manifest)


@pytest.mark.parametrize("tampered", ["input", "output", "code", "output_path"])
def test_report_rejects_unbound_statistical_evidence(tmp_path, tampered):
    source = tmp_path / "predictions.csv"
    source.write_text("immutable prediction input\n")
    directory = tmp_path / "analysis"
    directory.mkdir()
    output = directory / "intervals.csv"
    output.write_text("estimate,ci_low,ci_high\n0,0,0\n")
    code = Path(__file__).resolve().parents[1] / "backend/bootstrap.py"
    manifest = {"inputs": {"predictions": {"path": str(source), "sha256": digest(source)}},
                "outputs": {"intervals": {"path": str(output), "sha256": digest(output)}},
                "implementation_sha256": digest(code)}
    verify_analysis(manifest, directory, {"predictions": source})
    if tampered == "code":
        manifest["implementation_sha256"] = "0" * 64
    elif tampered == "output_path":
        alternate = directory / "other.csv"
        alternate.write_bytes(output.read_bytes())
        manifest["outputs"]["intervals"]["path"] = str(alternate)
    else:
        (source if tampered == "input" else output).write_text("replaced evidence\n")
    with pytest.raises(ValueError, match="provenance mismatch"):
        verify_analysis(manifest, directory, {"predictions": source})
