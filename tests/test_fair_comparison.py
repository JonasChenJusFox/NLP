"""Small synthetic revision workflows; these scores are not research results."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from backend import fair_comparison as revision
from backend.evaluate import evaluate
from backend.models import DEFAULT_CONFIG, file_hash, load_bundle
from backend.train import train as train_original


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    root = tmp_path_factory.mktemp("revision-baseline")
    rows = []
    for split, count in (("train", 12), ("dev", 5), ("test", 5)):
        for label in ("ham", "spam"):
            for index in range(count):
                marker = f"{split}{label}{chr(97 + index)}"
                prefix = "coffee meeting hello friend" if label == "ham" else "claim free cash prize"
                rows.append({"message_id": marker, "group_id": marker, "split": split,
                             "label": label, "text": f"{prefix} {marker} special message"})
    splits = root / "splits.csv"
    pd.DataFrame(rows).to_csv(splits, index=False)
    config = json.loads(DEFAULT_CONFIG.read_text())
    config.update(word_max_features=20, char_max_features=30, tfidf_min_df=1)
    config_path = root / "original_config.json"
    config_path.write_text(json.dumps(config))
    artifact = root / "original.joblib"
    bundle = train_original(splits, config_path, artifact)
    original_freeze = root / "freeze.json"
    original_freeze.write_text(json.dumps({
        "model_id": bundle["model_id"], "models_joblib_sha256": file_hash(artifact),
        "models_manifest_sha256": file_hash(artifact.with_suffix(".json")),
        "implementation_sha256": bundle["implementation_sha256"], "split_sha256": bundle["split_sha256"],
        "selected": bundle["selected"],
    }))
    references = root / "reports"
    for split in ("dev", "test"):
        evaluate(splits, artifact, split, references / split)
    revision_config = json.loads(revision.DEFAULT_CONFIG.read_text())
    revision_config["c60_word_max_features"] = config["char_max_features"]
    revision_config_path = root / "revision_config.json"
    revision_config_path.write_text(json.dumps(revision_config))
    protected = [splits, artifact, artifact.with_suffix(".json"), original_freeze,
                 references / "dev/metrics.csv", references / "test/metrics.csv", config_path]
    return {"splits": splits, "artifact": artifact, "freeze": original_freeze,
            "config": revision_config_path, "references": references, "bundle": bundle,
            "protected": {str(path): file_hash(path) for path in protected}}


def prepare_run(tmp_path, baseline, name="revision"):
    root, artifacts = tmp_path / name, tmp_path / (name + "_artifacts")
    revision.prepare(root, artifacts, baseline["splits"], baseline["artifact"], baseline["freeze"],
                     baseline["config"], baseline["references"])
    return root, artifacts


def test_complete_revision_uses_cached_scores_and_preserves_originals(tmp_path, baseline):
    root, artifacts = prepare_run(tmp_path, baseline)
    manifest = revision.train(root)
    assert manifest["stage"] == "development_complete"
    assert not (root / "fair/test").exists()
    bundle = joblib.load(artifacts / "candidates.joblib")
    assert len(bundle["candidates"]) == 3
    assert bundle["test_labels_used_for_selection"] is False
    assert {**baseline["bundle"]["config"], "word_max_features": 30} == bundle["base_config"]
    training = pd.read_csv(baseline["splits"]).query("split == 'train'")
    heldout = pd.read_csv(baseline["splits"]).query("split != 'train'")
    train_words = set(" ".join(training.text).split())
    heldout_only = set(" ".join(heldout.text).split()) - train_words
    for candidate in bundle["candidates"].values():
        assert heldout_only.isdisjoint(candidate["model"].named_steps["normalize"].vocabulary_)
        assert candidate["actual_features"] <= 30
        assert set(candidate["dev_scores"]) == {"clean", "substitution", "punctuation", "repetition"}
    revision.freeze(root)
    assert revision.test(root)["stage"] == "test_complete"
    prediction = pd.read_csv(root / "fair/test/predictions.csv")
    expected_systems = {"A_original", "B_original", "C_original", "B60_t05",
                        "C60_selected", "C60_t05", "C60_lr2_t05"}
    assert set(prediction.system) == expected_systems
    assert list(prediction.columns) == revision.PREDICTION_COLUMNS
    assert not prediction.duplicated(["system", "message_id", "change_type"]).any()
    assert len(prediction) == len(heldout.query("split == 'test'")) * 7 * 4
    assert prediction.query("system in ['B60_t05', 'C60_t05', 'C60_lr2_t05']").threshold.eq(0.5).all()
    keys = ["message_id", "change_type"]
    before = prediction.query("system == 'B_original'").sort_values(keys)
    after = prediction.query("system == 'B60_t05'").sort_values(keys)
    np.testing.assert_array_equal(before.score.to_numpy(), after.score.to_numpy())
    for _, group in prediction.groupby("change_type"):
        assert group.groupby("message_id").changed.nunique().eq(1).all()
    metrics = pd.read_csv(root / "fair/test/metrics.csv")
    assert len(metrics) == 70
    for _, group in metrics.query("scope == 'matched'").groupby(["system", "change_type"]):
        assert group.n.nunique() == 1
        assert group.n_ham.nunique() == 1
    assert {path: file_hash(path) for path in baseline["protected"]} == baseline["protected"]
    assert load_bundle(baseline["artifact"])["model_id"] == baseline["bundle"]["model_id"]
    with pytest.raises(ValueError, match="already been test-evaluated"):
        revision.test(root)
    with pytest.raises(ValueError, match="not empty"):
        prepare_run(tmp_path, baseline)


def test_test_labels_cannot_change_candidate_selection(tmp_path, baseline, monkeypatch):
    first, first_artifacts = prepare_run(tmp_path, baseline, "first")
    revision.train(first)
    first_bundle = joblib.load(first_artifacts / "candidates.joblib")
    second, second_artifacts = prepare_run(tmp_path, baseline, "second")
    original_load = revision.load_splits

    def changed_test_labels(path):
        frame = original_load(path)
        mask = frame.split.eq("test")
        frame.loc[mask, "label"] = frame.loc[mask, "label"].map({"ham": "spam", "spam": "ham"})
        return frame

    monkeypatch.setattr(revision, "load_splits", changed_test_labels)
    revision.train(second)
    second_bundle = joblib.load(second_artifacts / "candidates.joblib")
    assert first_bundle["selected"] == second_bundle["selected"]
    for key in first_bundle["candidates"]:
        for condition in first_bundle["candidates"][key]["dev_scores"]:
            np.testing.assert_array_equal(first_bundle["candidates"][key]["dev_scores"][condition],
                                          second_bundle["candidates"][key]["dev_scores"][condition])


def test_freeze_is_required_and_binds_development_evidence(tmp_path, baseline):
    root, _ = prepare_run(tmp_path, baseline)
    revision.train(root)
    with pytest.raises(ValueError, match="freeze record"):
        revision.test(root)
    revision.freeze(root)
    path = root / "fair/dev/predictions.csv"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="development_files"):
        revision.test(root)
    path.write_bytes(original)
    revision.test(root)


def test_historical_metrics_reject_changed_counts_and_missing_rows(tmp_path, baseline):
    historical = baseline["references"] / "test/metrics.csv"
    frame = pd.read_csv(historical)
    modified = tmp_path / "modified.csv"
    frame.loc[0, "fp"] += 1
    frame.to_csv(modified, index=False)
    with pytest.raises(ValueError, match="confusion counts"):
        revision.verify_historical_metrics(historical, modified)
    frame.iloc[1:].to_csv(modified, index=False)
    with pytest.raises(ValueError, match="row keys"):
        revision.verify_historical_metrics(historical, modified)


def test_changed_fixed_threshold_baseline_requires_explicit_refit_protocol():
    original = {"search": [
        {"system": "B", "C": 1.0, "threshold": 0.5, "dev_mean_spam_f1": 0.95, "dev_mean_ham_fpr": 0.01},
        {"system": "B", "C": 2.0, "threshold": 0.5, "dev_mean_spam_f1": 0.94, "dev_mean_ham_fpr": 0.01},
    ], "selected": {"B": {"C": 2.0}}}
    with pytest.raises(ValueError, match="different LR C"):
        revision._baseline_fixed_threshold(original, 0.5)


def test_selection_ties_use_original_grid_order_and_threshold_policy():
    candidates = {
        "first": {"lr_c": 0.5, "dev_scores": {"clean": np.array([0.1, 0.9])}},
        "second": {"lr_c": 2.0, "dev_scores": {"clean": np.array([0.1, 0.9])}},
    }
    selected, _ = revision.select_candidate(candidates, np.array(["ham", "spam"]), [0.4, 0.5, 0.6])
    assert selected["candidate_id"] == "first"
    assert selected["threshold"] == 0.5
