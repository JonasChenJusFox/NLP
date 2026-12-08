"""Statistical validation on synthetic predictions, never research scores."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from backend.bootstrap import (analyze, iter_bootstrap_totals, percentile_interval,
                               rates_from_confusion)


@pytest.fixture
def prediction_files(tmp_path):
    labels = ["ham", "ham", "ham", "spam", "spam", "spam", "ham", "spam"]
    groups = ["g0", "g0", "g1", "g2", "g3", "g3", "g4", "g5"]
    splits = pd.DataFrame({"message_id": [f"m{i}" for i in range(8)], "label": labels,
                           "split": "test", "group_id": groups})
    clean = labels.copy()
    clean[2], clean[4] = "spam", "ham"
    changed = [False, True, False, True, True, True, True, False]
    rows = []
    for system in ("A", "C"):
        for condition in ("clean", "substitution"):
            predicted = clean.copy()
            if condition != "clean" and system == "A":
                predicted[3], predicted[6] = "ham", "spam"
            for i, row in splits.iterrows():
                rows.append({"message_id": row.message_id, "split": "test", "label": row.label,
                             "system": system, "change_type": condition, "prediction": predicted[i],
                             "score": 0.9 if predicted[i] == "spam" else 0.1, "threshold": 0.5,
                             "changed": False if condition == "clean" else changed[i],
                             "model_id": "fixture_" + system})
    predictions = pd.DataFrame(rows)
    prediction_path, split_path = tmp_path / "predictions.csv", tmp_path / "splits.csv"
    predictions.to_csv(prediction_path, index=False)
    splits.to_csv(split_path, index=False)
    return prediction_path, split_path, predictions, splits


def test_point_estimates_matched_denominators_and_immutable_inputs(prediction_files, tmp_path):
    predictions, splits, _, _ = prediction_files
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (predictions, splits)}
    output = tmp_path / "analysis"
    manifest = analyze(predictions, splits, output, resamples=200, seed=7)
    metrics = pd.read_csv(output / "metric_intervals.csv")
    contrasts = pd.read_csv(output / "contrast_intervals.csv")
    selected = metrics.query("unit == 'group' and system == 'A' and scope == 'matched' and text_version == 'modified'")
    assert selected.n_messages.eq(5).all()
    assert selected.n_groups.eq(4).all()
    assert selected.n_ham.eq(2).all()
    assert selected.set_index("metric").estimate.to_dict() == {"spam_f1": 0.4, "ham_fpr": 0.5}
    robustness = contrasts.query("unit == 'group' and system == 'A' and scope == 'matched' and comparison_kind == 'within_system_robustness'")
    assert robustness.set_index("metric").estimate.to_dict() == {"spam_f1": -0.4, "ham_fpr": 0.5}
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before} == before
    assert set(metrics.unit) == {"group", "message"}
    assert metrics.valid_resamples.le(200).all()
    assert manifest["n_messages"] == 8 and manifest["n_groups"] == 6
    assert manifest["resamples"] == 200 and manifest["seed"] == 7
    assert "raw rates" in manifest["value_units"]
    assert "equivalence" in " ".join(manifest["limitations"])
    assert json.loads((output / "analysis_manifest.json").read_text())["run_id"] == manifest["run_id"]


def test_identical_predictions_have_exact_zero_paired_intervals(prediction_files, tmp_path):
    path, splits, predictions, _ = prediction_files
    clean = predictions.query("system == 'A' and change_type == 'clean'").set_index("message_id")
    for column in ("prediction", "score"):
        predictions[column] = predictions.message_id.map(clean[column])
    predictions.to_csv(path, index=False)
    analyze(path, splits, tmp_path / "same", resamples=200, seed=19)
    contrasts = pd.read_csv(tmp_path / "same/contrast_intervals.csv")
    assert contrasts[["estimate", "ci_low", "ci_high"]].eq(0).all().all()


def test_input_order_and_batch_size_do_not_change_intervals(prediction_files, tmp_path):
    path, splits_path, predictions, splits = prediction_files
    analyze(path, splits_path, tmp_path / "ordered", resamples=150, seed=123, batch_size=17)
    predictions.sample(frac=1, random_state=7).to_csv(path, index=False)
    splits.sample(frac=1, random_state=8).to_csv(splits_path, index=False)
    analyze(path, splits_path, tmp_path / "shuffled", resamples=150, seed=123, batch_size=40)
    for filename in ("metric_intervals.csv", "contrast_intervals.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "ordered" / filename),
                                      pd.read_csv(tmp_path / "shuffled" / filename))


def test_cluster_draw_keeps_group_members_together_with_repeated_weights():
    values = np.eye(3)
    group_draws = np.concatenate(list(iter_bootstrap_totals(values, ["g1", "g1", "g2"],
                                                           message_ids=["a", "b", "c"], unit="group",
                                                           resamples=100, seed=44, batch_size=11)))
    np.testing.assert_array_equal(group_draws[:, 0], group_draws[:, 1])
    np.testing.assert_array_equal(group_draws[:, 0] + group_draws[:, 2], np.full(100, 2))
    assert set(group_draws[:, 0]) == {0, 1, 2}
    assert set(group_draws.sum(axis=1)) == {2, 3, 4}
    message_draws = np.concatenate(list(iter_bootstrap_totals(values, ["g1", "g1", "g2"], unit="message",
                                                             resamples=100, seed=44)))
    np.testing.assert_array_equal(message_draws.sum(axis=1), np.full(100, 3))
    assert np.any(message_draws[:, 0] != message_draws[:, 1])


def test_metrics_undefined_denominators_and_finite_interval_count():
    values = rates_from_confusion([[0, 0, 0, 0], [0, 0, 0, 2], [3, 0, 0, 0], [1, 1, 1, 2]])
    assert np.isnan(values[0]).all()
    assert values[1, 0] == 1 and np.isnan(values[1, 1])
    np.testing.assert_array_equal(values[2], [0, 0])
    np.testing.assert_allclose(values[3], [2 / 3, 0.5])
    assert percentile_interval([np.nan, np.nan]) == {"ci_low": None, "ci_high": None, "valid_resamples": 0}
    assert percentile_interval([0, 0, np.nan])["valid_resamples"] == 2


def test_empty_matched_scope_stays_undefined(prediction_files, tmp_path):
    path, splits, predictions, _ = prediction_files
    predictions["changed"] = False
    predictions.to_csv(path, index=False)
    analyze(path, splits, tmp_path / "empty", resamples=40, units="group")
    metrics = pd.read_csv(tmp_path / "empty/metric_intervals.csv")
    matched = metrics.query("scope == 'matched'")
    assert matched.n_messages.eq(0).all()
    assert matched.n_groups.eq(0).all()
    assert matched[["estimate", "ci_low", "ci_high"]].isna().all().all()
    assert matched.valid_resamples.eq(0).all()


@pytest.mark.parametrize("mutation,match", [
    ("duplicate", "Duplicate prediction"),
    ("missing_id", "missing held-out"),
    ("unknown_id", "unknown or non-held-out"),
    ("label", "conflict"),
    ("mask", "changed mask"),
    ("clean_changed", "Clean predictions"),
    ("model", "multiple model IDs"),
    ("score", "score >= threshold"),
    ("missing_condition", "same conditions"),
    ("bad_changed", "explicit true/false"),
])
def test_invalid_pairing_and_provenance_are_rejected(prediction_files, tmp_path, mutation, match):
    path, splits, predictions, _ = prediction_files
    if mutation == "duplicate":
        predictions = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    elif mutation == "missing_id":
        predictions = predictions.drop(index=0)
    elif mutation == "unknown_id":
        predictions.loc[0, "message_id"] = "not_in_test"
    elif mutation == "label":
        predictions.loc[0, "label"] = "spam"
    elif mutation == "mask":
        predictions.loc[8, "changed"] = True
    elif mutation == "clean_changed":
        predictions.loc[0, "changed"] = True
    elif mutation == "model":
        predictions.loc[0, "model_id"] = "different"
    elif mutation == "score":
        predictions.loc[0, "score"] = 0.8
    elif mutation == "missing_condition":
        predictions = predictions.loc[~(predictions.system.eq("A") & predictions.change_type.eq("substitution"))]
    elif mutation == "bad_changed":
        predictions["changed"] = predictions.changed.astype(str)
        predictions.loc[0, "changed"] = "maybe"
    predictions.to_csv(path, index=False)
    with pytest.raises(ValueError, match=match):
        analyze(path, splits, tmp_path / "invalid", resamples=20, units="group")
    assert not (tmp_path / "invalid").exists()


def test_cross_partition_groups_are_rejected(prediction_files, tmp_path):
    path, splits_path, _, splits = prediction_files
    extra = {"message_id": "training", "label": "ham", "split": "train", "group_id": "g0"}
    pd.concat([splits, pd.DataFrame([extra])], ignore_index=True).to_csv(splits_path, index=False)
    with pytest.raises(ValueError, match="cross partitions"):
        analyze(path, splits_path, tmp_path / "leak", resamples=20)


def test_explicit_contrasts_filters_and_metadata(prediction_files, tmp_path):
    path, splits, predictions, _ = prediction_files
    predictions["system"] = predictions.system.map({"A": "without", "C": "with"})
    predictions["model_id"] = "shared_fixed_model"
    predictions.to_csv(path, index=False)
    contrasts_path = tmp_path / "contrasts.json"
    contrasts_path.write_text(json.dumps([{"left": "with", "right": "without", "name": "stage_effect",
                                         "comparison_kind": "fixed_model_ablation", "change_types": ["substitution"],
                                         "scopes": ["matched"], "text_versions": ["modified"]}]))
    analyze(path, splits, tmp_path / "filtered", resamples=40, units="message", contrasts=contrasts_path)
    contrast = pd.read_csv(tmp_path / "filtered/contrast_intervals.csv").query("contrast_id == 'stage_effect'")
    assert len(contrast) == 2
    assert contrast.left.eq("with").all() and contrast.right.eq("without").all()
    assert contrast.comparison_kind.eq("fixed_model_ablation").all()
    assert contrast.delta_definition.eq("left minus right").all()
    assert contrast.set_index("metric").estimate.to_dict() == {"spam_f1": 0.4, "ham_fpr": -0.5}
    with pytest.raises(ValueError, match="Unknown system"):
        analyze(path, splits, tmp_path / "unknown", resamples=10, contrasts=[{"left": "missing", "right": "with"}])


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("mismatch,match", [("model", "same model_id"),
                                            ("threshold", "same threshold"),
                                            ("missing_threshold", "explicit threshold"),
                                            ("base_system", "same explicit base_system")])
def test_fixed_model_names_require_shared_model_and_threshold(prediction_files, tmp_path,
                                                              automatic, mismatch, match):
    path, splits, predictions, _ = prediction_files
    left, right = ("C+OCR", "C+OCR_without_ocr") if automatic else ("with", "without")
    predictions["system"] = predictions.system.map({"A": right, "C": left})
    predictions["model_id"] = "shared_fixed_model"
    if mismatch == "model":
        predictions.loc[predictions.system.eq(right), "model_id"] = "different_fitted_model"
    elif mismatch == "threshold":
        predictions.loc[predictions.system.eq(right), "threshold"] = 0.6
    elif mismatch == "missing_threshold":
        predictions = predictions.drop(columns="threshold")
    elif mismatch == "base_system":
        predictions["base_system"] = predictions.system.map({left: "C", right: "B"})
    predictions.to_csv(path, index=False)
    contrasts = None if automatic else [{"left": left, "right": right, "comparison_kind": "fixed_model_ablation"}]
    with pytest.raises(ValueError, match=match):
        analyze(path, splits, tmp_path / "invalid_fixed", resamples=20, units="group", contrasts=contrasts)
    assert not (tmp_path / "invalid_fixed").exists()


def test_automatic_ocr_ablation_accepts_verified_shared_metadata(prediction_files, tmp_path):
    path, splits, predictions, _ = prediction_files
    predictions["system"] = predictions.system.map({"A": "C+OCR_without_ocr", "C": "C+OCR"})
    predictions["model_id"] = "shared_fixed_model"
    predictions["base_system"] = "C+OCR"
    predictions.to_csv(path, index=False)
    analyze(path, splits, tmp_path / "verified_fixed", resamples=40, units="group")
    contrasts = pd.read_csv(tmp_path / "verified_fixed/contrast_intervals.csv")
    fixed = contrasts.query("comparison_kind == 'fixed_model_ablation'")
    assert len(fixed) == 8
    assert fixed.left.eq("C+OCR").all() and fixed.right.eq("C+OCR_without_ocr").all()
    assert fixed.left_model_id.eq(fixed.right_model_id).all()


def test_output_must_be_new_and_cli_runs(prediction_files, tmp_path):
    path, splits, _, _ = prediction_files
    output = tmp_path / "cli"
    result = subprocess.run([sys.executable, "-m", "backend.bootstrap", "--predictions", str(path),
                             "--splits", str(splits), "--output", str(output), "--resamples", "20",
                             "--unit", "group"], capture_output=True, text=True, check=True)
    assert "Saved paired bootstrap" in result.stdout
    with pytest.raises(ValueError, match="not empty"):
        analyze(path, splits, output, resamples=20)


@pytest.mark.parametrize("kwargs", [{"resamples": 0}, {"batch_size": 0}, {"unit": "row"},
                                     {"message_ids": ["a", "a"]}])
def test_bootstrap_engine_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        list(iter_bootstrap_totals([[1], [2]], ["g1", "g2"], **kwargs))
