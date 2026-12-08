"""Saved recovery evidence preserves pairing and separates errors from harms."""

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from backend.recovery_analysis import (EXTENSION, SYSTEMS, WITHOUT, analyze,
                                       classification_summary, load_recovery_events,
                                       recovery_intervals, verify_original_harm)


@pytest.fixture
def evidence(tmp_path):
    rows = [
        {"message_id": f"m{i}", "group_id": f"g{i // 2}", "label": "ham" if i % 2 == 0 else "spam",
         "split": "test", "text": f"held out unique message number {i}"}
        for i in range(8)
    ]
    rows.extend({"message_id": f"{split}-{label}", "group_id": f"{split}-{label}", "label": label,
                 "split": split, "text": f"unique {split} {label} source"}
                for split in ("train", "dev") for label in ("ham", "spam"))
    splits = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(splits, index=False)
    predictions, audits = [], []
    for system in SYSTEMS:
        for condition in ("clean", "ocr_like", "ocr_like_internal_space"):
            for i, row in enumerate(rows[:8]):
                # First four changed messages span all four fixed-model transitions.
                without_correct = i in (0, 1, 5, 6, 7)
                extension_correct = i in (0, 2, 5, 6, 7)
                correct = extension_correct if system == EXTENSION else without_correct
                prediction = row["label"] if correct else ("spam" if row["label"] == "ham" else "ham")
                changed = condition != "clean" and i < 5
                recovered = {"C": (0,), EXTENSION: (0, 1, 3, 4), WITHOUT: (0, 3)}[system]
                exact = changed and i in recovered
                predictions.append({"message_id": row["message_id"], "split": "test", "label": row["label"],
                                    "system": system, "change_type": condition, "prediction": prediction,
                                    "changed": changed, "threshold": .5,
                                    "model_id": "original" if system == "C" else "extension"})
                audits.append({"message_id": row["message_id"], "system": system, "change_type": condition,
                               "recovery": {"eligible": changed, "exact": exact,
                                            "outside_span_changed": changed and i == 3}})
    prediction_path = tmp_path / "predictions.csv"
    audit_path = tmp_path / "audit.jsonl.gz"
    pd.DataFrame(predictions).to_csv(prediction_path, index=False)
    with gzip.open(audit_path, "wt") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in audits)
    harm = pd.DataFrame([
        {"message_id": "dev-ham", "system": "C", "change_type": condition, "label": "ham",
         "prediction": "spam", "C_without_normalization_prediction": "ham", "normalization_harmed": True,
         "restored_original_casefold": True, "normalized_text": "UNIQUE dev ham source"}
        for condition in ("substitution", "punctuation")
    ])
    harm_path = tmp_path / "original_harm.csv"
    harm.to_csv(harm_path, index=False)
    return {"predictions": prediction_path, "audit": audit_path, "splits": splits,
            "original_harm": harm_path, "records": audits}


def test_exact_but_incorrect_does_not_imply_correction_caused_harm(evidence):
    events, master = load_recovery_events(evidence["predictions"], evidence["audit"], evidence["splits"])
    selected = events.loc[events.system.eq(EXTENSION) & events.change_type.eq("ocr_like")].set_index("message_id")
    assert len(master) == 8
    assert selected.loc["m1", "transition"] == "correct_to_wrong"
    assert selected.loc["m1", "correction_caused_harm"]
    assert selected.loc["m1", "exact_recovery_incorrect_classification"]
    assert selected.loc["m3", "transition"] == "wrong_to_wrong"
    assert selected.loc["m3", "exact_recovery_incorrect_classification"]
    assert not selected.loc["m3", "correction_caused_harm"]
    # Exact corrupted-span recovery can coexist with changes elsewhere.
    assert selected.loc["m3", "exact"] and selected.loc["m3", "outside_span_changed"]
    assert events.loc[~events.system.eq(EXTENSION), "without_prediction"].eq("").all()
    assert events.loc[~events.system.eq(EXTENSION), "transition"].eq("").all()
    assert "text" not in events


def test_cross_tab_keeps_conditions_and_event_denominators_separate(evidence):
    events, _ = load_recovery_events(evidence["predictions"], evidence["audit"], evidence["splits"])
    summary = classification_summary(events)
    fixed = summary.loc[summary.comparison.eq("fixed_model_ablation") & summary.change_type.eq("ocr_like") & summary.label.eq("all")]
    assert fixed.n_events.sum() == 5
    assert fixed.eligible_count.eq(5).all()
    assert fixed.loc[fixed.recovery_status.eq("exact_recovery"), "n_events"].sum() == 4
    exact_harm = fixed.loc[fixed.recovery_status.eq("exact_recovery") & fixed.transition.eq("correct_to_wrong")]
    assert exact_harm.n_events.item() == 1
    assert exact_harm.n_unique_messages.item() == 1
    assert exact_harm.n_groups.item() == 1
    assert set(summary.change_type) == {"ocr_like", "ocr_like_internal_space"}
    assert summary.loc[summary.comparison.eq("system_comparison"), "causal_interpretation"].eq(False).all()
    assert summary.loc[summary.comparison.eq("fixed_model_ablation"), "causal_interpretation"].eq(True).all()


def test_intervals_use_full_master_then_condition_and_label_masks(evidence):
    events, master = load_recovery_events(evidence["predictions"], evidence["audit"], evidence["splits"])
    intervals = recovery_intervals(events, master, resamples=200, seed=7)
    rows = intervals.loc[intervals.change_type.eq("ocr_like") & intervals.label.eq("all")]
    rate = rows.loc[rows.metric.eq("exact_recovery_rate") & rows.system.eq(EXTENSION)]
    assert len(rate) == 2
    assert rate.estimate.eq(4 / 5).all()
    assert rate.exact_count.eq(4).all() and rate.eligible_count.eq(5).all()
    assert rate.resampling_n_messages.eq(8).all()
    assert set(rate.unit) == {"group", "message"}
    delta = rows.loc[rows.comparison.eq("system_comparison")]
    assert delta.estimate.eq(3 / 5).all()
    assert delta.estimate_pp.eq(60).all()
    # Moving conditions and source-row order does not change deterministic draws.
    again = recovery_intervals(events.sample(frac=1, random_state=1), master.sample(frac=1, random_state=2), resamples=200, seed=7)
    pd.testing.assert_frame_equal(intervals, again)


def test_identical_recovery_flags_produce_exactly_zero_paired_intervals(evidence):
    events, master = load_recovery_events(evidence["predictions"], evidence["audit"], evidence["splits"])
    exact = events.loc[events.system.eq(EXTENSION)].set_index(["message_id", "change_type"]).exact
    for index, row in events.iterrows():
        events.at[index, "exact"] = exact.loc[(row.message_id, row.change_type)]
    intervals = recovery_intervals(events, master, resamples=100, seed=4)
    delta = intervals.loc[intervals.metric.eq("delta_exact_recovery_rate")]
    assert delta[["estimate", "ci_low", "ci_high"]].eq(0).all().all()


def test_zero_eligible_scope_is_undefined_and_not_a_zero_rate(evidence):
    events, master = load_recovery_events(evidence["predictions"], evidence["audit"], evidence["splits"])
    events.loc[events.label.eq("spam"), ["eligible", "exact"]] = False
    intervals = recovery_intervals(events, master, resamples=30)
    spam = intervals.loc[intervals.label.eq("spam")]
    assert spam.eligible_count.eq(0).all()
    assert spam[["estimate", "ci_low", "ci_high"]].isna().all().all()
    assert spam.valid_resamples.eq(0).all()


@pytest.mark.parametrize("mutation,match", [
    ("duplicate", "Duplicate prediction"),
    ("missing", "complete frozen partition"),
    ("wrong_label", "Saved labels"),
    ("different_fixed_model", "same model ID"),
    ("different_fixed_threshold", "same model ID"),
])
def test_inconsistent_saved_predictions_are_rejected(evidence, mutation, match):
    predictions = pd.read_csv(evidence["predictions"])
    if mutation == "duplicate":
        predictions = pd.concat([predictions, predictions.iloc[:1]])
    elif mutation == "missing":
        predictions = predictions.iloc[1:]
    elif mutation == "wrong_label":
        predictions.loc[0, "label"] = "spam"
    elif mutation == "different_fixed_model":
        predictions.loc[predictions.system.eq(WITHOUT), "model_id"] = "different"
    else:
        predictions.loc[predictions.system.eq(WITHOUT), "threshold"] = .4
    predictions.to_csv(evidence["predictions"], index=False)
    with pytest.raises(ValueError, match=match):
        load_recovery_events(evidence["predictions"], evidence["audit"], evidence["splits"])


@pytest.mark.parametrize("mutation,match", [("duplicate", "duplicate keys"), ("missing", "keys do not match"),
                                          ("flags", "JSON booleans"), ("eligibility", "eligible|eligibility")])
def test_invalid_audits_are_rejected(evidence, mutation, match):
    rows = evidence["records"]
    if mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "missing":
        rows = rows[1:]
    elif mutation == "flags":
        rows[0]["recovery"]["exact"] = "false"
    else:
        rows[0]["recovery"]["eligible"] = True
    with gzip.open(evidence["audit"], "wt") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)
    with pytest.raises(ValueError, match=match):
        load_recovery_events(evidence["predictions"], evidence["audit"], evidence["splits"])


def test_original_harm_validation_counts_events_and_unique_messages(evidence):
    rows, summary = verify_original_harm(evidence["original_harm"], evidence["splits"])
    assert len(rows) == summary["n_events"] == 2
    assert summary["n_unique_messages"] == summary["n_groups"] == 1
    assert summary["split"] == "dev"
    invalid = pd.read_csv(evidence["original_harm"])
    invalid.loc[0, "normalized_text"] = "unrelated text"
    invalid.to_csv(evidence["original_harm"], index=False)
    with pytest.raises(ValueError, match="does not recover"):
        verify_original_harm(evidence["original_harm"], evidence["splits"])


def test_end_to_end_preserves_inputs_records_provenance_and_refuses_overwrite(evidence, tmp_path):
    paths = {name: evidence[name] for name in ("predictions", "audit", "splits", "original_harm")}
    before = {name: path.read_bytes() for name, path in paths.items()}
    output = tmp_path / "analysis"
    manifest = analyze(**paths, output=output, resamples=40, seed=20261207)
    assert set(path.name for path in output.iterdir()) == {
        "recovery_events.csv", "recovery_classification_summary.csv", "recovery_intervals.csv", "run.json",
        "original_harm_verified.csv", "original_harm_summary.json"}
    assert manifest["original_harm"]["n_unique_messages"] == 1
    for name, payload in before.items():
        assert paths[name].read_bytes() == payload
        assert manifest["input_files"][name]["sha256"] == hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError, match="never overwritten"):
        analyze(**paths, output=output, resamples=40)
