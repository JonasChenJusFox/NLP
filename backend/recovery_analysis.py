"""Read saved OCR audits and quantify recovery separately from classification.

The fixed-model comparison isolates the additional OCR stage.  The separately
trained C-versus-C+OCR comparison describes systems and is not a causal ablation.
No model is fitted, threshold selected, or source artifact overwritten here.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend.models import load_splits


SYSTEMS = ("C", "C+OCR", "C+OCR_without_ocr")
EXTENSION, WITHOUT = SYSTEMS[1:]
KEYS = ["message_id", "system", "change_type"]
TRANSITIONS = ("correct_to_correct", "correct_to_wrong", "wrong_to_correct", "wrong_to_wrong")
COMPARISONS = (("fixed_model_ablation", WITHOUT), ("system_comparison", "C"))
DEFAULT_SEED = 20261207


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _boolean(values, name):
    parsed = values.map({True: True, False: False, "True": True, "False": False,
                         "true": True, "false": False})
    if parsed.isna().any():
        raise ValueError(f"{name} must contain explicit boolean values.")
    return parsed.astype(bool)


def _transition(before_correct, after_correct):
    return np.select(
        [before_correct & after_correct, before_correct & ~after_correct,
         ~before_correct & after_correct], TRANSITIONS[:3], default=TRANSITIONS[3])


def load_recovery_events(predictions_path, audit_path, splits_path):
    """Validate one complete partition and join audits to saved predictions.

    Every system/condition must contain the same complete partition.  Eligibility
    is shared across systems and is checked against the generator's changed mask.
    Event rows intentionally contain no source message text.
    """
    splits = load_splits(splits_path)
    predicted = pd.read_csv(predictions_path, dtype=str, keep_default_na=False)
    required = set(KEYS + ["split", "label", "prediction", "changed", "threshold", "model_id"])
    if not required.issubset(predicted):
        raise ValueError(f"Missing prediction columns: {sorted(required - set(predicted))}")
    predicted = predicted.loc[predicted.system.isin(SYSTEMS)].copy()
    if set(predicted.system) != set(SYSTEMS):
        raise ValueError("Saved predictions must include C, C+OCR and C+OCR_without_ocr.")
    if predicted.duplicated(KEYS).any():
        raise ValueError("Duplicate prediction message/system/condition keys.")
    partitions = set(predicted.split)
    if len(partitions) != 1 or not partitions.issubset({"dev", "test"}):
        raise ValueError("Recovery analysis requires exactly one dev or test partition.")
    split = next(iter(partitions))
    master = splits.loc[splits.split.eq(split), ["message_id", "group_id", "label", "split"]]
    master = master.sort_values("message_id").reset_index(drop=True)
    if not set(predicted.prediction).issubset({"ham", "spam"}):
        raise ValueError("Saved prediction labels must be ham or spam.")
    predicted["changed"] = _boolean(predicted.changed, "prediction changed")
    conditions = sorted(set(predicted.change_type))
    if "clean" not in conditions or len(conditions) < 2:
        raise ValueError("Require clean and at least one modified condition.")
    expected_ids = set(master.message_id)
    for system in SYSTEMS:
        current = predicted.loc[predicted.system.eq(system)]
        if set(current.change_type) != set(conditions):
            raise ValueError("Systems do not have identical condition coverage.")
        if current.model_id.eq("").any() or current.model_id.nunique() != 1:
            raise ValueError("Each system must have one nonempty saved model ID.")
        thresholds = pd.to_numeric(current.threshold, errors="coerce")
        if thresholds.isna().any() or thresholds.nunique() != 1 or not thresholds.between(0, 1, inclusive="neither").all():
            raise ValueError("Each system must have one valid saved threshold.")
        for condition in conditions:
            if set(current.loc[current.change_type.eq(condition), "message_id"]) != expected_ids:
                raise ValueError("Predictions must cover the complete frozen partition for every condition.")
    references = master.rename(columns={"label": "source_label", "split": "source_split"})
    predicted = predicted.merge(references, on="message_id", validate="many_to_one")
    if not predicted.label.eq(predicted.source_label).all() or not predicted.split.eq(predicted.source_split).all():
        raise ValueError("Saved labels or partition differ from frozen splits.")
    predicted = predicted.drop(columns=["source_label", "source_split"])
    extension = predicted.loc[predicted.system.eq(EXTENSION)].set_index(["message_id", "change_type"])
    without = predicted.loc[predicted.system.eq(WITHOUT)].set_index(["message_id", "change_type"])
    without = without.reindex(extension.index)
    if not extension.model_id.eq(without.model_id).all() or not pd.to_numeric(extension.threshold).eq(pd.to_numeric(without.threshold)).all():
        raise ValueError("Fixed-model predictions must use the same model ID and threshold.")
    records = []
    opener = gzip.open if Path(audit_path).suffix == ".gz" else open
    with opener(audit_path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                entry = json.loads(line)
                recovery = entry["recovery"]
                flags = {name: recovery[name] for name in ("eligible", "exact", "outside_span_changed")}
                if any(type(value) is not bool for value in flags.values()):
                    raise ValueError("recovery flags must be JSON booleans")
                if flags["exact"] and not flags["eligible"]:
                    raise ValueError("exact recovery requires eligibility")
                if entry["system"] not in SYSTEMS:
                    raise ValueError("unexpected audited system")
                records.append({key: entry[key] for key in KEYS} | flags)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid recovery audit at line {line_number}: {error}") from error
    audited = pd.DataFrame(records)
    if audited.empty or audited.duplicated(KEYS).any():
        raise ValueError("Recovery audit is empty or contains duplicate keys.")
    events = predicted.merge(audited, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not events._merge.eq("both").all():
        raise ValueError("Audit and prediction keys do not match exactly.")
    events = events.drop(columns="_merge")
    if not events.eligible.eq(events.changed).all():
        raise ValueError("Recovery eligibility does not match the saved changed mask.")
    if events.loc[events.change_type.eq("clean"), "eligible"].any():
        raise ValueError("Clean messages cannot contain experimentally corrupted spans.")
    if events.groupby(["message_id", "change_type"]).eligible.nunique().gt(1).any():
        raise ValueError("Recovery eligibility differs between systems.")
    baseline = events.loc[events.system.eq(WITHOUT), ["message_id", "change_type", "prediction"]]
    baseline = baseline.rename(columns={"prediction": "without_prediction"})
    events = events.merge(baseline, on=["message_id", "change_type"], validate="many_to_one")
    is_extension = events.system.eq(EXTENSION)
    events["classification_correct"] = events.prediction.eq(events.label)
    before_correct = events.without_prediction.eq(events.label)
    transitions = _transition(before_correct.to_numpy(), events.classification_correct.to_numpy())
    events["transition"] = np.where(is_extension, transitions, "")
    events["correction_caused_harm"] = is_extension & before_correct & ~events.classification_correct
    events["exact_recovery_incorrect_classification"] = events.eligible & events.exact & ~events.classification_correct
    events.loc[~is_extension, "without_prediction"] = ""
    events["reference_system"] = np.where(is_extension, WITHOUT, "")
    columns = ["message_id", "group_id", "split", "label", "system", "change_type", "model_id", "threshold",
               "eligible", "exact", "outside_span_changed", "prediction", "classification_correct",
               "reference_system", "without_prediction", "transition", "correction_caused_harm",
               "exact_recovery_incorrect_classification"]
    return events[columns].sort_values(KEYS).reset_index(drop=True), master


def classification_summary(events):
    """Cross-tab C+OCR recovery with four before/after classification outcomes."""
    output = []
    for condition in sorted(set(events.change_type) - {"clean"}):
        after = events.loc[events.system.eq(EXTENSION) & events.change_type.eq(condition)].set_index("message_id")
        for comparison, reference_system in COMPARISONS:
            before = events.loc[events.system.eq(reference_system) & events.change_type.eq(condition)].set_index("message_id").reindex(after.index)
            transitions = _transition(before.prediction.eq(before.label).to_numpy(), after.classification_correct.to_numpy())
            for label in ("all", "ham", "spam"):
                label_mask = np.ones(len(after), dtype=bool) if label == "all" else after.label.eq(label).to_numpy()
                eligible = after.eligible.to_numpy() & label_mask
                for exact in (True, False):
                    for transition in TRANSITIONS:
                        selected = after.loc[eligible & after.exact.eq(exact).to_numpy() & (transitions == transition)]
                        output.append({"comparison": comparison, "system": EXTENSION,
                                       "reference_system": reference_system, "change_type": condition,
                                       "label": label, "scope": "matched", "recovery_system": EXTENSION,
                                       "recovery_status": "exact_recovery" if exact else "not_recovered",
                                       "transition": transition, "n_events": len(selected),
                                       "n_unique_messages": selected.index.nunique(), "n_groups": selected.group_id.nunique(),
                                       "eligible_count": int(eligible.sum()),
                                       "causal_interpretation": comparison == "fixed_model_ablation"})
    return pd.DataFrame(output)


def recovery_intervals(events, master, *, resamples=10000, seed=DEFAULT_SEED, units=("group", "message")):
    """Resample the full message master before applying condition/label masks."""
    from backend.bootstrap import iter_bootstrap_totals

    if type(resamples) is not int or resamples < 1:
        raise ValueError("resamples must be a positive integer.")
    if not units or set(units) - {"group", "message"} or len(set(units)) != len(units):
        raise ValueError("units must contain unique group and/or message choices.")
    contributions, specifications = [], []
    for condition in sorted(set(events.change_type) - {"clean"}):
        systems = {system: events.loc[events.system.eq(system) & events.change_type.eq(condition)]
                   .set_index("message_id").reindex(master.message_id) for system in SYSTEMS}
        for label in ("all", "ham", "spam"):
            label_mask = np.ones(len(master), dtype=bool) if label == "all" else master.label.eq(label).to_numpy()
            mask = systems[EXTENSION].eligible.to_numpy() & label_mask
            denominator_index = len(contributions)
            contributions.append(mask.astype(float))
            success_indices = {}
            for system in SYSTEMS:
                success_indices[system] = len(contributions)
                contributions.append((mask & systems[system].exact.to_numpy()).astype(float))
            for system in SYSTEMS:
                specifications.append({"metric": "exact_recovery_rate", "comparison": "system_rate",
                                       "system": system, "reference_system": "", "change_type": condition,
                                       "label": label, "denominator_index": denominator_index,
                                       "after_index": success_indices[system], "before_index": None,
                                       "n_groups": master.loc[mask, "group_id"].nunique()})
            for comparison, reference_system in COMPARISONS:
                specifications.append({"metric": "delta_exact_recovery_rate", "comparison": comparison,
                                       "system": EXTENSION, "reference_system": reference_system,
                                       "change_type": condition, "label": label,
                                       "denominator_index": denominator_index, "after_index": success_indices[EXTENSION],
                                       "before_index": success_indices[reference_system],
                                       "n_groups": master.loc[mask, "group_id"].nunique()})
    matrix = np.column_stack(contributions)
    observed = matrix.sum(axis=0)
    records = []
    for unit in units:
        samples = [[] for _ in specifications]
        for totals in iter_bootstrap_totals(matrix, master.group_id.to_numpy(), message_ids=master.message_id.to_numpy(),
                                           unit=unit, resamples=resamples, seed=seed):
            for index, specification in enumerate(specifications):
                denominator = totals[:, specification["denominator_index"]]
                numerator = totals[:, specification["after_index"]].copy()
                if specification["before_index"] is not None:
                    numerator -= totals[:, specification["before_index"]]
                ratio = np.divide(numerator, denominator, out=np.full(len(totals), np.nan), where=denominator > 0)
                samples[index].append(ratio)
        for specification, chunks in zip(specifications, samples):
            denominator = int(observed[specification["denominator_index"]])
            after = int(observed[specification["after_index"]])
            before = int(observed[specification["before_index"]]) if specification["before_index"] is not None else None
            difference = after - before if before is not None else None
            estimate = (difference if before is not None else after) / denominator if denominator else None
            values = np.concatenate(chunks) if chunks else np.array([], dtype=float)
            finite = values[np.isfinite(values)]
            low, high = np.quantile(finite, [.025, .975]).tolist() if len(finite) else (None, None)
            public = {key: value for key, value in specification.items() if not key.endswith("_index")}
            records.append({**public, "scope": "matched", "unit": unit,
                            "analysis_role": "primary" if unit == "group" else "sensitivity",
                            "exact_count": after, "reference_exact_count": before,
                            "delta_exact_count": difference, "eligible_count": denominator,
                            "estimate": estimate, "ci_low": low, "ci_high": high,
                            "estimate_percent": estimate * 100 if estimate is not None and before is None else None,
                            "estimate_pp": estimate * 100 if estimate is not None and before is not None else None,
                            "confidence_level": .95, "interval_method": "percentile", "resamples": resamples,
                            "valid_resamples": len(finite), "seed": seed,
                            "resampling_n_messages": len(master), "resampling_n_groups": master.group_id.nunique()})
    return pd.DataFrame(records)


def verify_original_harm(path, splits_path):
    """Validate the saved development diagnosis without calling it test evidence."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"message_id", "system", "change_type", "label", "prediction", "normalization_harmed", "normalized_text",
                "C_without_normalization_prediction", "restored_original_casefold"}
    if not required.issubset(frame) or frame.empty or frame.duplicated(["message_id", "change_type"]).any():
        raise ValueError("Original harmful-outcome evidence is incomplete, empty or duplicated.")
    harmed = _boolean(frame.normalization_harmed, "normalization_harmed")
    restored = _boolean(frame.restored_original_casefold, "restored_original_casefold")
    if not frame.system.eq("C").all() or not harmed.all() or not restored.all():
        raise ValueError("Original rows must be harmful fixed-C outcomes with recorded exact restoration.")
    if not frame.C_without_normalization_prediction.eq(frame.label).all() or frame.prediction.eq(frame.label).any():
        raise ValueError("Original harm must be correct before and incorrect after normalization.")
    if not set(frame.prediction).issubset({"ham", "spam"}):
        raise ValueError("Original saved prediction labels must be ham or spam.")
    splits = load_splits(splits_path)
    reference = splits[["message_id", "group_id", "label", "split", "text"]].rename(columns={"label": "source_label", "text": "source_text"})
    frame = frame.merge(reference, on="message_id", how="left", validate="many_to_one")
    if not frame.split.eq("dev").all() or not frame.label.eq(frame.source_label).all():
        raise ValueError("Original harmful-outcome evidence must match frozen development rows.")
    if not frame.normalized_text.str.casefold().eq(frame.source_text.str.casefold()).all():
        raise ValueError("Original normalized text does not recover the source text under case folding.")
    keep = ["message_id", "group_id", "split", "change_type", "label", "prediction",
            "C_without_normalization_prediction", "normalization_harmed", "restored_original_casefold"]
    frame = frame[keep].sort_values(["message_id", "change_type"]).reset_index(drop=True)
    summary = {"n_events": len(frame), "n_unique_messages": frame.message_id.nunique(), "n_groups": frame.group_id.nunique(),
               "exact_restored_events": int(restored.sum()), "split": "dev",
               "interpretation": "Development-only harmful outcomes; message-condition events are not independent messages or net benefit.",
               "by_condition_and_label": frame.groupby(["change_type", "label"]).size().rename("n_events").reset_index().to_dict("records")}
    return frame, summary


def analyze(predictions, audit, splits, output, *, resamples=10000, seed=DEFAULT_SEED,
            units=("group", "message"), original_harm=None):
    """Write a new analysis directory while preserving all frozen inputs."""
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory; existing evidence is never overwritten.")
    paths = {"predictions": Path(predictions), "audit": Path(audit), "splits": Path(splits)}
    if original_harm is not None:
        paths["original_harm"] = Path(original_harm)
    input_hashes = {name: _hash(path) for name, path in paths.items()}
    events, master = load_recovery_events(predictions, audit, splits)
    summary = classification_summary(events)
    intervals = recovery_intervals(events, master, resamples=resamples, seed=seed, units=units)
    harm = verify_original_harm(original_harm, splits) if original_harm is not None else None
    if input_hashes != {name: _hash(path) for name, path in paths.items()}:
        raise ValueError("Recovery analysis inputs changed while reading.")
    output.mkdir(parents=True, exist_ok=True)
    events.to_csv(output / "recovery_events.csv", index=False)
    summary.to_csv(output / "recovery_classification_summary.csv", index=False)
    intervals.to_csv(output / "recovery_intervals.csv", index=False)
    if harm:
        harm[0].to_csv(output / "original_harm_verified.csv", index=False)
        (output / "original_harm_summary.json").write_text(json.dumps(harm[1], indent=2) + "\n", encoding="utf-8")
    manifest = {"schema_version": 1, "analysis": "saved_predictions_and_normalization_audit",
                "split": master.split.iloc[0], "n_messages": len(master), "n_groups": master.group_id.nunique(),
                "resamples": resamples, "seed": seed, "units": list(units),
                "input_files": {name: {"path": str(path.resolve()), "sha256": input_hashes[name]} for name, path in paths.items()},
                "analysis_code_sha256": _hash(__file__),
                "bootstrap_code_sha256": _hash(Path(__file__).with_name("bootstrap.py")),
                "output_sha256": {path.name: _hash(path) for path in sorted(output.iterdir()) if path.is_file()},
                "definitions": {
                    "exact": "Exact recovery of the recorded corrupted source span, not guaranteed whole-message recovery.",
                    "outside_span_changed": "Additional content outside the corrupted span was modified; can coexist with exact span recovery.",
                    "classification_summary": "Eligible changed messages only, separated by condition and source label; recovery status refers to C+OCR.",
                    "fixed_model_ablation": "C+OCR versus C+OCR_without_ocr, using the same model ID and threshold; only this comparison isolates the additional OCR stage.",
                    "system_comparison": "Separately trained C+OCR versus C; descriptive prediction transitions are not a causal ablation.",
                    "exact_recovery_incorrect_classification": "Exact restoration and an incorrect after-prediction; does not imply correction caused an error.",
                    "correction_caused_harm": "Fixed model was correct without the additional OCR stage and wrong with it; may occur with or without exact recovery.",
                    "resampling": "Sample the complete frozen message partition, preserving paired systems and conditions, then apply condition-specific eligibility and label masks.",
                    "intervals": "95% percentile intervals; group bootstrap is primary, message bootstrap is a sensitivity analysis. Undefined denominators are blank.",
                    "uncertainty_scope": "Conditional on the fitted models and this split; does not estimate training-seed or split uncertainty.",
                    "test_status": "Post-hoc analysis of existing follow-up evidence on a previously evaluated test set; no new blind evaluation."}}
    if harm:
        manifest["original_harm"] = harm[1]
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--units", nargs="+", choices=("group", "message"), default=["group", "message"])
    parser.add_argument("--original-harm", type=Path)
    result = analyze(**vars(parser.parse_args()))
    print(json.dumps({key: result[key] for key in ("split", "n_messages", "n_groups", "resamples", "seed", "units")}, indent=2))


if __name__ == "__main__":
    main()
