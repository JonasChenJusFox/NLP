"""Paired uncertainty estimates from saved predictions, without refitting models.

The main analysis samples complete related-message groups. Message sampling is
available as a sensitivity analysis. Every system and text version shares the
same draw, and matched estimates retain each condition's fixed changed-ID mask.
All exported values use raw rates; multiply by 100 for percentages or pp.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_SEED = 20261207
METRICS = ("spam_f1", "ham_fpr")
REQUIRED_PREDICTIONS = {"message_id", "label", "system", "change_type", "prediction", "changed", "model_id"}
REQUIRED_SPLITS = {"message_id", "label", "split", "group_id"}


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def iter_bootstrap_totals(contributions, group_ids, *, message_ids=None, unit="group",
                          resamples=10000, seed=DEFAULT_SEED, batch_size=128):
    """Yield batches of jointly resampled sums for arbitrary per-message columns.

    ``contributions`` is an (n_messages, n_statistics) finite numeric matrix.
    Group sampling first sums its rows by group, then samples the same number of
    groups with replacement. All statistic columns share each draw. Supplying
    unique ``message_ids`` makes both sampling modes invariant to row ordering.
    Callers can derive ratios and paired differences from each yielded matrix.
    """
    _positive_integer(resamples, "resamples")
    _positive_integer(batch_size, "batch_size")
    if unit not in {"group", "message"}:
        raise ValueError("unit must be group or message.")
    values = np.asarray(contributions, dtype=np.float64)
    groups = np.asarray(group_ids, dtype=str)
    if values.ndim != 2 or not len(values) or groups.shape != (len(values),):
        raise ValueError("contributions must have one nonempty row per group_ids entry.")
    if not np.isfinite(values).all() or np.any(groups == ""):
        raise ValueError("contributions must be finite and group IDs must not be empty.")
    if message_ids is not None:
        ids = np.asarray(message_ids, dtype=str)
        if ids.shape != groups.shape or len(np.unique(ids)) != len(ids) or np.any(ids == ""):
            raise ValueError("message_ids must be unique, nonempty, and align with contributions.")
        order = np.argsort(ids, kind="stable")
        values, groups = values[order], groups[order]
    if unit == "group":
        names, inverse = np.unique(groups, return_inverse=True)
        aggregated = np.zeros((len(names), values.shape[1]), dtype=np.float64)
        np.add.at(aggregated, inverse, values)
    else:
        aggregated = values
    n_units = len(aggregated)
    probabilities = np.full(n_units, 1.0 / n_units, dtype=np.float64)
    rng = np.random.default_rng(seed)
    for start in range(0, resamples, batch_size):
        size = min(batch_size, resamples - start)
        weights = rng.multinomial(n_units, probabilities, size=size)
        yield weights.astype(np.float64) @ aggregated


def percentile_interval(values):
    """Return the pointwise 95% percentile interval and finite-draw count."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"ci_low": None, "ci_high": None, "valid_resamples": 0}
    low, high = np.percentile(finite, [2.5, 97.5])
    return {"ci_low": float(low), "ci_high": float(high), "valid_resamples": len(finite)}


def rates_from_confusion(counts):
    """Compute F1/FPR from (..., 4) arrays ordered TN, FP, FN, TP.

    Nonempty samples with no positive labels or predictions have F1=0, matching
    the frozen evaluator's zero_division=0. Empty samples and ham-free FPR are
    undefined; they remain NaN and are excluded from percentile calculations.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.ndim < 1 or counts.shape[-1] != 4:
        raise ValueError("Confusion counts must end in TN, FP, FN, TP.")
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    numerator, denominator = 2 * tp, 2 * tp + fp + fn
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    f1 = np.where(tn + fp + fn + tp > 0, f1, np.nan)
    fpr = np.divide(fp, tn + fp, out=np.full_like(fp, np.nan), where=tn + fp != 0)
    return np.stack((f1, fpr), axis=-1)


def _read_inputs(predictions_path, splits_path, split):
    predictions = pd.read_csv(predictions_path, dtype=str, keep_default_na=False)
    splits = pd.read_csv(splits_path, dtype=str, keep_default_na=False)
    if not REQUIRED_PREDICTIONS.issubset(predictions.columns):
        missing = sorted(REQUIRED_PREDICTIONS - set(predictions.columns))
        raise ValueError(f"Predictions are missing columns: {missing}.")
    if not REQUIRED_SPLITS.issubset(splits.columns):
        raise ValueError("Splits need message_id, label, split, and group_id.")
    if predictions.empty or splits.empty:
        raise ValueError("Predictions and splits must not be empty.")
    if predictions[list(REQUIRED_PREDICTIONS)].eq("").any().any():
        raise ValueError("Prediction key, label, changed, and model fields must not be empty.")
    if splits[list(REQUIRED_SPLITS)].eq("").any().any() or splits.message_id.duplicated().any():
        raise ValueError("Split IDs must be unique and required split fields must not be empty.")
    if not set(splits.label).issubset({"ham", "spam"}):
        raise ValueError("Split labels must be ham or spam.")
    if splits.groupby("group_id").split.nunique().gt(1).any():
        raise ValueError("Related-message groups must not cross partitions.")
    master = splits.loc[splits.split.eq(split)].sort_values("message_id", kind="stable").reset_index(drop=True)
    if master.empty:
        raise ValueError(f"No messages in {split} partition.")
    if "split" in predictions and not predictions.split.eq(split).all():
        raise ValueError("All predictions must belong to the requested split.")
    if not set(predictions.label).issubset({"ham", "spam"}) or not set(predictions.prediction).issubset({"ham", "spam"}):
        raise ValueError("Prediction labels and predictions must be ham or spam.")
    if predictions.duplicated(["message_id", "system", "change_type"]).any():
        raise ValueError("Duplicate prediction ID/system/condition keys; use unique system aliases for different runs.")
    expected_ids = set(master.message_id)
    if not set(predictions.message_id).issubset(expected_ids):
        raise ValueError("Predictions contain unknown or non-held-out message IDs.")
    labels = master.set_index("message_id").label
    if not predictions.label.eq(predictions.message_id.map(labels)).all():
        raise ValueError("Prediction labels conflict with the frozen split labels.")
    changed = predictions.changed.str.strip().str.lower()
    if not set(changed).issubset({"true", "false", "1", "0"}):
        raise ValueError("changed must contain explicit true/false or 1/0 values.")
    predictions["changed"] = changed.isin({"true", "1"})
    if predictions.loc[predictions.change_type.eq("clean"), "changed"].any():
        raise ValueError("Clean predictions cannot have changed=True.")
    if predictions.groupby(["message_id", "change_type"]).changed.nunique().gt(1).any():
        raise ValueError("The changed mask must agree across systems for each message and condition.")
    condition_sets = []
    for system, records in predictions.groupby("system", sort=True):
        if records.model_id.nunique() != 1:
            raise ValueError(f"System {system} has multiple model IDs; assign distinct system aliases.")
        if "threshold" in records and records.threshold.nunique() != 1:
            raise ValueError(f"System {system} changes threshold across messages or conditions.")
        conditions = set(records.change_type)
        if "clean" not in conditions:
            raise ValueError(f"System {system} is missing clean predictions.")
        condition_sets.append(conditions)
        for condition, subset in records.groupby("change_type", sort=True):
            if set(subset.message_id) != expected_ids:
                raise ValueError(f"System {system}/{condition} is missing held-out message IDs.")
    if any(values != condition_sets[0] for values in condition_sets[1:]):
        raise ValueError("Every system must contain the same conditions; a system/condition is missing.")
    for column in ("score", "threshold"):
        if column in predictions:
            numeric = pd.to_numeric(predictions[column], errors="coerce")
            lower = numeric.ge(0) if column == "score" else numeric.gt(0)
            upper = numeric.le(1) if column == "score" else numeric.lt(1)
            if not (np.isfinite(numeric) & lower & upper).all():
                raise ValueError(f"{column} must contain finite probabilities in its valid range.")
            predictions[column] = numeric
    if {"score", "threshold"}.issubset(predictions.columns):
        expected = np.where(predictions.score.to_numpy() >= predictions.threshold.to_numpy(), "spam", "ham")
        if not np.array_equal(expected, predictions.prediction.to_numpy()):
            raise ValueError("Saved predictions do not match score >= threshold.")
    return predictions, master


def _context_contributions(predictions, master):
    contexts, columns = [], []
    is_spam = master.label.eq("spam").to_numpy()
    group_ids = master.group_id.to_numpy()
    for system, records in predictions.groupby("system", sort=True):
        by_condition = {name: rows.set_index("message_id").loc[master.message_id]
                        for name, rows in records.groupby("change_type", sort=True)}
        clean = by_condition["clean"].prediction.eq("spam").to_numpy()
        for condition in sorted(by_condition, key=lambda name: (name != "clean", name)):
            rows = by_condition[condition]
            modified = rows.prediction.eq("spam").to_numpy()
            scopes = [("full", "clean" if condition == "clean" else "modified",
                       np.ones(len(master), dtype=bool), modified)]
            if condition != "clean":
                mask = rows.changed.to_numpy(dtype=bool)
                scopes.extend([("matched", "clean", mask, clean), ("matched", "modified", mask, modified)])
            for scope, text_version, mask, predicted in scopes:
                columns.extend([mask & ~is_spam & ~predicted, mask & ~is_spam & predicted,
                                mask & is_spam & ~predicted, mask & is_spam & predicted])
                context = {"system": system, "change_type": condition, "scope": scope,
                           "text_version": text_version, "model_id": records.model_id.iloc[0],
                           "n_messages": int(mask.sum()), "n_groups": len(np.unique(group_ids[mask])),
                           "n_ham": int((mask & ~is_spam).sum()), "n_spam": int((mask & is_spam).sum())}
                if "experiment_id" in records:
                    if records.experiment_id.nunique() != 1:
                        raise ValueError(f"System {system} has multiple experiment IDs.")
                    context["experiment_id"] = records.experiment_id.iloc[0]
                contexts.append(context)
    return contexts, np.column_stack(columns).astype(np.float64)


def _normalize_contrasts(contrasts, systems):
    if contrasts is None:
        pairs = [("C", "A"), ("B", "C"), ("C+OCR", "C"), ("C+OCR", "C+OCR_without_ocr")]
        contrasts = [{"left": left, "right": right} for left, right in pairs if {left, right}.issubset(systems)]
    elif isinstance(contrasts, (str, Path)):
        contrasts = json.loads(Path(contrasts).read_text(encoding="utf-8"))
    if isinstance(contrasts, dict):
        contrasts = contrasts.get("contrasts", [contrasts])
    if not isinstance(contrasts, (list, tuple)):
        raise ValueError("contrasts must be a JSON list of left/right system pairs.")
    normalized = []
    for value in contrasts:
        if not isinstance(value, dict) or not {"left", "right"}.issubset(value):
            raise ValueError("Every contrast needs left and right system names.")
        if value["left"] not in systems or value["right"] not in systems:
            raise ValueError(f"Unknown system in contrast {value}.")
        for key in ("change_types", "scopes", "text_versions"):
            if key in value and (not isinstance(value[key], (list, tuple)) or not value[key]):
                raise ValueError(f"Contrast {key} must be a nonempty list.")
        normalized.append(dict(value))
    return normalized


def _comparison_kind(contrast):
    fixed = {contrast["left"], contrast["right"]} == {"C+OCR", "C+OCR_without_ocr"}
    return contrast.get("comparison_kind", "fixed_model_ablation" if fixed else "system_comparison")


def _validate_fixed_contrasts(contrasts, predictions):
    """A fixed-model label requires matching fitted-model and threshold metadata."""
    for contrast in contrasts:
        if _comparison_kind(contrast) != "fixed_model_ablation":
            continue
        if "threshold" not in predictions:
            raise ValueError("Fixed-model ablation requires explicit threshold metadata on both sides.")
        left = predictions.loc[predictions.system.eq(contrast["left"])]
        right = predictions.loc[predictions.system.eq(contrast["right"])]
        if left.model_id.iloc[0] != right.model_id.iloc[0]:
            raise ValueError("Fixed-model ablation requires the same model_id on both sides.")
        if left.threshold.iloc[0] != right.threshold.iloc[0]:
            raise ValueError("Fixed-model ablation requires the same threshold on both sides.")
        # Original artifacts identify an entire multi-system bundle. When its
        # base-system names are available, also reject different fitted systems
        # that happen to share that bundle identifier.
        if "base_system" in predictions:
            left_base, right_base = set(left.base_system), set(right.base_system)
            if len(left_base) != 1 or left_base != right_base or "" in left_base:
                raise ValueError("Fixed-model ablation requires the same explicit base_system on both sides.")


def _contrast_specs(contexts, contrasts):
    keys = {(c["system"], c["change_type"], c["scope"], c["text_version"]): i for i, c in enumerate(contexts)}
    specs = []
    for index, context in enumerate(contexts):
        system, condition, scope, version = (context[k] for k in ("system", "change_type", "scope", "text_version"))
        if condition == "clean" or version != "modified":
            continue
        reference = (system, "clean" if scope == "full" else condition, scope, "clean")
        specs.append((index, keys[reference], {"contrast_id": f"{system}:modified_minus_clean",
                                              "comparison_kind": "within_system_robustness",
                                              "left": system, "right": system,
                                              "text_version": "modified_minus_clean",
                                              "delta_definition": "modified minus identical-ID clean"}))
    for contrast in contrasts:
        matched = 0
        for key, index in keys.items():
            system, condition, scope, version = key
            if system != contrast["left"]:
                continue
            if any(field in contrast and value not in contrast[field]
                   for field, value in (("change_types", condition), ("scopes", scope), ("text_versions", version))):
                continue
            reference = (contrast["right"], condition, scope, version)
            if reference not in keys:
                raise ValueError(f"Contrast has no corresponding reference context: {reference}.")
            details = {"contrast_id": contrast.get("name", f"{contrast['left']}_minus_{contrast['right']}"),
                       "comparison_kind": _comparison_kind(contrast),
                       "left": contrast["left"], "right": contrast["right"],
                       "text_version": version, "delta_definition": "left minus right"}
            specs.append((index, keys[reference], details))
            matched += 1
        if not matched:
            raise ValueError(f"Contrast filters select no contexts: {contrast}.")
    return specs


def analyze(predictions_path, splits_path, output, *, resamples=10000, seed=DEFAULT_SEED,
            units=("group", "message"), contrasts=None, batch_size=128, split="test"):
    """Write absolute and paired-difference CIs; return the analysis manifest.

    ``contrasts`` accepts a list or JSON file with objects such as
    ``{"left": "B60_t05", "right": "C60_t05"}``. Optional list filters are
    ``change_types``, ``scopes`` and ``text_versions``. The default contrasts are
    C-A, B-C, C+OCR-C and C+OCR-without_ocr when those system names are present.
    Every run also reports all within-system modified-minus-clean differences.
    """
    _positive_integer(resamples, "resamples")
    _positive_integer(batch_size, "batch_size")
    if isinstance(units, str):
        units = (units,)
    units = tuple(dict.fromkeys(units))
    if not units or not set(units).issubset({"group", "message"}):
        raise ValueError("units must contain group and/or message.")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output directory is not empty; choose a new analysis output.")
    predictions, master = _read_inputs(predictions_path, splits_path, split)
    contexts, contributions = _context_contributions(predictions, master)
    contrasts = _normalize_contrasts(contrasts, set(predictions.system))
    _validate_fixed_contrasts(contrasts, predictions)
    specs = _contrast_specs(contexts, contrasts)
    point = rates_from_confusion(contributions.sum(axis=0).reshape(len(contexts), 4))
    metric_rows, contrast_rows = [], []
    for unit in units:
        samples = np.empty((resamples, len(contexts), len(METRICS)), dtype=float)
        offset = 0
        for totals in iter_bootstrap_totals(contributions, master.group_id, message_ids=master.message_id,
                                            unit=unit, resamples=resamples, seed=seed, batch_size=batch_size):
            count = len(totals)
            samples[offset:offset + count] = rates_from_confusion(totals.reshape(count, len(contexts), 4))
            offset += count
        for i, context in enumerate(contexts):
            for j, metric in enumerate(METRICS):
                metric_rows.append({"unit": unit, **context, "metric": metric, "value_units": "rate",
                                    "estimate": point[i, j], **percentile_interval(samples[:, i, j])})
        for left, right, details in specs:
            context, reference = contexts[left], contexts[right]
            if context["n_messages"] != reference["n_messages"] or context["n_groups"] != reference["n_groups"]:
                raise ValueError("Paired contrast contexts do not share their message/group denominator.")
            base = {"unit": unit, "system": context["system"], "change_type": context["change_type"],
                    "scope": context["scope"], "n_messages": context["n_messages"], "n_groups": context["n_groups"],
                    "n_ham": context["n_ham"], "n_spam": context["n_spam"],
                    "left_model_id": context["model_id"], "right_model_id": reference["model_id"],
                    "left_change_type": context["change_type"], "right_change_type": reference["change_type"],
                    "left_text_version": context["text_version"], "right_text_version": reference["text_version"], **details}
            for j, metric in enumerate(METRICS):
                contrast_rows.append({**base, "metric": metric, "value_units": "rate_difference",
                                      "estimate": point[left, j] - point[right, j],
                                      **percentile_interval(samples[:, left, j] - samples[:, right, j])})
    output.mkdir(parents=True, exist_ok=True)
    metric_path, contrast_path = output / "metric_intervals.csv", output / "contrast_intervals.csv"
    pd.DataFrame(metric_rows).to_csv(metric_path, index=False)
    contrast_columns = ["unit", "system", "left", "right", "change_type", "scope", "text_version", "metric",
                        "estimate", "ci_low", "ci_high", "n_messages", "n_groups", "valid_resamples"]
    pd.DataFrame(contrast_rows, columns=None if contrast_rows else contrast_columns).to_csv(contrast_path, index=False)
    inputs = {"predictions": {"path": str(Path(predictions_path).resolve()), "sha256": _file_hash(predictions_path)},
              "splits": {"path": str(Path(splits_path).resolve()), "sha256": _file_hash(splits_path)}}
    configuration = {"split": split, "resamples": int(resamples), "seed": int(seed), "units": list(units),
                     "batch_size": int(batch_size), "interval": "pointwise 95% percentile [2.5, 97.5]",
                     "contrasts": contrasts, "implementation_sha256": _file_hash(__file__)}
    run_id = hashlib.sha256(json.dumps({"inputs": inputs, "configuration": configuration}, sort_keys=True).encode()).hexdigest()[:16]
    manifest = {"format_version": "paired_bootstrap_v1", "run_id": run_id,
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs, **configuration,
                "n_messages": len(master), "n_groups": master.group_id.nunique(), "prediction_rows": len(predictions),
                "systems": sorted(predictions.system.unique().tolist()),
                "conditions": sorted(predictions.change_type.unique().tolist()),
                "versions": {"numpy": np.__version__, "pandas": pd.__version__},
                "sampling": "Sample the full held-out message/group inventory with replacement; use identical draws across all systems and versions, then apply each fixed matched changed-ID mask.",
                "value_units": "raw rates and raw rate differences; multiply by 100 for percentages or percentage points",
                "limitations": ["Conditional on the fitted models, recorded split, and fixed generated perturbations; does not estimate retraining/seed/split variability.",
                                "Intervals are pointwise, not multiplicity-adjusted simultaneous intervals.",
                                "An interval spanning zero does not establish equivalence or absence of an effect."],
                "outputs": {"metric_intervals": {"path": str(metric_path.resolve()), "sha256": _file_hash(metric_path), "rows": len(metric_rows)},
                            "contrast_intervals": {"path": str(contrast_path.resolve()), "sha256": _file_hash(contrast_path), "rows": len(contrast_rows)}}}
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--unit", choices=("group", "message", "both"), default="both")
    parser.add_argument("--contrasts", type=Path, help="JSON list of left/right system objects and optional filters.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    units = ("group", "message") if args.unit == "both" else (args.unit,)
    try:
        manifest = analyze(args.predictions, args.splits, args.output, resamples=args.resamples, seed=args.seed,
                           units=units, contrasts=args.contrasts, batch_size=args.batch_size, split=args.split)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Saved paired bootstrap {manifest['run_id']} to {args.output}")


if __name__ == "__main__":
    main()
