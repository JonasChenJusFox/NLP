"""Supplementary C-60k comparison without changing the original frozen pipeline.

All candidate selection uses development scores. The original project test set
has already been evaluated; this revision is not a new independent test study.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.evaluate import MEASURES, conditions, evaluate, metric_row
from backend.models import (build_model, file_hash, implementation_hash, load_splits,
                            metrics, predictions, spam_scores, versions)
from backend.ocr_experiment import original_bundle


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/revision/fair_comparison.json"
FORMAT = "fair_comparison_v1"
POLICY_GRID = "original_dev_threshold_grid"
POLICY_FIXED = "fixed_0.5_dev_selected_lr"
POLICY_DIAGNOSTIC = "fixed_lr_2.0_threshold_0.5"
METRIC_KEYS = ["split", "system", "change_type", "scope", "text_version"]
PREDICTION_COLUMNS = [
    "system", "experiment_id", "base_system", "model_id", "message_id", "group_id",
    "split", "label", "change_type", "changed", "score", "prediction", "threshold",
    "feature_cap", "actual_features", "lr_c", "selection_policy",
]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def runner_hash():
    return _digest({"runner": file_hash(__file__), "original_implementation": implementation_hash()})


def _json(path, value, exclusive=False):
    with Path(path).open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _fresh_directory(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Output directory is not empty: {path}. Choose a new revision run.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _tree_hashes(path):
    return {str(p.relative_to(path)): file_hash(p)
            for p in sorted(Path(path).rglob("*")) if p.is_file()}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_revision_config(path=DEFAULT_CONFIG):
    config = _read_json(path)
    if config.get("format_version") != "fair_comparison_protocol_v1":
        raise ValueError("Unsupported fair-comparison protocol.")
    if not isinstance(config["c60_word_max_features"], int) or config["c60_word_max_features"] <= 0:
        raise ValueError("c60_word_max_features must be a positive integer.")
    if (not config["lr_c_values"] or len(set(config["lr_c_values"])) != len(config["lr_c_values"])
            or any(not np.isfinite(c) or c <= 0 for c in config["lr_c_values"])):
        raise ValueError("lr_c_values must contain distinct positive finite values.")
    if (not config["decision_thresholds"]
            or any(not np.isfinite(t) or not 0 < t < 1 for t in config["decision_thresholds"])):
        raise ValueError("decision_thresholds must be between zero and one.")
    if config["fixed_threshold"] != 0.5 or config["diagnostic_lr_c"] != 2.0:
        raise ValueError("The revision fixes threshold 0.5 and diagnostic LR C=2.0.")
    if config["fixed_threshold"] not in config["decision_thresholds"]:
        raise ValueError("The original threshold grid must include the fixed threshold.")
    if config["diagnostic_lr_c"] not in config["lr_c_values"]:
        raise ValueError("The diagnostic regularization must be one of the fitted candidates.")
    if config["selection_conditions"] != ["clean", "substitution", "punctuation", "repetition"]:
        raise ValueError("Use exactly the original four development conditions, in order.")
    return config


def verify_historical_metrics(recorded_path, restored_path):
    """Require exact accounting and numerical agreement before using restored scores."""
    recorded, restored = (pd.read_csv(p).sort_values(METRIC_KEYS).reset_index(drop=True)
                          for p in (recorded_path, restored_path))
    if (recorded.duplicated(METRIC_KEYS).any() or restored.duplicated(METRIC_KEYS).any()
            or not recorded[METRIC_KEYS].equals(restored[METRIC_KEYS])):
        raise ValueError("Restored metric row keys do not match the historical report.")
    counts = ["n", "n_ham", "n_spam", "tn", "fp", "fn", "tp"]
    if not recorded[counts].equals(restored[counts]):
        raise ValueError("Restored confusion counts do not match the historical report.")
    measures = list(MEASURES) + ["delta_" + measure for measure in MEASURES]
    if not np.allclose(recorded[measures], restored[measures], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("Restored metrics do not match the historical report (absolute tolerance 1e-12).")
    return {"matched_rows": len(recorded), "counts_exact": True, "metric_absolute_tolerance": 1e-12,
            "historical_sha256": file_hash(recorded_path), "restored_sha256": file_hash(restored_path)}


def _feature_info(model, system, base_config):
    if system == "majority":
        return {"feature_cap": None, "actual_features": None}
    return {"feature_cap": base_config["char_max_features" if system == "B" else "word_max_features"],
            "actual_features": len(model.named_steps["tfidf"].vocabulary_)}


def _augment_restored(output, rows, original):
    path = Path(output) / "predictions.csv"
    frame = pd.read_csv(path, dtype={"message_id": str}, keep_default_na=False, float_precision="round_trip")
    groups = rows.set_index("message_id").group_id
    frame["group_id"] = frame.message_id.map(groups)
    frame["experiment_id"] = frame.system + "_original"
    frame["base_system"] = frame.system
    frame["selection_policy"] = "original_dev_selected"
    for system, model in original["models"].items():
        mask = frame.system.eq(system)
        info = _feature_info(model, system, original["config"])
        for key, value in {**info, "lr_c": original["selected"][system]["C"]}.items():
            if key not in frame:
                frame[key] = np.nan
            if value is not None:
                frame.loc[mask, key] = value
    if frame.group_id.isna().any():
        raise ValueError("Restored predictions contain unknown message IDs.")
    frame[PREDICTION_COLUMNS].to_csv(path, index=False)


def _manifest(root, stage, extra=None):
    value = {"format_version": FORMAT, "stage": stage, "protocol_sha256": file_hash(root / "protocol.json"),
             "runner_sha256": runner_hash(), "updated_at_utc": datetime.now(timezone.utc).isoformat(),
             "paths": {"restored_original": str(root / "restored_original"), "fair": str(root / "fair"),
                       "freeze": str(root / "freeze.json")}}
    previous = root / "manifest.json"
    if previous.exists():
        value = {**_read_json(previous), **value}
    if extra:
        value.update(extra)
    _json(previous, value)
    return value


def prepare(output, artifacts, splits_path="data/processed/splits.csv", original_path="artifacts/models.joblib",
            original_freeze="reports/freeze.json", config_path=DEFAULT_CONFIG, reference_reports="reports"):
    root, artifact_root = Path(output).resolve(), Path(artifacts).resolve()
    references = Path(reference_reports).resolve()
    if root == artifact_root or root in artifact_root.parents or artifact_root in root.parents:
        raise ValueError("Revision reports and artifacts must have separate directories.")
    for baseline_dir in (references / "dev", references / "test"):
        if root == baseline_dir or baseline_dir in root.parents or root in baseline_dir.parents:
            raise ValueError("Keep revision reports separate from original report directories.")
    config = load_revision_config(config_path)
    original, provenance = original_bundle(splits_path, original_path, original_freeze)
    if (config["lr_c_values"] != original["config"]["lr_c_values"]
            or config["decision_thresholds"] != original["config"]["decision_thresholds"]):
        raise ValueError("Keep the original regularization and threshold grids.")
    if config["c60_word_max_features"] != original["config"]["char_max_features"]:
        raise ValueError("The revised word feature cap must equal B's original character feature cap.")
    inputs = {"splits": Path(splits_path).resolve(), "original_artifact": Path(original_path).resolve(),
              "original_manifest": Path(original_path).resolve().with_suffix(".json"),
              "original_freeze": Path(original_freeze).resolve(), "revision_config": Path(config_path).resolve(),
              "historical_dev_metrics": references / "dev/metrics.csv",
              "historical_test_metrics": references / "test/metrics.csv"}
    for destination in (root, artifact_root):
        if any(path == destination or destination in path.parents for path in inputs.values()):
            raise ValueError("Revision outputs must not contain protected input files.")
    hashes = {key: file_hash(path) for key, path in inputs.items()}
    rows = load_splits(splits_path)
    _fresh_directory(root)
    _fresh_directory(artifact_root)
    protocol = {"format_version": FORMAT, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "runner_sha256": runner_hash(), "original": provenance, "config": config,
                "inputs": {key: str(path) for key, path in inputs.items()}, "input_sha256": hashes,
                "artifact_directory": str(artifact_root), "versions": versions(),
                "split_counts": {split: len(group) for split, group in rows.groupby("split")},
                "selection_data": "training fits and development scores only",
                "study_status": config["study_status"],
                "original_test_previously_evaluated": True,
                "comparison_ids": ["A_original", "B_original", "C_original", "B60_t05",
                                   "C60_selected", "C60_t05", "C60_lr2_t05"],
                "matched_policy": "identical actually modified message IDs within each condition",
                "planned_comparisons": ["C60_t05 minus C_original", "C60_t05 minus B60_t05",
                                        "C60_selected minus B_original", "C60_lr2_t05 minus C_original",
                                        "C60_lr2_t05 minus B60_t05", "B60_t05 minus B_original"]}
    _json(root / "protocol.json", protocol, exclusive=True)
    checks = {}
    for split in ("dev", "test"):
        destination = root / "restored_original" / split
        _fresh_directory(destination)
        evaluate(splits_path, original_path, split, destination)
        checks[split] = verify_historical_metrics(inputs[f"historical_{split}_metrics"], destination / "metrics.csv")
        _augment_restored(destination, rows.loc[rows.split.eq(split)], original)
    return _manifest(root, "original_restored", {"restoration_verification": checks,
                                                "artifact_directory": str(artifact_root)})


def _protocol(root):
    root = Path(root).resolve()
    value = _read_json(root / "protocol.json")
    if value.get("format_version") != FORMAT or value["runner_sha256"] != runner_hash():
        raise ValueError("Revision runner changed after protocol preparation.")
    for key, path in value["inputs"].items():
        if file_hash(path) != value["input_sha256"][key]:
            raise ValueError(f"Protected revision input changed: {key}.")
    if value["versions"] != versions():
        raise ValueError("Revision package versions changed after protocol preparation.")
    return root, value


def select_candidate(candidates, labels, thresholds):
    """Choose only from cached development scores, never evaluation/test scores."""
    best, best_key, search = None, None, []
    for key, candidate in candidates.items():
        for threshold in thresholds:
            values = [metrics(labels, predictions(scores, threshold))
                      for scores in candidate["dev_scores"].values()]
            mean_f1 = float(np.mean([r["spam_f1"] for r in values]))
            mean_fpr = float(np.mean([r["ham_fpr"] for r in values]))
            row = {"candidate_id": key, "lr_c": candidate["lr_c"], "threshold": threshold,
                   "dev_mean_spam_f1": mean_f1, "dev_mean_ham_fpr": mean_fpr}
            search.append(row)
            rank = (mean_f1, -mean_fpr, -abs(threshold - 0.5))
            if best_key is None or rank > best_key:
                best, best_key = row, rank
    return best, search


def _baseline_fixed_threshold(original, threshold):
    choices = [row for row in original["search"] if row["system"] == "B" and row["threshold"] == threshold]
    selected = max(choices, key=lambda row: (row["dev_mean_spam_f1"], -row["dev_mean_ham_fpr"]))
    if selected["C"] != original["selected"]["B"]["C"]:
        raise ValueError("Fixed-threshold B selects a different LR C; baseline refitting needs an explicit new protocol.")
    return selected


def _specs(original, bundle):
    specs = []
    for system in ("A", "B", "C"):
        specs.append({"system": system + "_original", "experiment_id": system + "_original",
                      "base_system": system, "model_id": original["model_id"],
                      "model": original["models"][system], "threshold": original["selected"][system]["threshold"],
                      "lr_c": original["selected"][system]["C"], "selection_policy": "original_dev_selected",
                      **_feature_info(original["models"][system], system, original["config"])})
    fixed = _baseline_fixed_threshold(original, bundle["config"]["fixed_threshold"])
    specs.append({**specs[1], "system": "B60_t05", "experiment_id": "B60_t05",
                  "threshold": fixed["threshold"], "selection_policy": POLICY_FIXED})
    for experiment_id, policy in (("C60_selected", POLICY_GRID), ("C60_t05", POLICY_FIXED),
                                  ("C60_lr2_t05", POLICY_DIAGNOSTIC)):
        selection = bundle["selected"][policy]
        candidate = bundle["candidates"][selection["candidate_id"]]
        specs.append({"system": experiment_id, "experiment_id": experiment_id, "base_system": "C",
                      "model_id": candidate["model_id"], "model": candidate["model"],
                      "threshold": selection["threshold"], "lr_c": candidate["lr_c"],
                      "selection_policy": policy, "feature_cap": bundle["config"]["c60_word_max_features"],
                      "actual_features": candidate["actual_features"]})
    return specs


def _restored_cache(root, split):
    path = root / "restored_original" / split / "predictions.csv"
    frame = pd.read_csv(path, dtype={"message_id": str}, keep_default_na=False, float_precision="round_trip")
    return {(str(model_id), str(system), str(condition)): group.set_index("message_id").score
            for (model_id, system, condition), group in frame.groupby(["model_id", "base_system", "change_type"])}


def _evaluate_fair(root, rows, original, bundle, split):
    output = _fresh_directory(root / "fair" / split)
    variants = conditions(rows, original["config"]["seed"])
    labels = rows.label.to_numpy()
    cache = _restored_cache(root, split)
    specs = _specs(original, bundle)
    prediction_frames, metric_rows = [], []
    for spec in specs:
        clean_predictions = None
        for condition, data in variants.items():
            key = (spec["model_id"], spec["base_system"], condition)
            if key not in cache:
                if split == "dev":
                    candidate = next(c for c in bundle["candidates"].values() if c["model_id"] == spec["model_id"])
                    scores = candidate["dev_scores"][condition]
                else:
                    scores = spam_scores(spec["model"], spec["base_system"], data["texts"])
                cache[key] = pd.Series(scores, index=rows.message_id)
            scores = cache[key].reindex(rows.message_id).to_numpy(dtype=float)
            if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise ValueError("Cached predictions have missing IDs or invalid scores.")
            predicted = predictions(scores, spec["threshold"])
            if condition == "clean":
                clean_predictions = predicted
            metadata = {key: value for key, value in spec.items() if key != "model"}
            before = metrics(labels, clean_predictions)
            metric_rows.append({"split": split, **metadata,
                                **metric_row(spec["system"], condition, "full", "clean" if condition == "clean"
                                             else "modified", labels, predicted, before)})
            mask = data["changed"]
            if condition != "clean":
                matched = metrics(labels[mask], clean_predictions[mask])
                metric_rows.extend([
                    {"split": split, **metadata, **metric_row(spec["system"], condition, "matched", "clean",
                                                              labels[mask], clean_predictions[mask])},
                    {"split": split, **metadata, **metric_row(spec["system"], condition, "matched", "modified",
                                                              labels[mask], predicted[mask], matched)},
                ])
            frame = rows[["message_id", "group_id", "split", "label"]].copy()
            for key, value in metadata.items():
                frame[key] = value
            frame["change_type"], frame["changed"] = condition, mask
            frame["score"], frame["prediction"] = scores, predicted
            prediction_frames.append(frame[PREDICTION_COLUMNS])
    pd.concat(prediction_frames, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(output / "metrics.csv", index=False)
    run = {"format_version": FORMAT, "split": split, "n": len(rows), "model_id": bundle["model_id"],
           "protocol_sha256": bundle["protocol_sha256"], "split_sha256": bundle["split_sha256"],
           "runner_sha256": runner_hash(), "original": bundle["original"], "config": bundle["config"],
           "selected": bundle["selected"], "versions": versions(),
           "systems": [{key: value for key, value in spec.items() if key != "model"} for spec in specs],
           "delta_definition": "modified minus clean; matched uses identical actually changed message IDs",
           "study_status": bundle["config"]["study_status"],
           "files": _tree_hashes(output)}
    _json(output / "run.json", run)
    return run


def train(output):
    root, protocol = _protocol(output)
    artifact = Path(protocol["artifact_directory"]) / "candidates.joblib"
    if artifact.exists() or artifact.with_suffix(".json").exists() or (root / "fair/dev").exists():
        raise ValueError("Revision training output exists; choose a new run.")
    inputs, config = protocol["inputs"], protocol["config"]
    original, provenance = original_bundle(inputs["splits"], inputs["original_artifact"], inputs["original_freeze"])
    _baseline_fixed_threshold(original, config["fixed_threshold"])
    frame = load_splits(inputs["splits"])
    training = frame.loc[frame.split.eq("train")].reset_index(drop=True)
    dev = frame.loc[frame.split.eq("dev")].reset_index(drop=True)
    variants = conditions(dev, original["config"]["seed"])
    base_config = {**original["config"], "word_max_features": config["c60_word_max_features"]}
    candidates, score_frames = {}, []
    for c in config["lr_c_values"]:
        key = f"lr_c_{c:g}"
        model = build_model("C", base_config, c)
        model.fit(training.text.tolist(), training.label.tolist())
        scores = {name: spam_scores(model, "C", data["texts"]) for name, data in variants.items()}
        model_id = _digest({"split_sha256": original["split_sha256"],
                            "config": base_config, "lr_c": c, "implementation_sha256": implementation_hash()})[:16]
        candidates[key] = {"model": model, "lr_c": c, "model_id": model_id, "dev_scores": scores,
                           "actual_features": len(model.named_steps["tfidf"].vocabulary_)}
        for condition, data in variants.items():
            values = dev[["message_id", "group_id", "split", "label"]].copy()
            values["candidate_id"], values["model_id"], values["lr_c"] = key, model_id, c
            values["change_type"], values["changed"], values["score"] = condition, data["changed"], scores[condition]
            score_frames.append(values)
        print(f"Fitted supplementary C with feature cap {config['c60_word_max_features']}, LR C={c:g}", flush=True)
    grid, search = select_candidate(candidates, dev.label.to_numpy(), config["decision_thresholds"])
    fixed, _ = select_candidate(candidates, dev.label.to_numpy(), [config["fixed_threshold"]])
    diagnostic = {"candidate_id": f"lr_c_{config['diagnostic_lr_c']:g}",
                  "lr_c": config["diagnostic_lr_c"], "threshold": config["fixed_threshold"]}
    metadata = {"format_version": FORMAT, "protocol_sha256": file_hash(root / "protocol.json"),
                "runner_sha256": runner_hash(), "split_sha256": file_hash(inputs["splits"]),
                "original": provenance, "config": config, "base_config": base_config, "versions": versions(),
                "selected": {POLICY_GRID: grid, POLICY_FIXED: fixed, POLICY_DIAGNOSTIC: diagnostic},
                "search": search, "training_rows": len(training), "development_rows": len(dev),
                "test_labels_used_for_selection": False,
                "candidate_models": {key: {field: value for field, value in candidate.items()
                                           if field not in {"model", "dev_scores"}}
                                     for key, candidate in candidates.items()}}
    metadata["model_id"] = _digest(metadata)[:16]
    bundle = {**metadata, "candidates": candidates}
    joblib.dump(bundle, artifact)
    _json(artifact.with_suffix(".json"), metadata, exclusive=True)
    run = _evaluate_fair(root, dev, original, bundle, "dev")
    pd.concat(score_frames, ignore_index=True).to_csv(root / "fair/dev/candidate_scores.csv", index=False)
    run["files"] = _tree_hashes(root / "fair/dev")
    run["files"].pop("run.json", None)
    _json(root / "fair/dev/run.json", run)
    return _manifest(root, "development_complete", {"model_id": bundle["model_id"],
                                                    "candidate_artifact": str(artifact),
                                                    "selected": metadata["selected"]})


def _load_revision(root, protocol):
    artifact = Path(protocol["artifact_directory"]) / "candidates.joblib"
    bundle = joblib.load(artifact)
    if (bundle.get("format_version") != FORMAT or bundle["runner_sha256"] != runner_hash()
            or bundle["protocol_sha256"] != file_hash(root / "protocol.json")
            or bundle["split_sha256"] != protocol["input_sha256"]["splits"]
            or bundle["config"] != protocol["config"] or bundle["versions"] != versions()):
        raise ValueError("Revision candidate artifact does not match the frozen protocol or environment.")
    inputs = protocol["inputs"]
    original, provenance = original_bundle(inputs["splits"], inputs["original_artifact"], inputs["original_freeze"])
    if bundle["original"] != provenance:
        raise ValueError("Revision original-model provenance changed.")
    return artifact, original, bundle


def freeze(output):
    root, protocol = _protocol(output)
    artifact, _, bundle = _load_revision(root, protocol)
    run = _read_json(root / "fair/dev/run.json")
    if (run["split"] != "dev" or run["model_id"] != bundle["model_id"]
            or run["selected"] != bundle["selected"] or run["protocol_sha256"] != bundle["protocol_sha256"]):
        raise ValueError("Development report does not match revision candidates.")
    if run["files"] != {k: v for k, v in _tree_hashes(root / "fair/dev").items() if k != "run.json"}:
        raise ValueError("Development evidence changed after evaluation.")
    value = {"format_version": FORMAT, "stage": "settings_fixed_for_supplementary_test",
             "created_at_utc": datetime.now(timezone.utc).isoformat(), "model_id": bundle["model_id"],
             "protocol_sha256": file_hash(root / "protocol.json"), "runner_sha256": runner_hash(),
             "artifact_sha256": file_hash(artifact), "artifact_manifest_sha256": file_hash(artifact.with_suffix(".json")),
             "original": bundle["original"], "split_sha256": bundle["split_sha256"],
             "config": bundle["config"], "selected": bundle["selected"],
             "development_files": _tree_hashes(root / "fair/dev"),
             "restored_original_files": _tree_hashes(root / "restored_original"),
             "test_status": "original test was previously evaluated; no new C-60k test predictions yet",
             "test_labels_used_for_selection": False}
    _json(root / "freeze.json", value, exclusive=True)
    return _manifest(root, "frozen", {"freeze_sha256": file_hash(root / "freeze.json")})


def test(output):
    root, protocol = _protocol(output)
    freeze_path = root / "freeze.json"
    if not freeze_path.exists():
        raise ValueError("Supplementary test requires a revision freeze record.")
    if (root / "freeze.test.json").exists():
        raise ValueError("This revision freeze has already been test-evaluated; retain recorded results.")
    artifact, original, bundle = _load_revision(root, protocol)
    value = _read_json(freeze_path)
    expected = {"model_id": bundle["model_id"], "protocol_sha256": file_hash(root / "protocol.json"),
                "runner_sha256": runner_hash(), "artifact_sha256": file_hash(artifact),
                "artifact_manifest_sha256": file_hash(artifact.with_suffix(".json")),
                "original": bundle["original"], "split_sha256": bundle["split_sha256"],
                "config": bundle["config"], "selected": bundle["selected"],
                "development_files": _tree_hashes(root / "fair/dev"),
                "restored_original_files": _tree_hashes(root / "restored_original")}
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise ValueError(f"Revision freeze mismatch: {key}.")
    frame = load_splits(protocol["inputs"]["splits"])
    rows = frame.loc[frame.split.eq("test")].reset_index(drop=True)
    run = _evaluate_fair(root, rows, original, bundle, "test")
    receipt = {"completed_at_utc": datetime.now(timezone.utc).isoformat(), "model_id": bundle["model_id"],
               "freeze_sha256": file_hash(freeze_path), "test_files": _tree_hashes(root / "fair/test")}
    _json(root / "freeze.test.json", receipt, exclusive=True)
    return _manifest(root, "test_complete", {"test_n": run["n"], "test_completion_sha256": file_hash(root / "freeze.test.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "train", "freeze", "test", "run"):
        item = subparsers.add_parser(command)
        item.add_argument("--output", type=Path, required=True, help="New revision report directory.")
        if command in {"prepare", "run"}:
            item.add_argument("--artifacts", type=Path, required=True, help="New revision artifact directory.")
            item.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
            item.add_argument("--original", type=Path, default=Path("artifacts/models.joblib"))
            item.add_argument("--original-freeze", type=Path, default=Path("reports/freeze.json"))
            item.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
            item.add_argument("--reference-reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.command in {"prepare", "run"}:
        result = prepare(args.output, args.artifacts, args.splits, args.original, args.original_freeze,
                         args.config, args.reference_reports)
        if args.command == "run":
            train(args.output)
            freeze(args.output)
            result = test(args.output)
    else:
        result = {"train": train, "freeze": freeze, "test": test}[args.command](args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
