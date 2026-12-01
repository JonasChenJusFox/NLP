"""Train, audit, freeze and evaluate the opt-in OCR follow-up experiment."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from backend.evaluate import metric_row
from backend.models import (build_model, file_hash, implementation_hash, load_bundle,
                            load_splits, metrics, predictions, spam_scores, versions)
from backend.ocr_text import (DEFAULT_OCR_CONFIG, SUBTYPES, OCRNormalizer, load_ocr_config,
                              normalize_trace, perturb_extension, recovery)
from backend.text import message_seed


DEFAULT_MODEL = Path("artifacts/ocr_extension/models.joblib")
DEFAULT_REPORT = Path("reports/ocr_extension")
ABLATION = "C+OCR_without_ocr"
ERROR_CATEGORIES = ("successful_recovery", "missed_recovery", "ambiguity_rejection",
                    "clean_input_modification", "unperturbed_content_modification",
                    "correction_harmed_classification", "exact_recovery_incorrect_classification")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def extension_hash():
    digest = hashlib.sha256()
    for name in ("ocr_text.py", "ocr_experiment.py", "ocr_config.json"):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    digest.update(implementation_hash().encode())
    return digest.hexdigest()


def generator_hash(config):
    return _digest({"source_sha256": file_hash(Path(__file__).with_name("ocr_text.py")),
                    "seed": config["seed"], "perturbation": config["perturbation"],
                    "max_changed_words": config["max_changed_words"]})


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory is not empty: {path}. Choose a new extension output.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def original_bundle(splits_path, original_path, original_freeze=None):
    bundle = load_bundle(original_path)  # Retain all original implementation/version checks.
    if bundle["split_sha256"] != file_hash(splits_path):
        raise ValueError("Original frozen split hash does not match.")
    provenance = {"model_id": bundle["model_id"], "artifact_sha256": file_hash(original_path),
                  "manifest_sha256": file_hash(Path(original_path).with_suffix(".json")),
                  "implementation_sha256": bundle["implementation_sha256"],
                  "selected": bundle["selected"], "freeze_sha256": None}
    if original_freeze is not None:
        freeze = json.loads(Path(original_freeze).read_text())
        if (freeze["model_id"] != bundle["model_id"]
                or freeze["models_joblib_sha256"] != provenance["artifact_sha256"]
                or freeze["models_manifest_sha256"] != provenance["manifest_sha256"]
                or freeze["implementation_sha256"] != bundle["implementation_sha256"]
                or freeze["split_sha256"] != bundle["split_sha256"]
                or freeze["selected"] != bundle["selected"]):
            raise ValueError("Original artifact does not match the original freeze record.")
        provenance["freeze_sha256"] = file_hash(original_freeze)
    return bundle, provenance


def conditions(rows, config, include_subtypes=True):
    result = {"clean": {"texts": rows.text.tolist(), "changed": np.zeros(len(rows), dtype=bool), "details": []}}
    requested = [("ocr_like", None)]
    if include_subtypes:
        requested += [("ocr_like_" + subtype, subtype) for subtype in SUBTYPES]
    for name, subtype in requested:
        details = [perturb_extension(row.text, "ocr_like", message_seed(config["seed"], row.message_id), config, subtype)
                   for row in rows.itertuples()]
        result[name] = {"texts": [d["text"] for d in details], "details": details,
                        "changed": np.array([d["changed"] for d in details], dtype=bool)}
    return result


def build_extension(base_config, config, c):
    model = build_model("C", base_config, c)
    return Pipeline([model.steps[0], ("ocr", OCRNormalizer(config)), *model.steps[1:]])


def fixed_scores(model, normalized_texts):
    classifier = model.named_steps["classifier"]
    features = model.named_steps["tfidf"].transform(normalized_texts)
    return classifier.predict_proba(features)[:, list(classifier.classes_).index("spam")]


def train(splits_path, original_path, config_path=DEFAULT_OCR_CONFIG, output=DEFAULT_MODEL, original_freeze=None):
    output = Path(output)
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Extension artifact already exists; choose a new output path.")
    original, provenance = original_bundle(splits_path, original_path, original_freeze)
    config = load_ocr_config(config_path)
    frame = load_splits(splits_path)
    training, dev = frame.loc[frame.split.eq("train")], frame.loc[frame.split.eq("dev")]
    variants = conditions(dev, config, include_subtypes=False)
    labels = dev.label.to_numpy()
    best, best_key, selected, search = None, None, None, []
    for c in original["config"]["lr_c_values"]:
        model = build_extension(original["config"], config, c)
        model.fit(training.text.tolist(), training.label.tolist())
        scores = {name: spam_scores(model, "C+OCR", data["texts"]) for name, data in variants.items()}
        for threshold in original["config"]["decision_thresholds"]:
            results = [metrics(labels, predictions(s, threshold)) for s in scores.values()]
            mean_f1 = float(np.mean([r["spam_f1"] for r in results]))
            mean_fpr = float(np.mean([r["ham_fpr"] for r in results]))
            candidate = {"system": "C+OCR", "C": c, "threshold": threshold,
                         "dev_mean_spam_f1": mean_f1, "dev_mean_ham_fpr": mean_fpr}
            search.append(candidate)
            key = (mean_f1, -mean_fpr, -abs(threshold - 0.5))
            if best_key is None or key > best_key:
                best, best_key, selected = model, key, candidate
    bundle = {"format_version": "ocr_extension_v1", "config": config,
              "base_config": original["config"], "split_sha256": file_hash(splits_path),
              "original": provenance, "extension_sha256": extension_hash(),
              "generator_sha256": generator_hash(config), "versions": versions(),
              "selected": selected, "search": search,
              "selection": "Mean spam F1 on clean and aggregate ocr_like dev; ties: lower mean ham FPR, "
                           "then threshold closest to 0.5, then grid order. Correction settings are predefined.",
              "training_rows": len(training), "development_rows": len(dev),
              "test_labels_used_for_selection": False,
              "study_status": "follow-up extension; original test set was previously evaluated"}
    bundle["model_id"] = _digest(bundle)[:16]
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({**bundle, "model": best}, output)
    _json(output.with_suffix(".json"), bundle)
    print(f"Selected C+OCR: {selected}; model {bundle['model_id']}", flush=True)
    return {**bundle, "model": best}


def load_extension(path, splits_path, provenance):
    bundle = joblib.load(path)  # Trusted output of this repository's training command only.
    if bundle.get("format_version") != "ocr_extension_v1":
        raise ValueError("Unsupported OCR extension artifact.")
    if bundle["extension_sha256"] != extension_hash():
        raise ValueError("OCR extension implementation changed after training; use a new output and retrain.")
    if bundle["split_sha256"] != file_hash(splits_path) or bundle["original"] != provenance:
        raise ValueError("Extension split or original artifact provenance changed.")
    if bundle["generator_sha256"] != generator_hash(bundle["config"]):
        raise ValueError("OCR generator provenance mismatch.")
    for package in ("scikit_learn", "numpy", "pandas", "joblib"):
        if bundle["versions"][package] != versions()[package]:
            raise ValueError(f"{package} version differs from OCR extension training.")
    return bundle


def _directory_hashes(path):
    return {p.name: file_hash(p) for p in sorted(Path(path).iterdir()) if p.is_file()}


def freeze(splits_path, original_path, extension_path, dev_output, output, original_freeze=None):
    _, provenance = original_bundle(splits_path, original_path, original_freeze)
    bundle = load_extension(extension_path, splits_path, provenance)
    run = json.loads((Path(dev_output) / "run.json").read_text())
    if (run["split"] != "dev" or run["extension_model_id"] != bundle["model_id"]
            or run["extension_artifact_sha256"] != file_hash(extension_path)
            or run["extension_sha256"] != bundle["extension_sha256"]):
        raise ValueError("Development report does not match the selected extension artifact.")
    output = Path(output)
    if output.exists():
        raise ValueError("Freeze record already exists; do not overwrite it.")
    value = {"stage": "settings_fixed_for_followup_test", "created_at_utc": datetime.now(timezone.utc).isoformat(),
             "model_id": bundle["model_id"], "artifact_sha256": file_hash(extension_path),
             "split_sha256": bundle["split_sha256"], "original": provenance,
             "extension_sha256": bundle["extension_sha256"], "generator_sha256": bundle["generator_sha256"],
             "config": bundle["config"], "selected": bundle["selected"],
             "dev_output": str(Path(dev_output).resolve()), "dev_files": _directory_hashes(dev_output),
             "test_status": "original project test was already evaluated; this is a follow-up evaluation",
             "decision": "Keep predefined correction settings; report trade-offs without test-guided revision."}
    output.parent.mkdir(parents=True, exist_ok=True)
    _json(output, value)
    return value


def _validate_freeze(freeze_path, extension_path, bundle):
    if freeze_path is None:
        raise ValueError("Final test requires an OCR extension freeze record.")
    path = Path(freeze_path)
    value = json.loads(path.read_text())
    for key in ("model_id", "split_sha256", "original", "extension_sha256", "generator_sha256", "config", "selected"):
        if value[key] != bundle[key]:
            raise ValueError(f"Freeze mismatch: {key}")
    if value["artifact_sha256"] != file_hash(extension_path):
        raise ValueError("Extension artifact changed after freeze.")
    if value["dev_files"] != _directory_hashes(value["dev_output"]):
        raise ValueError("Development evidence changed after freeze.")
    if path.with_suffix(".test.json").exists():
        raise ValueError("This freeze has already been test-evaluated. Retain its recorded results.")


def _coverage(rows, variants, split):
    records = []
    for condition, data in variants.items():
        if condition == "clean":
            continue
        assigned = np.array([d["subtype"] for d in data["details"]])
        for label in ("ham", "spam"):
            label_mask = rows.label.eq(label).to_numpy()
            for subtype in ("all", *SUBTYPES):
                mask = label_mask & ((assigned == subtype) if subtype != "all" else True)
                count = int(mask.sum())
                changed = int(data["changed"][mask].sum())
                records.append({"split": split, "change_type": condition, "label": label, "subtype": subtype,
                                "n_label": int(label_mask.sum()), "n_assigned": count, "changed": changed,
                                "coverage": changed / count if count else None})
    return records


def _correction_rows(rows, system, condition, data, traces, recoveries):
    records = []
    assigned = np.array([d["subtype"] for d in data["details"]])
    for label in ("all", "ham", "spam"):
        for subtype in (("all", *SUBTYPES) if condition == "ocr_like" else ("all",)):
            mask = np.ones(len(rows), dtype=bool) if label == "all" else rows.label.eq(label).to_numpy()
            if subtype != "all":
                mask &= assigned == subtype
            indices = np.flatnonzero(mask)
            denominator = sum(recoveries[i]["eligible"] for i in indices)
            exact = sum(recoveries[i]["exact"] for i in indices)
            clean_changes = sum(traces[i]["text"] != data["texts"][i] for i in indices) if condition == "clean" else None
            records.append({"system": system, "change_type": condition, "label": label, "subtype": subtype,
                            "n": len(indices), "corrupted_source_spans": denominator, "exact_recovered": exact,
                            "exact_recovery_rate": exact / denominator if denominator else None,
                            "clean_changed_messages": clean_changes,
                            "clean_input_modification_rate": clean_changes / len(indices)
                            if condition == "clean" and len(indices) else None,
                            "additional_stage_changed_messages": sum(traces[i]["additional_stage_changed"] for i in indices)})
    return records


def evaluate(splits_path, original_path, extension_path=None, split="dev", output=None,
             config_path=DEFAULT_OCR_CONFIG, original_freeze=None, freeze_path=None):
    if split not in {"dev", "test"}:
        raise ValueError("Evaluate only dev or test.")
    original, provenance = original_bundle(splits_path, original_path, original_freeze)
    extension = load_extension(extension_path, splits_path, provenance) if extension_path else None
    if split == "test":
        if extension is None:
            raise ValueError("Use the full frozen extension comparison for the follow-up test.")
        _validate_freeze(freeze_path, extension_path, extension)
    config = extension["config"] if extension else load_ocr_config(config_path)
    rows = load_splits(splits_path)
    rows = rows.loc[rows.split.eq(split)].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"No rows in {split} partition.")
    labels = rows.label.to_numpy()
    variants = conditions(rows, config)
    output = _fresh_directory(output or DEFAULT_REPORT / (split if extension else "baseline_dev"))
    systems = [(s, m, original["selected"][s]["threshold"], original["model_id"]) for s, m in original["models"].items()]
    if extension:
        systems += [(s, extension["model"], extension["selected"]["threshold"], extension["model_id"])
                    for s in ("C+OCR", ABLATION)]
    metric_rows, correction_rows, error_rows, error_counts = [], [], [], Counter()
    prediction_header = True
    with gzip.open(output / "normalization_audit.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as audit:
        for system, model, threshold, model_id in systems:
            clean_predictions = None
            for condition, data in variants.items():
                traces, recovered = [], []
                if system in {"C", "C+OCR", ABLATION}:
                    traces = [normalize_trace(model, text, extra=system != ABLATION) for text in data["texts"]]
                    scores = fixed_scores(model, [t["text"] for t in traces])
                    recovered = [recovery(row.text, data["details"][i], traces[i]) if condition != "clean"
                                 else {"eligible": False, "exact": False, "outside_span_changed": False}
                                 for i, row in enumerate(rows.itertuples())]
                    correction_rows.extend(_correction_rows(rows, system, condition, data, traces, recovered))
                else:
                    scores = spam_scores(model, system, data["texts"])
                predicted = predictions(scores, threshold)
                if condition == "clean":
                    clean_predictions = predicted
                before = metrics(labels, clean_predictions)
                comparison = "fixed_model_ablation" if system == ABLATION else "system_comparison"
                result = metric_row(system, condition, "full", "clean" if condition == "clean" else "modified",
                                    labels, predicted, before)
                metric_rows.append({"comparison": comparison, **result})
                mask = data["changed"]
                if condition != "clean":
                    reference = metrics(labels[mask], clean_predictions[mask])
                    metric_rows.extend([
                        {"comparison": comparison, **metric_row(system, condition, "matched", "clean", labels[mask], clean_predictions[mask])},
                        {"comparison": comparison, **metric_row(system, condition, "matched", "modified", labels[mask], predicted[mask], reference)}])
                pd.DataFrame({"message_id": rows.message_id, "split": split, "label": labels, "system": system,
                              "change_type": condition, "prediction": predicted, "score": scores,
                              "changed": mask, "threshold": threshold, "model_id": model_id,
                              "comparison": comparison}).to_csv(output / "predictions.csv", index=False,
                                                                 mode="w" if prediction_header else "a", header=prediction_header)
                prediction_header = False
                if not traces:
                    continue
                without = predictions(fixed_scores(model, [t["base_text"] for t in traces]), threshold) if system == "C+OCR" else None
                for i, row in enumerate(rows.itertuples()):
                    audit.write(json.dumps({"message_id": row.message_id, "system": system, "change_type": condition,
                                            "input": data["texts"][i], **traces[i], "recovery": recovered[i]}, ensure_ascii=False) + "\n")
                    if split != "dev" or system != "C+OCR":
                        continue
                    rec, trace = recovered[i], traces[i]
                    categories = []
                    if rec["eligible"]:
                        categories.append("successful_recovery" if rec["exact"] else "missed_recovery")
                    if any(r["reason"].startswith("ambiguous") for r in trace["ocr_records"]):
                        categories.append("ambiguity_rejection")
                    if condition == "clean" and trace["text"] != row.text:
                        categories.append("clean_input_modification")
                    if rec["outside_span_changed"]:
                        categories.append("unperturbed_content_modification")
                    if without[i] == row.label and predicted[i] != row.label:
                        categories.append("correction_harmed_classification")
                    if rec["exact"] and predicted[i] != row.label:
                        categories.append("exact_recovery_incorrect_classification")
                    for category in categories:
                        error_counts[category] += 1
                        error_rows.append({"category": category, "message_id": row.message_id, "label": row.label,
                                           "change_type": condition, "source_text": row.text, "input": data["texts"][i],
                                           "base_text": trace["base_text"], "output": trace["text"],
                                           "prediction": predicted[i], "without_ocr_prediction": without[i],
                                           "exact_recovery": rec["exact"],
                                           "ocr_records": json.dumps(trace["ocr_records"], ensure_ascii=False)})
            print(f"Evaluated {system} on {split} ({len(rows)} messages, five conditions)", flush=True)
    report = pd.DataFrame(metric_rows)
    report.insert(0, "split", split)
    report.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(correction_rows).to_csv(output / "correction_metrics.csv", index=False)
    pd.DataFrame(_coverage(rows, variants, split)).to_csv(output / "coverage.csv", index=False)
    variant_rows = []
    for condition, data in variants.items():
        if condition == "clean":
            continue
        for row, detail in zip(rows.itertuples(), data["details"]):
            variant_rows.append({"message_id": row.message_id, "split": split, "label": row.label,
                                 "change_type": condition, "text": row.text, "modified_text": detail["text"],
                                 "subtype": detail["subtype"], "changed": detail["changed"],
                                 "eligible_word_count": detail["eligible_word_count"],
                                 "changed_word_count": detail["changed_word_count"],
                                 "edit_operation_count": detail["edit_operation_count"],
                                 "edits": json.dumps(detail["edits"], ensure_ascii=False)})
    pd.DataFrame(variant_rows).to_csv(output / "modified.csv", index=False)
    if split == "dev" and extension:
        columns = ["category", "message_id", "label", "change_type", "source_text", "input", "base_text", "output",
                   "prediction", "without_ocr_prediction", "exact_recovery", "ocr_records"]
        errors = pd.DataFrame(error_rows, columns=columns)
        errors.to_csv(output / "errors.csv", index=False)
        errors.groupby(["category", "change_type", "label"], sort=True).head(5).to_csv(output / "error_examples.csv", index=False)
        _json(output / "error_summary.json", {"counts": {c: error_counts[c] for c in ERROR_CATEGORIES},
                                               "denominator": "message-condition events, not unique messages; categories overlap",
                                               "interpretation": "source text is a reference, not verified correct spelling"})
    metadata = {"split": split, "n": len(rows), "original": provenance, "config": config,
                "split_sha256": file_hash(splits_path), "generator_sha256": generator_hash(config),
                "extension_sha256": extension_hash(), "extension_model_id": extension["model_id"] if extension else None,
                "extension_artifact_sha256": file_hash(extension_path) if extension else None,
                "versions": versions(), "confusion_order": [["tn", "fp"], ["fn", "tp"]],
                "delta_definition": "modified minus clean; matched uses identical actually changed message IDs",
                "aggregate_policy": "One subtype drawn by configured weights before eligibility, then uniform eligible word and operation; no fallback. Subtype conditions are separate, never pooled.",
                "correction_denominator": "Exactly one recorded corrupted source word/span per changed message. Half-open character offsets are projected through both stages; crossing boundaries cannot count as exact recovery.",
                "clean_modification_denominator": "All unperturbed messages in the indicated label group; comparison is with dataset source text, not verified linguistic ground truth.",
                "empty_scope": "Zero denominator gives undefined rate (blank); no ham gives undefined FPR.",
                "study_status": "synthetic OCR-like noise only; follow-up using a previously evaluated project test set"}
    if extension:
        model = extension["model"]
        metadata["fixed_model_ablation"] = {"with_stage": "C+OCR", "without_stage": ABLATION,
                                            "model_id": extension["model_id"], "threshold": extension["selected"]["threshold"],
                                            "tfidf_sha1": joblib.hash(model.named_steps["tfidf"]),
                                            "classifier_sha1": joblib.hash(model.named_steps["classifier"]),
                                            "retained_stage": "original conservative normalization",
                                            "causal_scope": "Only fixed-model prediction changes isolate the additional OCR stage. Separately trained C versus C+OCR is a system comparison."}
    _json(output / "run.json", metadata)
    if split == "test":
        _json(Path(freeze_path).with_suffix(".test.json"), {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                                           "output": str(output.resolve()), "run_sha256": file_hash(output / "run.json"),
                                                           "freeze_sha256": file_hash(freeze_path)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("baseline", "train", "evaluate", "freeze"):
        item = sub.add_parser(name)
        item.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
        item.add_argument("--original", type=Path, default=Path("artifacts/models.joblib"))
        item.add_argument("--original-freeze", type=Path)
        item.add_argument("--config", type=Path, default=DEFAULT_OCR_CONFIG)
        item.add_argument("--output", type=Path)
        if name in {"evaluate", "freeze"}:
            item.add_argument("--extension", type=Path, default=DEFAULT_MODEL)
        if name == "evaluate":
            item.add_argument("--split", choices=("dev", "test"), default="dev")
            item.add_argument("--freeze", type=Path)
        if name == "freeze":
            item.add_argument("--dev-output", type=Path, default=DEFAULT_REPORT / "dev")
    args = parser.parse_args()
    if args.command == "train":
        train(args.splits, args.original, args.config, args.output or DEFAULT_MODEL, args.original_freeze)
    elif args.command == "freeze":
        freeze(args.splits, args.original, args.extension, args.dev_output,
               args.output or DEFAULT_REPORT / "freeze.json", args.original_freeze)
    else:
        report = evaluate(args.splits, args.original, args.extension if args.command == "evaluate" else None,
                          args.split if args.command == "evaluate" else "dev", args.output, args.config,
                          args.original_freeze, args.freeze if args.command == "evaluate" else None)
        print(report.loc[report.scope.eq("full"), ["system", "change_type", "spam_f1", "ham_fpr"]].to_string(index=False))


if __name__ == "__main__":
    main()
