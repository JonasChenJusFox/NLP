"""Inference helpers for the separately frozen, opt-in OCR follow-up."""

from pathlib import Path

import joblib

from backend.models import file_hash, versions
from backend.ocr_experiment import ABLATION, extension_hash, fixed_scores, generator_hash
from backend.ocr_text import normalize_trace, recovery


def load_demo_extension(path, original_path, original):
    bundle = joblib.load(path)  # Trusted local training output only.
    if bundle.get("format_version") != "ocr_extension_v1":
        raise ValueError("Unsupported OCR extension artifact.")
    provenance = bundle["original"]
    expected = {"model_id": original["model_id"], "artifact_sha256": file_hash(original_path),
                "manifest_sha256": file_hash(Path(original_path).with_suffix(".json")),
                "implementation_sha256": original["implementation_sha256"], "selected": original["selected"]}
    if any(provenance[key] != value for key, value in expected.items()):
        raise ValueError("OCR extension does not match the original frozen models.")
    if bundle["split_sha256"] != original["split_sha256"]:
        raise ValueError("OCR extension split provenance differs.")
    if bundle["extension_sha256"] != extension_hash() or bundle["generator_sha256"] != generator_hash(bundle["config"]):
        raise ValueError("OCR extension implementation changed after training.")
    for package in ("scikit_learn", "numpy", "pandas", "joblib"):
        if bundle["versions"][package] != versions()[package]:
            raise ValueError(f"{package} differs from OCR extension training.")
    return bundle


def analyze_extension(bundle, original_text, modified, is_ocr):
    model, threshold = bundle["model"], bundle["selected"]["threshold"]
    traces = [normalize_trace(model, text) for text in (original_text, modified["text"])]
    predictions = {}
    for system, field in (("C+OCR", "text"), (ABLATION, "base_text")):
        scores = fixed_scores(model, [trace[field] for trace in traces])
        predictions[system] = {name: {"label": "spam" if score >= threshold else "ham", "score": float(score)}
                               for name, score in zip(("original", "modified"), scores)}
        predictions[system]["threshold"] = threshold
    return predictions, {"model_id": bundle["model_id"], "normalized": traces[1],
                         "recovery": recovery(original_text, modified, traces[1]) if is_ocr else None}
