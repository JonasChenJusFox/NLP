"""Export frozen OCR weights, training evidence and Python API parity fixtures."""

import json
import sys
from pathlib import Path

from export_model import encoded_floats, sha256

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from backend.api import create_app
from backend.ocr_experiment import load_extension, original_bundle
from backend.ocr_text import OCRNormalizer, load_ocr_config


def evidence(normalizer):
    words = sorted(set(normalizer.vocabulary_) | {word for pair in normalizer.context_ for word in pair})
    indices = {word: index for index, word in enumerate(words)}
    context_deltas, previous = [], 0
    for (a, b), count in sorted(normalizer.context_.items()):
        key = indices[a] * len(words) + indices[b]
        context_deltas.extend((key - previous, count))
        previous = key
    return {"evidence_format": "indexed_context_deltas_v1", "config": normalizer.config_, "words": words,
            "document_frequency": [normalizer.vocabulary_[word] for word in words],
            "token_frequency": [normalizer.frequency_[word] for word in words],
            "context_deltas": context_deltas}


def main():
    source = ROOT / "artifacts/ocr_extension/models.joblib"
    original, provenance = original_bundle(ROOT / "data/processed/splits.csv", ROOT / "artifacts/models.joblib",
                                           ROOT / "reports/freeze.json")
    bundle = load_extension(source, ROOT / "data/processed/splits.csv", provenance)
    freeze = json.loads((ROOT / "reports/ocr_extension/freeze.json").read_text())
    for key in ("model_id", "split_sha256", "original", "extension_sha256", "generator_sha256", "config", "selected"):
        if freeze[key] != bundle[key]:
            raise ValueError(f"OCR freeze mismatch: {key}")
    if freeze["artifact_sha256"] != sha256(source.read_bytes()):
        raise ValueError("OCR artifact changed after freeze.")
    model = bundle["model"]
    vectorizer, classifier = model.named_steps["tfidf"], model.named_steps["classifier"]
    parameters = vectorizer.get_params()
    expected = {"analyzer": "word", "lowercase": True, "strip_accents": None, "stop_words": None,
                "binary": False, "sublinear_tf": True, "norm": "l2", "use_idf": True,
                "token_pattern": r"(?u)\b\w\w+\b"}
    if any(parameters[key] != value for key, value in expected.items()):
        raise ValueError("Unsupported OCR vectorizer parameters.")
    if list(classifier.classes_) != ["ham", "spam"] or classifier.coef_.shape[0] != 1:
        raise ValueError("Unexpected OCR classifier classes.")
    features = vectorizer.get_feature_names_out().tolist()
    assert all(vectorizer.vocabulary_[feature] == index for index, feature in enumerate(features))
    idf, idf_hash = encoded_floats(vectorizer.idf_)
    coefficients, coefficient_hash = encoded_floats(classifier.coef_[0])
    base = model.named_steps["normalize"]
    data = {"format_version": 1, "model_id": bundle["model_id"], "original_model_id": original["model_id"],
            "extension_sha256": bundle["extension_sha256"], "generator_sha256": bundle["generator_sha256"],
            "split_sha256": bundle["split_sha256"], "config": bundle["config"],
            "selected": {"C+OCR": bundle["selected"]}, "normalizer": {
                "vocabulary": dict(sorted(base.vocabulary_.items())), "min_df": base.min_df,
                "protect_content": base.protect_content}, "ocr": evidence(model.named_steps["ocr"]),
            "models": {"C+OCR": {"feature_count": len(features), "features": features,
                "analyzer": "word", "ngram_range": list(parameters["ngram_range"]),
                "idf_b64": idf, "coef_b64": coefficients, "intercept": float(classifier.intercept_[0])}}}
    output = ROOT / "cloudflare-demo/edge/ocr-data.json"
    payload = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    output.write_bytes(payload)
    texts = ["claim summer winner prize call now", "hello corner meeting tomorrow friend",
             "claim surnmer prize", "claim win ner now", "the rnodern text", "home town some body",
             "https://example.com/morning?o=1 hello@example.org +1 212-555-0199 0123 1st",
             "😀 call tomorrow morning winner now", "J0nas NHS Surnmer iPhone", "zzz",
             "ſſſ KKK 你好 café", "claim\twin\nner now", "free  prize", "__proto__ constructor",
             "CLAIM SUMMER PRIZE", "coffee tomorrow at 3pm"]
    requests = []
    with TestClient(create_app()) as client:
        for text in texts:
            for subtype in (None, "letter_digit", "multi_character", "internal_space"):
                for seed in (0, 4, 42, 4294967295):
                    request = {"text": text, "method": "ocr_like", "seed": seed}
                    if subtype is not None:
                        request["subtype"] = subtype
                    response = client.post("/api/analyze", json=request)
                    assert response.status_code == 200, response.text
                    requests.append({"request": request, "expected": response.json()})
        for text in texts[:4]:
            for method in ("substitution", "punctuation", "repetition"):
                request = {"text": text, "method": method, "include_ocr": True}
                response = client.post("/api/analyze", json=request)
                assert response.status_code == 200
                requests.append({"request": request, "expected": response.json()})
    norm = OCRNormalizer(load_ocr_config()).fit([
        "claim summer winner prize call hello now corner", "the modern text", "the rnodem text",
        "home town hometown some body somebody"] * 6)
    checks = texts + ["claim win ner now", "claim surnmer prize", "the rnodern text", "surnmer",
                      "claim sumrner prize", "claim Win ner now", "claim win  ner now", "hello c0rner now"]
    fixtures = {"model_id": bundle["model_id"], "scope": "Synthetic inputs only; no training or selection.",
                "requests": requests, "stages": [{"spec": evidence(norm), "cases": [
                    {"text": text, "expected": norm.normalize(text)} for text in checks]}]}
    fixture_path = ROOT / "cloudflare-demo/tests/ocr-fixtures.json"
    fixture_path.write_text(json.dumps(fixtures, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {"model_id": bundle["model_id"], "original_model_id": original["model_id"],
                "source_joblib_sha256": sha256(source.read_bytes()), "export_sha256": sha256(payload),
                "freeze_sha256": sha256((ROOT / "reports/ocr_extension/freeze.json").read_bytes()),
                "bytes": len(payload), "idf_float64_le_sha256": idf_hash,
                "coefficient_float64_le_sha256": coefficient_hash, "feature_count": len(features),
                "api_fixture_cases": len(requests), "fixtures_sha256": sha256(fixture_path.read_bytes()),
                "float_format": "IEEE754 Float64 little-endian, base64", "new_training": False}
    output.with_name("ocr-export-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
