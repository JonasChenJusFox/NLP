import copy
import gzip
import json
import random
import string

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from backend.api import create_app

from backend.models import DEFAULT_CONFIG, file_hash, load_bundle, predictions, spam_scores
from backend.ocr_experiment import (ABLATION, build_extension, conditions, evaluate, fixed_scores,
                                    freeze, load_extension, original_bundle, train)
from backend.ocr_text import (SUBTYPES, OCRNormalizer, load_ocr_config, normalize_trace,
                              perturb_extension, perturb_ocr, project_span, recovery)
from backend.text import METHODS, message_seed, perturb
from backend.train import train as train_original


@pytest.fixture
def config():
    return load_ocr_config()


@pytest.mark.parametrize("subtype", SUBTYPES)
def test_one_original_word_one_operation_and_offsets(config, subtype):
    text = "😀 call tomorrow morning winner now https://example.com/hello 12345"
    for seed in range(30):
        result = perturb_ocr(text, seed, config, subtype)
        assert result == perturb_ocr(text, seed, config, subtype)
        assert result["changed_word_count"] == result["edit_operation_count"] == 1
        assert sum(t["changed"] for t in result["tokens"]) == 1
        edit = result["edits"][0]
        a, b = edit["source_start"], edit["source_end"]
        c, d = edit["output_start"], edit["output_end"]
        assert text[a:b] == edit["original"]
        assert result["text"][c:d] == edit["replacement"]
        assert result["text"] == text[:a] + edit["replacement"] + text[b:]
        local_start = edit["operation_source_start"] - a
        local_end = edit["operation_source_end"] - a
        assert edit["replacement"] == edit["original"][:local_start] + edit["operation_replacement"] + edit["original"][local_end:]


@pytest.mark.parametrize("word,replacement", [("team", "tearn"), ("corner", "comer")])
def test_length_changing_confusion_is_one_edit(config, word, replacement):
    result = perturb_ocr(word, 4, config, "multi_character")
    assert result["text"] == replacement
    assert result["edit_operation_count"] == 1
    assert result["edits"][0]["output_end"] != result["edits"][0]["source_end"]


def test_whitespace_counts_one_source_word(config):
    result = perturb_ocr("winner", 3, config, "internal_space")
    assert result["text"].count(" ") == 1
    assert result["changed_word_count"] == 1
    assert result["edits"][0]["original"] == "winner"
    assert result["edits"][0]["operation_original"] == ""


@pytest.mark.parametrize("subtype", (None, *SUBTYPES))
def test_protected_spans_and_unchanged_cases(config, subtype):
    text = "https://example.com/morning?o=1 www.hello.com call+morning@example.org +1 212-555-0199 0123 12.50 1st 😀 ſſſ KKK"
    result = perturb_ocr(text, 42, config, subtype)
    assert result["text"] == text
    assert not result["changed"]
    assert not result["edits"]
    assert result["changed_word_count"] == 0
    norm = OCRNormalizer(config).fit(["call morning hello corner"] * 6)
    assert norm.normalize(text)["text"] == text


def test_existing_perturbations_delegate_exactly(config):
    for method in METHODS:
        assert perturb_extension("free prize", method, 91, config) == perturb("free prize", method, 91)
    with pytest.raises(ValueError):
        perturb_extension("free", "unknown")


def test_label_and_row_order_independence_and_no_subtype_fallback(config):
    rows = pd.DataFrame({"message_id": ["a", "b"], "text": ["call morning winner", "zzz"], "label": ["spam", "ham"]})
    swapped = rows.iloc[::-1].copy()
    swapped["label"] = ["spam", "ham"]
    left, right = conditions(rows, config), conditions(swapped, config)
    for name in list(left)[1:]:
        assert left[name]["details"] == list(reversed(right[name]["details"]))
    assert message_seed(42, "a") != message_seed(42, "b")
    assert not perturb_ocr("winner", 1, config, "letter_digit")["changed"]
    # The aggregate does not switch subtypes just to force coverage.
    choices = [perturb_ocr("winner", i, config) for i in range(100)]
    assert any(r["subtype"] == "letter_digit" and not r["changed"] for r in choices)


def test_evidence_gates_known_words_names_and_no_global_replacement(config):
    norm = OCRNormalizer(config).fit(["claim summer prize call hello winner now corner"] * 6)
    assert norm.normalize("claim surnmer prize")["text"] == "claim summer prize"
    assert norm.normalize("claim win ner now")["text"] == "claim winner now"
    for text in ("claim Surnmer prize", "claim SURNMER prize", "J0nas iPhone NHS", "claim xyz prize", "rn 0 1 12345 1st"):
        assert norm.normalize(text)["text"] == text
    # Inverse patterns alone and OOV alone do not authorize a correction.
    assert norm.normalize("surnmer")["text"] == "surnmer"
    assert any(r["original"] == "surnmer" and r["reason"] == "accepted"
               for r in norm.normalize("claim surnmer prize")["records"])
    known = OCRNormalizer(config).fit(["claim surnmer prize"] + ["claim summer prize"] * 20)
    result = known.normalize("claim surnmer prize")
    assert result["text"] == "claim surnmer prize"
    assert any(r["reason"] == "known_word" for r in result["records"])
    counts = norm.vocabulary_.copy()
    norm.transform(["new unknown surnmer"])
    assert norm.vocabulary_ == counts


def test_ambiguous_candidates_abstain(config):
    norm = OCRNormalizer(config).fit(["the modern text", "the rnodem text"] * 6)
    result = norm.normalize("the rnodern text")
    assert result["text"] == "the rnodern text"
    record = next(r for r in result["records"] if r["original"] == "rnodern")
    assert record["reason"] == "ambiguous"
    assert {c["text"] for c in record["candidates"] if c["df"] >= 5} == {"modern", "rnodem"}


def test_valid_fragments_and_arbitrary_boundaries_not_merged(config):
    norm = OCRNormalizer(config).fit(["home town hometown", "some body somebody", "claim winner now"] * 6)
    for text in ("home town", "some body", "claim win\nner now", "claim Win ner now", "claim win  ner now"):
        assert norm.normalize(text)["text"] == text
    valid = norm.normalize("home town")
    assert any(r["reason"] == "valid_fragments" for r in valid["records"])


def test_insufficient_training_and_context_evidence(config):
    assert OCRNormalizer(config).fit(["claim summer prize"]).normalize("claim surnmer prize")["text"] == "claim surnmer prize"
    norm = OCRNormalizer(config).fit(["summer"] * 6)
    result = norm.normalize("claim surnmer prize")
    assert result["text"] == "claim surnmer prize"
    assert any(r["reason"] == "insufficient_context" for r in result["records"])


def test_span_projection_accounts_for_prior_changes_and_crossing_boundaries():
    edits = [{"input_start": 0, "input_end": 4, "output": "ab"},
             {"input_start": 6, "input_end": 12, "output": "winner"}]
    assert project_span(6, 12, edits) == (4, 10)
    assert project_span(7, 12, edits) is None


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("ocr-smoke")
    rng = random.Random(52)
    rows = []
    for split, count in (("train", 30), ("dev", 8), ("test", 8)):
        for label in ("ham", "spam"):
            prefix = "claim summer winner prize call now" if label == "spam" else "hello corner meeting tomorrow friend"
            for i in range(count):
                suffix = " ".join("".join(rng.choices(string.ascii_lowercase, k=8)) for _ in range(3))
                message_id = f"{split}-{label}-{i}"
                rows.append({"message_id": message_id, "text": prefix + " " + suffix,
                             "label": label, "split": split, "group_id": message_id})
    splits = root / "splits.csv"
    pd.DataFrame(rows).to_csv(splits, index=False)
    config = json.loads(DEFAULT_CONFIG.read_text())
    config.update(lr_c_values=[1.0], decision_thresholds=[0.5])
    config_path = root / "base_config.json"
    config_path.write_text(json.dumps(config))
    original = root / "original.joblib"
    train_original(splits, config_path, original)
    extension_path = root / "extension.joblib"
    extension = train(splits, original, output=extension_path)
    return root, splits, original, extension_path, extension


def test_exact_recovery_after_multichar_and_split_edits(experiment, config):
    model = experiment[-1]["model"]
    for source, subtype in (("claim summer prize", "multi_character"), ("summer winner prize", "internal_space")):
        # Choose the intended word without assuming output-token positions.
        variant = next(perturb_ocr(source, i, config, subtype) for i in range(100)
                       if perturb_ocr(source, i, config, subtype)["edits"][0]["original"] in {"summer", "winner"})
        trace = normalize_trace(model, variant["text"])
        result = recovery(source, variant, trace)
        assert result["eligible"] and result["exact"]
        assert result["whole_message_exact"]
    unchanged = perturb_ocr("zzz", 42, config, "letter_digit")
    assert not recovery("zzz", unchanged, normalize_trace(model, "zzz"))["eligible"]


def test_training_only_evidence_and_fixed_model_components(experiment):
    _, splits, original_path, extension_path, bundle = experiment
    model = bundle["model"]
    rows = pd.read_csv(splits)
    heldout = set(" ".join(rows.loc[rows.split.ne("train"), "text"]).split()) - set(" ".join(rows.loc[rows.split.eq("train"), "text"]).split())
    assert heldout
    assert not heldout.intersection(model.named_steps["ocr"].vocabulary_)
    texts = ["claim surnmer prize", "claim win ner now"]
    traces = [normalize_trace(model, text) for text in texts]
    clf, vectorizer = model.named_steps["classifier"], model.named_steps["tfidf"]
    assert np.allclose(fixed_scores(model, [t["text"] for t in traces]), spam_scores(model, "C+OCR", texts))
    threshold = bundle["selected"]["threshold"]
    before = predictions(fixed_scores(model, [t["base_text"] for t in traces]), threshold)
    assert before.shape == (2,)
    assert model.named_steps["classifier"] is clf and model.named_steps["tfidf"] is vectorizer
    _, provenance = original_bundle(splits, original_path)
    assert load_extension(extension_path, splits, provenance)["model_id"] == bundle["model_id"]
    assert load_bundle(original_path)["implementation_sha256"] == provenance["implementation_sha256"]


def test_reports_denominators_and_freeze_then_test(experiment):
    root, splits, original, extension_path, bundle = experiment
    original_hash, extension_hash = file_hash(original), file_hash(extension_path)
    dev = root / "dev"
    report = evaluate(splits, original, extension_path, output=dev)
    assert len(report) == 78
    aggregate = report.query("change_type == 'ocr_like' and scope == 'full'")
    assert aggregate.n.eq(16).all()  # Each source occurs once, not once per subtype.
    matched = report.query("scope == 'matched'")
    assert matched.groupby(["system", "change_type"]).n.nunique().eq(1).all()
    modified = pd.read_csv(dev / "modified.csv")
    correction = pd.read_csv(dev / "correction_metrics.csv")
    for condition in modified.change_type.unique():
        denominator = modified.loc[modified.change_type.eq(condition), "changed"].sum()
        selected = correction.query("change_type == @condition and label == 'all' and subtype == 'all'")
        assert selected.corrupted_source_spans.eq(denominator).all()
        assert selected.exact_recovered.le(denominator).all()
    clean = correction.query("change_type == 'clean' and label == 'all'")
    assert clean.n.eq(16).all()
    assert clean.corrupted_source_spans.eq(0).all()
    assert clean.exact_recovery_rate.isna().all()
    run = json.loads((dev / "run.json").read_text())
    assert run["fixed_model_ablation"]["threshold"] == bundle["selected"]["threshold"]
    predictions_frame = pd.read_csv(dev / "predictions.csv")
    paired = predictions_frame.loc[predictions_frame.system.isin(["C+OCR", ABLATION])]
    assert paired.model_id.nunique() == paired.threshold.nunique() == 1
    with gzip.open(dev / "normalization_audit.jsonl.gz", "rt") as stream:
        assert json.loads(next(stream))["system"] == "C"
    summary = json.loads((dev / "error_summary.json").read_text())
    assert "exact_recovery_incorrect_classification" in summary["counts"]
    with pytest.raises(ValueError, match="freeze record"):
        evaluate(splits, original, extension_path, "test", root / "unfrozen")
    freeze_path = root / "freeze.json"
    freeze(splits, original, extension_path, dev, freeze_path)
    evaluate(splits, original, extension_path, "test", root / "test", freeze_path=freeze_path)
    with pytest.raises(ValueError, match="already been test"):
        evaluate(splits, original, extension_path, "test", root / "repeat", freeze_path=freeze_path)
    assert file_hash(original) == original_hash
    assert file_hash(extension_path) == extension_hash


def test_reject_changed_provenance_and_no_overwrites(experiment, tmp_path):
    root, splits, original, extension, _ = experiment
    with pytest.raises(ValueError, match="already exists"):
        train(splits, original, output=extension)
    changed = tmp_path / "changed.csv"
    changed.write_bytes(splits.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="split hash"):
        original_bundle(changed, original)
    _, provenance = original_bundle(splits, original)
    wrong = copy.deepcopy(provenance)
    wrong["artifact_sha256"] = "changed"
    with pytest.raises(ValueError, match="provenance changed"):
        load_extension(extension, splits, wrong)


def test_empty_matched_scopes_are_undefined(experiment, tmp_path):
    _, splits, original, _, _ = experiment
    config = load_ocr_config()
    config["perturbation"]["min_word_length"] = 1000
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    report = evaluate(splits, original, config_path=path, output=tmp_path / "empty-matched")
    matched = report.query("scope == 'matched'")
    assert matched.n.eq(0).all()
    assert matched.spam_f1.isna().all()


def test_opt_in_demo_predictions_and_fixed_model_ablation(experiment):
    _, _, original, extension_path, bundle = experiment
    with TestClient(create_app(original, extension_path)) as client:
        assert client.get("/api/health").json()["ocr_model_id"] == bundle["model_id"]
        for subtype in SUBTYPES:
            response = client.post("/api/analyze", json={"text": "claim summer winner prize call now",
                "method": "ocr_like", "subtype": subtype, "seed": 42})
            assert response.status_code == 200
            result = response.json()
            assert result["modified"]["subtype"] == subtype
            assert result["modified"]["changed_word_count"] == 1
            assert set(result["predictions"]) == {"majority", "A", "B", "C", "C+OCR", ABLATION}
            trace = normalize_trace(bundle["model"], result["modified"]["text"])
            assert result["ocr"]["normalized"] == trace
            assert result["ocr"]["recovery"] == recovery(result["original_text"], result["modified"], trace)
            for system, field in (("C+OCR", "text"), (ABLATION, "base_text")):
                score = fixed_scores(bundle["model"], [trace[field]])[0]
                assert result["predictions"][system]["modified"]["score"] == pytest.approx(score)
                assert result["predictions"][system]["threshold"] == bundle["selected"]["threshold"]
        default = client.post("/api/analyze", json={"text": "claim summer prize"}).json()
        opted = client.post("/api/analyze", json={"text": "claim summer prize", "include_ocr": True}).json()
        assert "ocr" not in default
        assert opted["ocr"]["recovery"] is None
        for system in default["predictions"]:
            assert default["predictions"][system] == opted["predictions"][system]
        for invalid in ({"text": "hello", "subtype": "internal_space"},
                        {"text": "hello", "method": "ocr_like", "subtype": "unknown"},
                        {"text": "hello", "include_ocr": "true"}, {"text": "hello", "include_ocr": None}):
            assert client.post("/api/analyze", json=invalid).status_code == 422


def test_missing_and_incompatible_ocr_do_not_break_original_api(experiment, tmp_path):
    _, _, original, extension_path, _ = experiment
    incompatible = joblib.load(extension_path)
    incompatible["original"]["model_id"] = "wrong-original"
    bad = tmp_path / "incompatible.joblib"
    joblib.dump(incompatible, bad)
    for path in (tmp_path / "missing.joblib", bad):
        with TestClient(create_app(original, path)) as client:
            health = client.get("/api/health").json()
            assert health["models_ready"] and not health["ocr_ready"]
            assert client.post("/api/analyze", json={"text": "claim free prize"}).status_code == 200
            for fields in ({"method": "ocr_like"}, {"include_ocr": True}):
                assert client.post("/api/analyze", json={"text": "claim free prize", **fields}).status_code == 503


@pytest.mark.parametrize("payload", [
    pytest.param(b"", id="empty-artifact"),
    pytest.param(b"Pmissing\n.", id="invalid-persistent-reference"),
    pytest.param(b"\x80", id="truncated-pickle-protocol"),
    pytest.param(b"\x80\x04G\x00", id="truncated-pickle-float"),
])
def test_corrupt_optional_ocr_artifact_keeps_original_api_available(experiment, tmp_path, payload):
    _, _, original, _, _ = experiment
    corrupt = tmp_path / "corrupt-ocr.joblib"
    corrupt.write_bytes(payload)
    with TestClient(create_app(original, corrupt)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["models_ready"]
        assert health.json()["ocr_ready"] is False
        assert health.json()["ocr_model_id"] is None
        response = client.post("/api/analyze", json={"text": "claim free prize"})
        assert response.status_code == 200
        assert set(response.json()["predictions"]) == {"majority", "A", "B", "C"}
        assert "ocr" not in response.json()
        for fields in ({"method": "ocr_like"}, {"include_ocr": True}):
            assert client.post("/api/analyze", json={"text": "claim free prize", **fields}).status_code == 503
