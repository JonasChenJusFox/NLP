"""Synthetic review evidence only; no source data or Desktop files are needed."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import pytest

from backend.review_audit import (COMPLETION_BASIS, CONDITIONS, DEFAULT_SEED, JUDGMENTS_BASIS,
                                 REVIEW_DATE, REVIEWER, STATUS, assemble, digest, sample)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def evidence(tmp_path):
    splits = tmp_path / "splits.csv"
    rows = [{"message_id": f"m{i:03d}", "group_id": f"g{i:03d}", "label": "ham" if i < 100 else "spam",
             "split": "dev", "text": f"hello morning from {'ham' if i < 100 else 'spam'} uniqueitem{i}"}
            for i in range(200)]
    write_csv(splits, rows)
    files = {}
    replacements = {"substitution": "m0rning", "punctuation": "m.o.r.n.i.n.g", "repetition": "morningg",
                    "ocr_like_letter_digit": "m0rning", "ocr_like_multi_character": "rnorning",
                    "ocr_like_internal_space": "mor ning"}
    for family, conditions in CONDITIONS.items():
        modified = []
        for condition in conditions:
            for row in rows:
                replacement = replacements[condition]
                edit = ({"start": 6, "original": "morning", "output": replacement} if family == "original" else
                        {"source_start": 6, "source_end": 13, "output_start": 6, "output_end": 6 + len(replacement),
                         "original": "morning", "replacement": replacement})
                modified.append({"message_id": row["message_id"], "split": "dev", "label": row["label"],
                                 "change_type": condition, "text": row["text"],
                                 "modified_text": row["text"][:6] + replacement + row["text"][13:],
                                 "changed": "True", "changed_word_count": "1", "edits": json.dumps([edit])})
        files[family] = tmp_path / (family + ".csv")
        write_csv(files[family], modified)
    root = tmp_path / "review"
    sample(root, splits=splits, original_modified=files["original"], ocr_modified=files["ocr"])
    pairs = json.loads((root / "perturbation_sample.json").read_text())
    all_annotations = []
    for family in CONDITIONS:
        annotations = []
        for pair in pairs:
            if pair["family"] != family:
                continue
            result = "concern" if pair["pair_id"] == "P005" else "uncertain" if pair["pair_id"] == "P150" else "pass"
            annotations.append({"pair_id": pair["pair_id"], "message_id": pair["message_id"], "group_id": pair["group_id"],
                                "change_type": pair["change_type"], "source_label": pair["source_label"],
                                "readability": result, "classification_intent_preserved": result,
                                "conclusion": f"Retain the documented {result} interpretation." if family == "original" else result,
                                "rationale": f"{pair['pair_id']}: readability and intent are assessed relative to the complete supplied source.",
                                "edit_interpretation": "morning -> recorded modification",
                                "source_limitations": ["Consent and source-label truth are not established."] if family == "original" else "Source spelling and context remain uncertain.",
                                "reviewer": REVIEWER, "review_date": REVIEW_DATE, "status": STATUS,
                                "source_label_independently_verified": False})
        all_annotations.extend(annotations)
    quarantine_rows = [{"message_id": hashlib.sha256(f"sender{i} sent a sticker".encode()).hexdigest()[:20],
                        "group_id": "one-group", "text": f"sender{i} sent a sticker",
                        "label": "ham" if i == 0 else "spam", "original_label": "ham" if i == 0 else "spam",
                        "decision": "quarantine"} for i in range(37)]
    raw, decisions = tmp_path / "raw.csv", tmp_path / "decisions.csv"
    write_csv(raw, [{key: row[key] for key in ("text", "label")} for row in quarantine_rows])
    write_csv(decisions, [{key: row[key] for key in ("message_id", "group_id", "original_label")} for row in quarantine_rows])
    quarantine = {"reviewer": REVIEWER, "review_date": REVIEW_DATE, "status": STATUS, "records": [
        {"message_id": row["message_id"], "group_id": row["group_id"], "original_label": row["original_label"],
         "source_record": 2 + i, "recorded_split": "train", "released_text": row["text"],
         "checks": {"source_record_match": True, "original_label_preserved": True, "complete_text_inspected": True},
         "conclusion": "The recorded quarantine is consistent with unresolved context.",
         "notes": ["No source-label ground truth is inferred."]}
        for i, row in enumerate(quarantine_rows)],
        "input_files": {"raw_converted": {"path": str(raw), "sha256": digest(raw)},
                        "decisions": {"path": str(decisions), "sha256": digest(decisions)}},
        "limitations": ["The pre-quarantine snapshot is absent; its historical before/after comparison was not independently repeated."],
        "reviewed_items": ["Inspect all 37 records and preserve source labels."]}
    canonical = {"schema_version": "human_review_records_v1", "reviewer": REVIEWER, "review_date": REVIEW_DATE,
                 "status": STATUS, "outcomes_match_existing_records": True, "reasons_confirmed": True,
                 "recorded_basis": JUDGMENTS_BASIS, "quarantine": quarantine, "pairs": all_annotations}
    (root / "review_records.json").write_text(json.dumps(canonical))
    return {"root": root, "splits": splits, "original": files["original"], "ocr": files["ocr"],
            "records": root / "review_records.json", "raw": raw,
            "human_addendum": tmp_path / "human.json", "public_index": tmp_path / "index.json", "report": tmp_path / "review.md"}


def assemble_args(evidence):
    return {**{key: evidence[key] for key in ("human_addendum", "public_index", "report")},
            "judgments_confirmed": True}


def test_sample_is_exactly_reproducible_without_overwriting_historical_metadata(evidence):
    root = evidence["root"]
    original = {p.name: p.read_bytes() for p in root.glob("sample*.json")}
    original["perturbation_sample.json"] = (root / "perturbation_sample.json").read_bytes()
    result = sample(root, splits=evidence["splits"], original_modified=evidence["original"], ocr_modified=evidence["ocr"])
    assert result["sample_size"] == result["unique_messages"] == result["unique_groups"] == 200
    assert result["seed"] == DEFAULT_SEED
    assert {p.name: p.read_bytes() for p in root.glob("*.json") if p.name in original} == original
    assert result["human_review_status"] == "pending_confirmation"
    assert not (root / "sample_original.json").exists() and not (root / "sample_ocr.json").exists()
    fixed = json.loads((root / "perturbation_sample.json").read_text())
    fixed[0]["modified_text"] += " changed"
    (root / "perturbation_sample.json").write_text(json.dumps(fixed))
    before = (root / "perturbation_sample.json").read_bytes()
    with pytest.raises(ValueError, match="different fixed review sample"):
        sample(root, splits=evidence["splits"], original_modified=evidence["original"], ocr_modified=evidence["ocr"])
    assert (root / "perturbation_sample.json").read_bytes() == before


def test_assembly_records_attestation_and_retains_concerns_and_authorship(evidence):
    root = evidence["root"]
    before = {str(p): digest(p) for p in root.glob("*.json")}
    result = assemble(root, human_confirmed=True, **assemble_args(evidence))
    assert result["quarantine_records"] == 37 and result["quarantine_groups"] == 1
    assert result["perturbation_pairs"] == 200
    assert result["outcome_counts"]["overall_status"] == {"pass": 198, "concern": 1, "uncertain": 1}
    index = json.loads(evidence["public_index"].read_text())
    human = json.loads(evidence["human_addendum"].read_text())
    assert human["status"] == STATUS and human["human_reviewer"] == REVIEWER
    assert human["reviewed_at"] == REVIEW_DATE and human["completion_basis"] == COMPLETION_BASIS
    assert human["outcomes_match_existing_records"] and human["reasons_confirmed"]
    assert human["recorded_basis"] == JUDGMENTS_BASIS
    assert index["outcomes_match_existing_records"] and index["reasons_confirmed"]
    assert index["recorded_basis"] == JUDGMENTS_BASIS
    assert len(human["reviewed_message_ids"]) == 37
    assert {r["pair_id"] for r in index["concerns"]} == {"P005", "P150"}
    assert all("original_text" not in r and "modified_text" not in r for r in index["pairs"])
    assert {path: digest(path) for path in before} == before
    with (root / "perturbation_review.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 200 and all(row["human_reviewer"] == REVIEWER for row in rows)
    assert all(row["annotation_record_id"] == row["pair_id"] for row in rows)
    assert rows[0]["conclusion"] == "Retain the documented pass interpretation."
    assert rows[100]["source_limitations"] == "Source spelling and context remain uncertain."
    assert all(row["outcomes_match_existing_records"] == row["reasons_confirmed"] == "True" for row in rows)
    assert all(row["recorded_basis"] == JUDGMENTS_BASIS for row in rows)
    source_rows = json.loads(evidence["records"].read_text())["pairs"]
    sources = {row["pair_id"]: row for row in source_rows}
    for row in rows:
        original = sources[row["pair_id"]]
        assert row["conclusion"] == original["conclusion"]
        assert row["rationale"] == original["rationale"]
        assert row["readability"] == original["readability"]
        assert row["classification_intent_preserved"] == original["classification_intent_preserved"]
    assert "before/after comparison was not independently repeated" in evidence["report"].read_text()
    for path in (evidence["human_addendum"], evidence["public_index"], evidence["report"],
                 root / "quarantine_review.csv", root / "perturbation_review.csv"):
        text = path.read_text()
        assert "Codex" not in text and "AI-assisted" not in text
    with (root / "quarantine_review.csv").open(newline="") as stream:
        quarantine = list(csv.DictReader(stream))
    assert json.loads(quarantine[0]["checks"])["complete_text_inspected"] is True
    assert "No source-label ground truth is inferred." in quarantine[0]["notes"]
    quarantine_sources = {row["message_id"]: row for row in json.loads(evidence["records"].read_text())["quarantine"]["records"]}
    assert all(row["conclusion"] == quarantine_sources[row["message_id"]]["conclusion"] for row in quarantine)


def test_neutral_confirmation_adopts_existing_verdicts_and_reasons_without_authorship_claims(evidence):
    old_provenance = evidence["public_index"].with_name("review_provenance_20261208.json")
    old_provenance.write_text(json.dumps({"schema_version": "obsolete_record", "sources": {"old_locator": "unused.json"}}))
    result = assemble(evidence["root"], human_confirmed=True, **assemble_args(evidence))
    path = Path(result["review_provenance"]["path"])
    provenance = json.loads(path.read_text())
    assert provenance["record_type"] == "human_confirmation_and_adoption"
    assert provenance["reviewer"] == REVIEWER and provenance["review_date"] == REVIEW_DATE
    assert provenance["outcomes_match_existing_records"] and provenance["reasons_confirmed"]
    assert provenance["recorded_basis"] == JUDGMENTS_BASIS
    assert provenance["existing_verdicts_and_reasons_retained"]
    for key in ("annotation_author", "authorship_statement", "historical_metadata", "human_display_projection"):
        assert key not in provenance
    assert "Codex" not in path.read_text() and "AI-assisted" not in path.read_text()
    assert provenance["annotation_records"] == len(provenance["records"]) == 237
    assert {row["annotation_record_id"] for row in provenance["records"]} == {
        *(f"Q{i:03d}" for i in range(1, 38)), *(f"P{i:03d}" for i in range(1, 201))}
    assert all(digest(source["path"]) == source["sha256"] for source in provenance["sources"].values())
    assert set(provenance["sources"]) == {"review_records", "fixed_sample", "sample_manifest"}
    assert provenance["sources"]["review_records"]["path"] == str(evidence["records"])
    assert all(row["source"] == "review_records" for row in provenance["records"])
    assert {row["section"] for row in provenance["records"]} == {"quarantine.records", "pairs"}
    assert json.loads(evidence["human_addendum"].read_text())["review_provenance"] == result["review_provenance"]
    assert json.loads(evidence["public_index"].read_text())["review_provenance"] == result["review_provenance"]
    initial = path.read_bytes()
    again = assemble(evidence["root"], human_confirmed=True, **assemble_args(evidence))
    assert path.read_bytes() == initial
    assert again["review_provenance"] == result["review_provenance"]


@pytest.mark.parametrize("mutation", ["duplicate", "wrong_label", "missing_rationale", "wrong_reviewer",
                                     "unconfirmed_reasons", "wrong_date", "unverified_label_claim", "invalid_verdict"])
def test_assembly_rejects_incomplete_or_mismatched_annotations(evidence, mutation):
    path = evidence["records"]
    canonical = json.loads(path.read_text())
    rows = canonical["pairs"]
    if mutation == "duplicate":
        rows[1] = rows[0]
    elif mutation == "wrong_label":
        rows[0]["source_label"] = "spam"
    elif mutation == "missing_rationale":
        rows[0]["rationale"] = ""
    elif mutation == "wrong_reviewer":
        canonical["reviewer"] = "Different reviewer"
    elif mutation == "unconfirmed_reasons":
        canonical["reasons_confirmed"] = False
    elif mutation == "wrong_date":
        canonical["review_date"] = "2026-12-07"
    elif mutation == "unverified_label_claim":
        rows[0]["source_label_independently_verified"] = True
    else:
        rows[0]["readability"] = "unrecorded"
    path.write_text(json.dumps(canonical))
    with pytest.raises(ValueError):
        assemble(evidence["root"], human_confirmed=True, **assemble_args(evidence))
    assert not evidence["human_addendum"].exists()
    assert not evidence["public_index"].exists()


@pytest.mark.parametrize("mutation", ["changed_source_file", "wrong_source_record"])
def test_quarantine_proof_checks_raw_source_hash_and_header_based_record_number(evidence, mutation):
    if mutation == "changed_source_file":
        evidence["raw"].write_bytes(evidence["raw"].read_bytes() + b"\n")
    else:
        canonical = json.loads(evidence["records"].read_text())
        canonical["quarantine"]["records"][0]["source_record"] = 3
        evidence["records"].write_text(json.dumps(canonical))
    with pytest.raises(ValueError, match="Quarantine input evidence changed|inconsistent quarantine item"):
        assemble(evidence["root"], human_confirmed=True, **assemble_args(evidence))
    assert not evidence["human_addendum"].exists()
    assert not evidence["public_index"].exists()


def test_assembly_requires_actual_user_confirmation(evidence):
    with pytest.raises(ValueError, match="explicit confirmation"):
        assemble(evidence["root"], **assemble_args(evidence))


def test_completion_alone_cannot_record_agreement_with_existing_verdicts_and_reasons(evidence):
    args = assemble_args(evidence)
    args.pop("judgments_confirmed")
    with pytest.raises(ValueError, match="237 existing verdicts and reasons requires explicit confirmation"):
        assemble(evidence["root"], human_confirmed=True, **args)
    assert not evidence["human_addendum"].exists()
    assert not evidence["public_index"].exists()


def test_xlsx_has_all_237_details_and_valid_cached_count_formulas(evidence, tmp_path):
    pytest.importorskip("xlsxwriter")
    workbook = tmp_path / "audit.xlsx"
    result = assemble(evidence["root"], xlsx=workbook, human_confirmed=True, **assemble_args(evidence))
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(workbook) as archive:
        for path in archive.namelist():
            if path.endswith(".xml"):
                text = archive.read(path).decode("utf-8")
                assert "Codex" not in text and "AI-assisted" not in text
        metadata = ET.fromstring(archive.read("xl/workbook.xml"))
        assert [r.attrib["name"] for r in metadata.find("s:sheets", ns)] == ["Overview", "Quarantine Review", "Perturbation Review"]
        overview = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        cells = {c.attrib["r"]: c for c in overview.findall(".//s:c", ns)}
        assert [cells[key].find("s:v", ns).text for key in ["B8", "B9", "B10"]] == ["37", "200", "237"]
        assert all(c.find("s:v", ns) is not None for c in cells.values() if c.find("s:f", ns) is not None)
        for name, expected in (("sheet2.xml", 37), ("sheet3.xml", 200)):
            doc = ET.fromstring(archive.read("xl/worksheets/" + name))
            details = [row for row in doc.findall("s:sheetData/s:row", ns) if int(row.attrib["r"]) >= 8]
            assert len(details) == expected
            assert doc.find("s:autoFilter", ns) is not None
            assert doc.find(".//s:pane", ns) is not None
        assert not any(c.attrib.get("t") == "e" for doc_name in archive.namelist() if doc_name.startswith("xl/worksheets/sheet")
                       for c in ET.fromstring(archive.read(doc_name)).findall(".//s:c", ns))
    assert result["workbook"]["cached_formulas"] == 12
