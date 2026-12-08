"""OOXML checks for formulas, cached values and retained demonstration cases."""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import pytest

xlsxwriter = pytest.importorskip("xlsxwriter")

from backend.workbook_report import (NS, _interval_status, build_workbook,
                                      read_xlsx_snapshot, verify_workbook)


def assert_english_workbook(snapshot):
    for name, sheet in snapshot["sheets"].items():
        assert not re.search(r"[\u3400-\u9fff]", name)
        for address, cell in sheet["cells"].items():
            if isinstance(cell["value"], str):
                assert not re.search(r"[\u3400-\u9fff]", cell["value"]), (name, address, cell["value"])


def metric(system, condition, scope, version, tn=51, fp=4, fn=3, tp=32):
    return {"system": system, "change_type": condition, "scope": scope, "text_version": version,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n": tn + fp + fn + tp,
            "n_ham": tn + fp, "n_spam": fn + tp,
            "spam_precision": tp / (tp + fp), "spam_recall": tp / (tp + fn),
            "spam_f1": 2 * tp / (2 * tp + fp + fn), "ham_fpr": fp / (tn + fp),
            "threshold": .5, "lr_c": 2, "feature_cap": 60000, "actual_features": 60000,
            "model_id": "candidate-c60" if system.startswith("C60") else "original", "selection_policy": "dev_only"}


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    import backend.workbook_report as module
    monkeypatch.setattr(module, "DEFAULT_REFERENCE", tmp_path / "absent-reference.xlsx")
    fair = []
    systems = ("A_original", "B_original", "C_original", "B60_t05", "C60_selected", "C60_t05", "C60_lr2_t05")
    for system in systems:
        fair.append(metric(system, "clean", "full", "clean"))
        for condition in ("substitution", "punctuation", "repetition"):
            fair.extend([metric(system, condition, "matched", "clean"), metric(system, condition, "matched", "modified")])
    original = [{**row, "system": row["system"][0]} for row in fair if row["system"] in systems[:3]]
    ocr = []
    for system in ("C", "C+OCR", "C+OCR_without_ocr"):
        ocr.extend([metric(system, "clean", "full", "clean"), metric(system, "ocr_like", "matched", "clean"),
                    metric(system, "ocr_like", "matched", "modified", tn=52 if system == "C+OCR" else 51, fp=3 if system == "C+OCR" else 4)])
    def absolute(rows):
        return [{"unit": "group", "system": row["system"], "change_type": row["change_type"], "scope": row["scope"],
                 "text_version": row["text_version"], "model_id": row["model_id"], "metric": measure,
                 "n_messages": row["n"], "n_groups": 87, "estimate": row[measure],
                 "ci_low": row[measure] - .002, "ci_high": row[measure] + .002, "valid_resamples": 10000}
                for row in rows for measure in ("spam_f1", "ham_fpr")]
    fair_contrasts = []
    for condition in ("substitution", "punctuation", "repetition"):
        fair_contrasts.append({"unit": "group", "system": "C60_t05", "left": "C60_t05", "right": "B60_t05",
                               "change_type": condition, "scope": "matched", "text_version": "modified",
                               "comparison_kind": "system_comparison", "metric": "spam_f1", "n_messages": 90,
                               "n_groups": 87, "estimate": 0, "ci_low": -.01, "ci_high": 0,
                               "valid_resamples": 10000, "left_model_id": "candidate-c60", "right_model_id": "original"})
    left = next(row for row in ocr if row["system"] == "C+OCR" and row["change_type"] == "ocr_like" and row["text_version"] == "modified")
    right = next(row for row in ocr if row["system"] == "C" and row["change_type"] == "ocr_like" and row["text_version"] == "modified")
    ocr_contrasts = [{"unit": "group", "system": "C+OCR", "left": "C+OCR", "right": "C", "change_type": "ocr_like",
                      "scope": "matched", "text_version": "modified", "comparison_kind": "system_comparison",
                      "metric": "spam_f1", "n_messages": 90, "n_groups": 87, "estimate": left["spam_f1"] - right["spam_f1"],
                      "ci_low": -.001, "ci_high": .02, "valid_resamples": 10000}]
    corrections = [{"system": system, "change_type": "ocr_like", "label": "all", "subtype": "all", "n": 90,
                    "corrupted_source_spans": 10, "exact_recovered": 5 if system == "C+OCR" else 2,
                    "clean_changed_messages": None, "additional_stage_changed_messages": 3 if system == "C+OCR" else 0}
                   for system in ("C", "C+OCR", "C+OCR_without_ocr")]
    recoveries = [{"unit": "group", "system": "C+OCR", "reference_system": "C", "change_type": "ocr_like",
                   "label": "all", "metric": "delta_exact_recovery_rate", "estimate": .3, "ci_low": .2, "ci_high": .4,
                   "comparison": "system_comparison", "valid_resamples": 10000, "n_groups": 9,
                   "analysis_role": "primary", "resampling_n_messages": 90}]
    joint = []
    transitions = ("correct_to_correct", "correct_to_wrong", "wrong_to_correct", "wrong_to_wrong")
    for status, counts in (("exact_recovery", (3, 1, 1, 0)), ("not_recovered", (4, 0, 0, 1))):
        for transition, count in zip(transitions, counts):
            joint.append({"comparison": "fixed_model_ablation", "system": "C+OCR", "reference_system": "C+OCR_without_ocr",
                          "change_type": "ocr_like", "label": "all", "scope": "matched", "recovery_status": status,
                          "transition": transition, "n_events": count, "n_unique_messages": count, "n_groups": count,
                          "eligible_count": 10, "causal_interpretation": True})
    data = {"fair_metrics": fair, "original_metrics": original, "ocr_metrics": ocr,
            "fair_intervals": absolute(fair), "original_intervals": absolute(original), "ocr_intervals": absolute(ocr),
            "fair_contrasts": fair_contrasts, "original_contrasts": [], "ocr_contrasts": ocr_contrasts,
            "ocr_correction_metrics": corrections, "recovery_intervals": recoveries, "recovery_classification": joint,
            "human_review": {"status": "pending", "human_reviewer": None, "target_record_count": 37},
            "statistics": {"resamples": 10000}, "analysis_manifests": {"recovery": {"seed": 20261207}},
            "protocol": {"config": {"fixed_threshold": .5}, "split_counts": {"train": 100, "dev": 20, "test": 90}},
            "run_manifest": {"selected": {}}, "validation": {"python_tests": {"passed": 161}},
            "protected_originals": {"example.py": {"expected": "abc", "actual": "abc"}},
            "study_status": "supplementary previously-evaluated test", "original_harm": {"events": 38, "unique_messages": 18},
            "sources": {"test": {"path": "example.csv", "sha256": "abc"}}}
    source = tmp_path / "source.json"
    source.write_text(json.dumps(data))
    return source


def test_builder_generates_count_formulas_caches_chart_and_structured_tables(evidence, tmp_path):
    output = tmp_path / "report.xlsx"
    result = build_workbook(evidence, output)
    snapshot = read_xlsx_snapshot(output)
    assert_english_workbook(snapshot)
    assert len(result["sheets"]) == 11
    assert result["native_charts"] == 1 and result["tables"] >= 10
    cells = snapshot["sheets"]["Fair Results"]["cells"]
    assert cells["E8"]["value"] == 51 and cells["E8"]["type"] == "n"
    assert cells["I8"]["formula"] == "SUM(E8:H8)" and cells["I8"]["value"] == 90
    assert cells["L8"]["formula"] == "SUM(F8:G8)" and cells["L8"]["value"] == 7
    assert cells["M8"]["value"] == pytest.approx(83 / 90)
    assert "2*H8" in cells["P8"]["formula"]
    assert cells["P8"]["value"] == pytest.approx(64 / 71)
    assert cells["Q8"]["value"] == pytest.approx(4 / 55)
    assert cells["Q8"]["formula"] == 'IF(J8=0,"",F8/J8)'
    assert snapshot["sheets"]["Fair Results"]["xml"].find("s:sheetViews/s:sheetView/s:pane", NS) is not None
    with ZipFile(output) as archive:
        chart = archive.read(snapshot["charts"][0]).decode()
        assert "'Overview'!" in chart and "C60_t05" in chart


def test_interval_conversions_and_inclusive_zero_status_have_cached_results(evidence, tmp_path):
    output = tmp_path / "report.xlsx"
    build_workbook(evidence, output)
    snapshot = read_xlsx_snapshot(output)
    cells = snapshot["sheets"]["Fair CI"]["cells"]
    contrast_row = next(int(address[1:]) for address, cell in cells.items() if address.startswith("A") and cell["value"] == "contrast")
    assert cells[f"O{contrast_row}"]["formula"] == f'IF(L{contrast_row}="","",L{contrast_row}*100)'
    assert cells[f"R{contrast_row}"]["value"] == "Includes zero"
    assert "<=0" in cells[f"R{contrast_row}"]["formula"] and ">=0" in cells[f"R{contrast_row}"]["formula"]
    assert cells[f"S{contrast_row}"]["formula"].startswith("'Fair Results'!")
    overview = snapshot["sheets"]["Overview"]["cells"]
    assert overview["C11"]["value"] == pytest.approx(30)
    assert overview["D21"]["value"] == "pending"
    assert overview["D23"]["value"] == 161
    assert _interval_status(0, 1) == _interval_status(-1, 0) == "Includes zero"


def test_user_confirmed_dated_review_is_displayed_without_pending_claim(evidence, tmp_path):
    data = json.loads(evidence.read_text())
    data["human_review"].update(status="completed_user_confirmed", human_reviewer="Jonas Chen",
                               reviewed_at="2026-12-08", completion_basis="Explicit user confirmation",
                               outcomes_match_existing_records=True, reasons_confirmed=True)
    data["perturbation_review"] = {"sample_size": 200}
    evidence.write_text(json.dumps(data))
    output = tmp_path / "dated-review.xlsx"
    build_workbook(evidence, output)
    sheets = read_xlsx_snapshot(output)["sheets"]
    overview = sheets["Overview"]["cells"]
    assert overview["D21"]["value"] == "completed_user_confirmed"
    assert overview["D22"]["value"] == 200
    assert "Jonas Chen / 2026-12-08" in overview["E21"]["value"]
    assert "agreement with all recorded judgments and reasons" in overview["E21"]["value"]
    assert not any("Pending:" in str(c["value"]) for c in overview.values())
    protocol = sheets["Protocol"]["cells"]
    assert protocol["C11"]["value"] == "Jonas Chen"
    assert protocol["C12"]["value"] == "2026-12-08"
    assert protocol["C13"]["value"] == 200
    assert "every recorded judgment and item-level reason" in protocol["D10"]["value"]


def test_historical_and_current_hash_locators_are_separate_and_assistance_is_declared(evidence, tmp_path):
    data = json.loads(evidence.read_text())
    path, commit = "data/reviews/label_review.json", "9edc7bef7f7a36326c85be51344f864231cda06d"
    old_hash, current_expected, current_actual = "a" * 64, "b" * 64, "c" * 64
    data["protected_originals"][path] = {"source": "git_history", "git_commit": commit,
                                         "expected": old_hash, "actual": old_hash,
                                         "current_expected": current_expected, "current_actual": current_actual}
    data["ai_assistance"] = {
        "scope": "Organizing and summarizing statistical data and drafting the data report.",
        "human_verification": "Jonas Chen personally reviewed all 37 quarantined records and 200 paired texts; agreed with existing judgments and reasons on 2026-12-08."}
    evidence.write_text(json.dumps(data))
    output = tmp_path / "historical-sources.xlsx"
    build_workbook(evidence, output)
    sheets = read_xlsx_snapshot(output)["sheets"]
    sources = sheets["Sources"]["cells"]
    locator_rows = {cell["value"]: int(address[1:]) for address, cell in sources.items() if address.startswith("B")}
    historic = locator_rows[f"git:{commit}:{path}"]
    current = locator_rows[path]
    assert historic != current
    assert sources[f"C{historic}"]["value"] == old_hash
    assert sources[f"D{historic}"]["value"] == "MATCH"
    assert sources[f"C{current}"]["value"] == current_actual
    assert sources[f"D{current}"]["value"] == "MISMATCH"
    assert current_expected in sources[f"E{current}"]["value"]
    protocol = sheets["Protocol"]["cells"]
    assistance_rows = [int(address[1:]) for address, cell in protocol.items()
                       if address.startswith("A") and cell["value"] == "AI assistance"]
    assert len(assistance_rows) == 2
    values = {protocol[f"B{row}"]["value"]: protocol[f"C{row}"]["value"] for row in assistance_rows}
    assert values == {"Scope": data["ai_assistance"]["scope"],
                      "Human verification": data["ai_assistance"]["human_verification"]}
    alias_row = next(int(address[1:]) for address, cell in protocol.items()
                     if address.startswith("B") and cell["value"] == "Alias interpretation")
    assert min(assistance_rows) > alias_row
    assert protocol["B8"]["value"] == "Tests passed" and protocol["C8"]["value"] == 161


def _make_reference(path):
    book = xlsxwriter.Workbook(str(path))
    data = book.add_worksheet("Case Data")
    headers = ["Field " + str(index) for index in range(25)]
    data.write_row(6, 0, headers)
    for index in range(12):
        row = [index + 1, "Substitution", "Ham", "later -> lat€r", "Original example", "Modified example", "Selected demonstration only",
               "id" + str(index), "substitution", "Ham", "Spam", .2, .8, "Ham", "Ham", .03, .07,
               "Ham", "Ham", .22, .22, "Ham", "Ham", 0, 0]
        data.write_row(7 + index, 0, row)
    coverage = book.add_worksheet("Coverage Data")
    coverage.write_row(6, 0, ["Split", "Label", "Subtype", "Label N", "Assigned N", "Changed N", "Coverage"])
    for index in range(16):
        coverage.write_row(7 + index, 0, ["test", "ham", "all", 10, 10, 8, .8])
    book.close()


def test_optional_reference_preserves_twelve_cases_and_editable_explorer(evidence, tmp_path):
    reference = tmp_path / "prior.xlsx"
    _make_reference(reference)
    fingerprint = hashlib.sha256(reference.read_bytes()).hexdigest()
    output, copy = tmp_path / "report.xlsx", tmp_path / "copy/report.xlsx"
    result = build_workbook(evidence, output, reference=reference, copy_to=copy)
    assert result["reference"]["case_count"] == 12 and result["reference"]["included"] is True
    assert len(result["sheets"]) == 14
    assert output.read_bytes() == copy.read_bytes()
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == fingerprint
    snapshot = read_xlsx_snapshot(output)
    assert_english_workbook(snapshot)
    sheets = snapshot["sheets"]
    assert sheets["Case Data"]["cells"]["A19"]["value"] == 12
    assert sheets["Case Explorer"]["cells"]["B10"]["formula"] == "INDEX('Case Data'!$E$8:$E$19,$B$6)"
    assert sheets["Case Explorer"]["cells"]["B10"]["value"] == "Original example"
    assert sheets["Case Explorer"]["cells"]["F22"]["value"] == "Yes"
    assert sheets["Case Explorer"]["cells"]["G22"]["value"] == "No"
    validation = sheets["Case Explorer"]["xml"].find("s:dataValidations/s:dataValidation", NS)
    assert validation.attrib["sqref"] == "B6"
    assert validation.find("s:formula1", NS).text == "1" and validation.find("s:formula2", NS).text == "12"
    assert sheets["Coverage Data"]["cells"]["G8"]["formula"] == 'IF(E8=0,"",F8/E8)'


def test_sources_and_output_are_preserved_and_invalid_counts_are_rejected(evidence, tmp_path):
    original = evidence.read_bytes()
    output = tmp_path / "report.xlsx"
    build_workbook(evidence, output)
    assert evidence.read_bytes() == original
    with pytest.raises(ValueError, match="already exists"):
        build_workbook(evidence, output)
    with pytest.raises(ValueError, match="must not replace"):
        build_workbook(evidence, evidence, overwrite=True)
    data = json.loads(original)
    data["fair_metrics"][0]["n"] = 1000
    evidence.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="does not agree"):
        build_workbook(evidence, tmp_path / "bad.xlsx")


def test_verifier_rejects_excel_error_cells(evidence, tmp_path):
    output = tmp_path / "report.xlsx"
    build_workbook(evidence, output)
    broken = tmp_path / "broken.xlsx"
    with ZipFile(output) as source, ZipFile(broken, "w") as destination:
        for name in source.namelist():
            value = source.read(name)
            if name == "xl/worksheets/sheet1.xml":
                root = ET.fromstring(value)
                cell = root.find("s:sheetData/s:row/s:c", NS)
                cell.attrib["t"] = "e"
                for child in list(cell):
                    cell.remove(child)
                ET.SubElement(cell, "{" + NS["s"] + "}v").text = "#REF!"
                value = ET.tostring(root)
            destination.writestr(name, value)
    with pytest.raises(ValueError, match="OOXML verification failed"):
        verify_workbook(broken)
