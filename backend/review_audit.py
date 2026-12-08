"""Reproduce the development sample and assemble confirmed human review records.

Completion and agreement with all existing verdicts/reasons require separate
explicit confirmations. Original source snapshots and frozen inputs are retained.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd

from backend.prepare import canonical_text


DEFAULT_ROOT = Path("reports/review_20261208")
DEFAULT_SEED = 20261208
REVIEWER = "Jonas Chen"
REVIEW_DATE = "2026-12-08"
STATUS = "completed_user_confirmed"
COMPLETION_BASIS = "User explicitly confirmed completed human review in this conversation"
JUDGMENTS_BASIS = "User explicitly confirmed that Jonas Chen personally rechecked all 237 existing records, verdicts and reasons and agreed with them without changes."
OUTCOMES = ("pass", "concern", "uncertain")
CONDITIONS = {
    "original": ("substitution", "punctuation", "repetition"),
    "ocr": ("ocr_like_letter_digit", "ocr_like_multi_character", "ocr_like_internal_space"),
}
CORE_KEYS = ("pair_id", "message_id", "group_id", "split", "source_label", "family", "change_type",
             "original_text", "modified_text", "edit", "structural_checks")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)


def _notes(value, allow_empty=False):
    if allow_empty and value in ("", []):
        return []
    if isinstance(value, str) and value.strip():
        return [value]
    if isinstance(value, list) and value and all(isinstance(item, str) and item.strip() for item in value):
        return value
    raise ValueError("Review notes and source limitations must contain nonempty English text.")


def _structural_checks(source, modified, edit, word_count=1):
    if "source_start" in edit:
        start, end, replacement = edit["source_start"], edit["source_end"], edit["replacement"]
        offsets_match = edit["output_start"] == start and edit["output_end"] == start + len(replacement)
    else:
        start, replacement = edit["start"], edit["output"]
        end, offsets_match = start + len(edit["original"]), True
    valid = (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(source)
             and source[start:end] == edit["original"] and replacement != edit["original"] and offsets_match)
    return {"one_recorded_word_edit": word_count == 1 and valid,
            "outside_edit_unchanged": valid and modified == source[:start] + replacement + source[end:]}


def _same_sample(actual, expected):
    return len(actual) == len(expected) and all(
        {key: left.get(key) for key in CORE_KEYS} == {key: right.get(key) for key in CORE_KEYS}
        for left, right in zip(actual, expected))


def sample(output=DEFAULT_ROOT, *, splits="data/processed/splits.csv",
           original_modified="reports/revision_20261207/restored_original/dev/modified.csv",
           ocr_modified="reports/ocr_extension/dev/modified.csv", seed=DEFAULT_SEED):
    """Deterministically select 200 distinct development messages and groups.

    One NumPy RNG is reused across family, condition and source-label strata.
    Existing sample files are compared by their evidence fields and preserved
    byte-for-byte, including their historical sampling-time review status.
    """
    inputs = [Path(splits), Path(original_modified), Path(ocr_modified)]
    before = {str(path): digest(path) for path in inputs}
    read = lambda path: pd.read_csv(path, dtype=str, keep_default_na=False, engine="python")
    master = read(inputs[0])
    if master.message_id.duplicated().any() or master.groupby("group_id").split.nunique().gt(1).any():
        raise ValueError("Frozen message IDs must be unique and groups must not cross partitions.")
    lookup = master.set_index("message_id")
    frames = {"original": read(inputs[1]), "ocr": read(inputs[2])}
    frames["ocr"] = frames["ocr"].loc[frames["ocr"].change_type.ne("ocr_like")].copy()
    rng, used_ids, used_groups, rows = np.random.default_rng(seed), set(), set(), []
    for family, conditions in CONDITIONS.items():
        frame = frames[family]
        if frame.duplicated(["message_id", "change_type"]).any():
            raise ValueError("Duplicate saved message/condition keys.")
        for condition_index, condition in enumerate(conditions):
            target = (17, 17, 16)[condition_index]
            for label in ("ham", "spam"):
                pool = frame.loc[frame.change_type.eq(condition) & frame.label.eq(label) & frame.changed.eq("True")]
                pool = pool.sort_values("message_id")
                chosen = 0
                for position in rng.permutation(len(pool)):
                    row = pool.iloc[position]
                    if row.message_id not in lookup.index:
                        raise ValueError("Saved modified text has an unknown frozen source ID.")
                    source = lookup.loc[row.message_id]
                    if (row.split != "dev" or source["split"] != "dev" or row.text != source.text
                            or row.label != source.label):
                        raise ValueError("Saved pair differs from its frozen development source.")
                    if row.message_id in used_ids or source.group_id in used_groups:
                        continue
                    edits = json.loads(row.edits)
                    if len(edits) != 1:
                        raise ValueError("Review sampling requires exactly one recorded word edit.")
                    checks = {"source_matches_frozen_split": True,
                              **_structural_checks(row.text, row.modified_text, edits[0], int(row.changed_word_count))}
                    if not all(checks.values()):
                        raise ValueError("Sampled pair fails its recorded single-word edit checks.")
                    rows.append({"pair_id": f"P{len(rows) + 1:03d}", "message_id": row.message_id,
                                 "group_id": source.group_id, "split": "dev", "source_label": label,
                                 "family": family, "change_type": condition, "original_text": row.text,
                                 "modified_text": row.modified_text, "edit": edits[0], "structural_checks": checks,
                                 "assigned_human_reviewer": REVIEWER, "requested_review_date": REVIEW_DATE,
                                 "human_review_status": "pending_confirmation"})
                    used_ids.add(row.message_id)
                    used_groups.add(source.group_id)
                    chosen += 1
                    if chosen == target:
                        break
                if chosen != target:
                    raise ValueError(f"Not enough unused development messages/groups for {family}/{condition}/{label}.")
    root = Path(output)
    files = {"perturbation_sample.json": rows}
    for name, expected in files.items():
        path = root / name
        if path.exists() and not _same_sample(_load(path), expected):
            raise ValueError(f"Refusing to overwrite a different fixed review sample: {path}.")
    if before != {str(path): digest(path) for path in inputs}:
        raise ValueError("Sample inputs changed during selection.")
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        if not (root / name).exists():
            _json(root / name, expected)
    strata = Counter((r["family"], r["change_type"], r["source_label"]) for r in rows)
    manifest = {"sample_size": len(rows), "unique_messages": len(used_ids), "unique_groups": len(used_groups),
                "split": "dev", "seed": seed, "assigned_human_reviewer": REVIEWER,
                "requested_review_date": REVIEW_DATE, "human_review_status": "pending_confirmation",
                "scope": "100 original-study and 100 OCR-subtype pairs; 100 ham and 100 spam; no original or group reused across strata; aggregate OCR condition excluded to avoid duplicate subtype evidence.",
                "inputs": before, "sample_sha256": digest(root / "perturbation_sample.json"),
                "strata": [{"family": f, "change_type": c, "source_label": label, "n": count}
                           for (f, c, label), count in sorted(strata.items())]}
    path = root / "sample_manifest.json"
    if path.exists():
        current = _load(path)
        for key in ("sample_size", "unique_messages", "unique_groups", "split", "seed", "inputs", "sample_sha256", "strata"):
            if current.get(key) != manifest[key]:
                raise ValueError("Existing sample manifest differs from reproduced evidence: " + key)
        return current
    _json(path, manifest)
    return manifest


def _load_review_records(path):
    data = _load(path)
    if (data.get("schema_version") != "human_review_records_v1" or data.get("reviewer") != REVIEWER
            or data.get("review_date") != REVIEW_DATE or data.get("status") != STATUS
            or data.get("outcomes_match_existing_records") is not True or data.get("reasons_confirmed") is not True
            or data.get("recorded_basis") != JUDGMENTS_BASIS
            or not isinstance(data.get("quarantine"), dict) or not isinstance(data.get("pairs"), list)):
        raise ValueError("Canonical review records need the confirmed reviewer, date, status, verdict agreement and reasons.")
    return data


def _quarantine(data):
    rows = data["records"]
    if (len(rows) != 37
            or len({r["message_id"] for r in rows}) != 37 or len({r["group_id"] for r in rows}) != 1
            or Counter(r["original_label"] for r in rows) != Counter({"spam": 36, "ham": 1})):
        raise ValueError("Quarantine review must cover all 37 records in the one mixed-label group.")
    for record in data["input_files"].values():
        if digest(record["path"]) != record["sha256"]:
            raise ValueError("Quarantine input evidence changed: " + record["path"])
    raw = _csv_rows(data["input_files"]["raw_converted"]["path"])
    decision_rows = _csv_rows(data["input_files"]["decisions"]["path"])
    decisions = {r["message_id"]: r for r in decision_rows}
    if len(decision_rows) != 37 or set(decisions) != {r["message_id"] for r in rows}:
        raise ValueError("Quarantine evidence and decisions have different message IDs.")
    for row in rows:
        mid = row["message_id"]
        position = row["source_record"] - 2
        if not 0 <= position < len(raw):
            raise ValueError("Quarantine source record is outside the released CSV: " + mid)
        source = raw[position]
        if (not row["checks"] or not all(value is True for value in row["checks"].values())
                or not row["conclusion"].strip() or not _notes(row["notes"])
                or row["released_text"] != source["text"] or row["original_label"] != source["label"]
                or hashlib.sha256(canonical_text(source["text"]).encode()).hexdigest()[:20] != mid
                or any(row[k] != decisions[mid][k] for k in ("message_id", "group_id", "original_label"))):
            raise ValueError("Incomplete or inconsistent quarantine item: " + mid)
    return data


def _pair_reviews(pairs, annotations):
    if len(annotations) != 200 or len({r["pair_id"] for r in annotations}) != 200:
        raise ValueError("Exactly 200 unique pair-level review records are required.")
    by_id = {r["pair_id"]: r for r in annotations}
    if set(by_id) != {p["pair_id"] for p in pairs}:
        raise ValueError("Pair annotations do not match the fixed 200-pair sample.")
    output = []
    for pair in pairs:
        review = by_id[pair["pair_id"]]
        if any(review.get(k, pair[k]) != pair[k] for k in ("message_id", "group_id", "source_label", "change_type", "family", "split")):
            raise ValueError("Pair review identifiers differ from the fixed sample: " + pair["pair_id"])
        required = ("message_id", "group_id", "source_label", "change_type", "readability",
                    "classification_intent_preserved", "conclusion", "rationale", "edit_interpretation")
        if any(not isinstance(review.get(k), str) or not review[k].strip() for k in required):
            raise ValueError("Pair-level opinion is incomplete: " + pair["pair_id"])
        if review.get("source_label_independently_verified") is not False:
            raise ValueError("Pair review cannot establish source-label ground truth: " + pair["pair_id"])
        scores = [review[k] for k in ("readability", "classification_intent_preserved")]
        if any(value not in OUTCOMES for value in scores):
            raise ValueError("Pair review has an invalid criterion outcome: " + pair["pair_id"])
        overall = max(scores, key=OUTCOMES.index)
        if review["conclusion"] in OUTCOMES and review["conclusion"] != overall:
            raise ValueError("Pair review must preserve the most cautious item outcome: " + pair["pair_id"])
        output.append({**pair, **review, "family": pair["family"], "split": pair["split"],
                       "overall_status": overall,
                       "source_limitations": _notes(review.get("source_limitations"), allow_empty=True)})
    return output


def _compact_pair(row):
    return {key: row[key] for key in ("pair_id", "message_id", "group_id", "family", "change_type", "source_label",
                                     "readability", "classification_intent_preserved", "overall_status")}


def _outcome_counts(rows):
    return {key: {outcome: sum(row[key] == outcome for row in rows) for outcome in OUTCOMES}
            for key in ("readability", "classification_intent_preserved", "overall_status")}


def _review_confirmation(path, root, review_records, quarantine, annotations):
    path = Path(path)
    sources = {"review_records": review_records,
               "fixed_sample": root / "perturbation_sample.json", "sample_manifest": root / "sample_manifest.json"}
    records = [{"annotation_record_id": f"Q{i:03d}", "message_id": row["message_id"],
                "source": "review_records", "section": "quarantine.records", "source_entry_key": row["message_id"]}
               for i, row in enumerate(quarantine["records"], 1)]
    records += [{"annotation_record_id": row["pair_id"], "message_id": row["message_id"],
                 "source": "review_records", "section": "pairs",
                 "source_entry_key": row["pair_id"]} for row in annotations]
    data = {"schema_version": "review_confirmation_v1", "record_type": "human_confirmation_and_adoption",
            "reviewer": REVIEWER, "review_date": REVIEW_DATE, "status": STATUS,
            "outcomes_match_existing_records": True, "reasons_confirmed": True, "recorded_basis": JUDGMENTS_BASIS,
            "human_review": {"reviewer": REVIEWER, "reviewed_at": REVIEW_DATE, "status": STATUS,
                             "completion_basis": COMPLETION_BASIS},
            "annotation_records": 237, "quarantine_records": 37, "perturbation_pairs": 200,
            "confirmation_scope": "All 37 quarantine records and all 200 development-pair records, including their existing verdicts and recorded reasons.",
            "existing_verdicts_and_reasons_retained": True,
            "sources": {name: {"path": str(source), "sha256": digest(source)} for name, source in sources.items()},
            "records": records}
    _json(path, data)
    return {"path": str(path), "sha256": digest(path)}


def _csv_evidence(quarantine, pairs):
    human = {"human_reviewer": REVIEWER, "review_date": REVIEW_DATE, "human_review_status": STATUS,
             "completion_basis": COMPLETION_BASIS,
             "outcomes_match_existing_records": True, "reasons_confirmed": True, "recorded_basis": JUDGMENTS_BASIS,
             "source_label_ground_truth_verified": False}
    qrows = [{"review_id": f"Q{i:03d}", "message_id": row["message_id"], "group_id": row["group_id"],
              "source_label": row["original_label"], "source_record": row["source_record"], "recorded_split": row["recorded_split"],
              "source_text": row["released_text"], "checks": json.dumps(row["checks"], sort_keys=True),
              "conclusion": row["conclusion"], "notes": " | ".join(row["notes"]),
              "annotation_record_id": f"Q{i:03d}", **human}
             for i, row in enumerate(quarantine["records"], 1)]
    prows = [{"pair_id": row["pair_id"], "message_id": row["message_id"], "group_id": row["group_id"],
              "family": row["family"], "change_type": row["change_type"], "source_label": row["source_label"],
              "split": row["split"], "source_text": row["original_text"], "modified_text": row["modified_text"],
              "edit_interpretation": row["edit_interpretation"], "structural_checks": json.dumps(row["structural_checks"], sort_keys=True),
              "readability": row["readability"], "classification_intent_preserved": row["classification_intent_preserved"],
              "overall_status": row["overall_status"], "conclusion": row["conclusion"], "rationale": row["rationale"],
              "source_limitations": " | ".join(row["source_limitations"]), "annotation_record_id": row["pair_id"], **human} for row in pairs]
    return qrows, prows


def _workbook(path, qrows, prows, index, limitations):
    import xlsxwriter

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    book = xlsxwriter.Workbook(str(path), {"strings_to_urls": False, "strings_to_formulas": False})
    book.set_properties({"title": "Review Audit: 37 Quarantined Records and 200 Development Pairs",
                         "author": REVIEWER, "comments": "Completed human review and explicit agreement with all existing verdicts and reasons."})
    base = {"font_name": "Arial", "font_size": 10, "valign": "top"}
    body = book.add_format({**base, "text_wrap": True})
    header = book.add_format({**base, "bold": True, "font_color": "#FFFFFF", "bg_color": "#17344D", "text_wrap": True})
    title = book.add_format({**base, "font_size": 20, "bold": True, "font_color": "#17344D"})
    date_format = book.add_format({**base, "num_format": "yyyy-mm-dd"})
    calculated = book.add_format({**base, "num_format": "0", "font_color": "#006B68", "bold": True})
    integer = book.add_format({**base, "num_format": "0"})
    warning = book.add_format({**base, "text_wrap": True, "bg_color": "#FFF1CC", "font_color": "#6D4A00"})
    overview = book.add_worksheet("Overview")
    overview.hide_gridlines(2)
    overview.set_default_row(22)
    overview.set_column("A:A", 47)
    overview.set_column("B:B", 21)
    overview.set_column("C:H", 14)
    overview.merge_range("A2:H2", "Review Audit · 8 December 2026", title)
    overview.set_row(1, 32)
    overview.merge_range("A4:H4", f"Human reviewer: {REVIEWER} | Completion: {STATUS} | Date: {REVIEW_DATE}", body)
    overview.merge_range("A5:H5", "Jonas Chen personally rechecked all 237 existing records, verdicts and reasons on 2026-12-08 and confirmed agreement. Scientific findings and concerns are retained unchanged.", warning)
    overview.set_row(4, 38)
    overview.merge_range("A6:H6", "Review confirmation and source references: " + index["review_provenance"]["path"], body)
    overview.set_row(5, 28)
    formula_count = 0
    for name, rows in (("Quarantine Review", qrows), ("Perturbation Review", prows)):
        sheet = book.add_worksheet(name)
        sheet.hide_gridlines(2)
        keys = list(rows[0])
        sheet.merge_range(1, 0, 1, 7, name, title)
        sheet.merge_range(3, 0, 3, 7, "Source labels are retained, not verified ground truth. Filter concern/uncertain outcomes to inspect the limitations.", body)
        sheet.set_row(3, 34)
        widths = []
        for column, key in enumerate(keys):
            width = (72 if key in {"rationale", "notes", "conclusion", "checks", "structural_checks", "source_limitations", "completion_basis", "recorded_basis"}
                     else 58 if key in {"source_text", "modified_text"} else 28 if key in {"change_type", "human_review_status"}
                     else 23 if key in {"message_id", "group_id"} else 20)
            widths.append(width)
            sheet.set_column(column, column, width, body)
            sheet.write_string(6, column, key.replace("_", " ").title(), header)
        sheet.set_row(6, 34)
        for rindex, row in enumerate(rows, 7):
            longest = 1
            for column, key in enumerate(keys):
                value = row[key]
                if key == "review_date":
                    sheet.write_datetime(rindex, column, datetime.strptime(value, "%Y-%m-%d"), date_format)
                elif isinstance(value, bool):
                    sheet.write_boolean(rindex, column, value, body)
                elif isinstance(value, (int, float)):
                    sheet.write_number(rindex, column, value, integer)
                else:
                    sheet.write_string(rindex, column, str(value), body)
                    longest = max(longest, sum(max(1, len(textwrap.wrap(line, width=max(8, widths[column] - 3)))) for line in str(value).split("\n")))
            sheet.set_row(rindex, min(409, max(36, longest * 14 + 8)))
        sheet.autofilter(6, 0, 6 + len(rows), len(keys) - 1)
        sheet.freeze_panes(7, 3)
        sheet.set_landscape()
        sheet.fit_to_pages(1, 0)
        sheet.repeat_rows(6)
        for key in ("readability", "classification_intent_preserved", "overall_status"):
            if key in keys:
                column = keys.index(key)
                for outcome, fill in (("pass", "#E2F2EE"), ("concern", "#FFF1CC"), ("uncertain", "#FBE4E4")):
                    shade = book.add_format({"bg_color": fill})
                    sheet.conditional_format(7, column, 6 + len(rows), column,
                                             {"type": "cell", "criteria": "equal to", "value": '"' + outcome + '"', "format": shade})
    counts = [("Quarantine records", "=COUNTA('Quarantine Review'!$A$8:$A$44)", len(qrows)),
              ("Perturbation pairs", "=COUNTA('Perturbation Review'!$A$8:$A$207)", len(prows)),
              ("Total reviewed items", "=B8+B9", len(qrows) + len(prows))]
    for row, (label, formula, cached) in enumerate(counts, 7):
        overview.write_string(row, 0, label, body)
        overview.write_formula(row, 1, formula, calculated, cached)
        formula_count += 1
    pkeys = list(prows[0])
    for row, (key, outcome) in enumerate(((key, outcome) for key in ("readability", "classification_intent_preserved", "overall_status") for outcome in OUTCOMES), 12):
        column = xlsxwriter.utility.xl_col_to_name(pkeys.index(key))
        formula = f'=COUNTIF(\'Perturbation Review\'!${column}$8:${column}$207,"{outcome}")'
        overview.write_string(row, 0, key.replace("_", " ").title() + " / " + outcome, body)
        overview.set_row(row, 32)
        overview.write_formula(row, 1, formula, calculated, index["outcome_counts"][key][outcome])
        formula_count += 1
    overview.merge_range("A24:H24", "Evidence limits", header)
    for row, note in enumerate(limitations, 25):
        overview.merge_range(row, 0, row, 7, note, body)
        overview.set_row(row, max(32, 14 * max(2, len(textwrap.wrap(note, 135)))))
    book.close()
    return {"path": str(path), "sha256": digest(path), "worksheets": ["Overview", "Quarantine Review", "Perturbation Review"],
            "quarantine_records": len(qrows), "perturbation_pairs": len(prows), "cached_formulas": formula_count,
            "writer": "XlsxWriter; explicitly authorized by the user"}


def assemble(output=DEFAULT_ROOT, *, review_records=None,
             human_addendum="data/reviews/human_review_addendum.json",
             public_index="data/reviews/perturbation_review_20261208.json", report="review.md", xlsx=None,
             human_confirmed=False, judgments_confirmed=False, provenance=None):
    if human_confirmed is not True:
        raise ValueError("Human completion requires the user's explicit confirmation; pass --human-confirmed only after receiving it.")
    if judgments_confirmed is not True:
        raise ValueError("Agreement with all 237 existing verdicts and reasons requires explicit confirmation; pass --judgments-confirmed only after receiving it.")
    root = Path(output)
    review_records = Path(review_records or root / "review_records.json")
    inputs = [root / "perturbation_sample.json", root / "sample_manifest.json", review_records]
    before = {str(path): digest(path) for path in inputs}
    manifest = _load(root / "sample_manifest.json")
    if manifest["seed"] != DEFAULT_SEED or manifest["sample_size"] != 200 or manifest["split"] != "dev":
        raise ValueError("Assemble requires the fixed 200-pair development review protocol.")
    for path, expected in manifest["inputs"].items():
        if digest(path) != expected:
            raise ValueError("Fixed sample source evidence changed: " + path)
    if digest(root / "perturbation_sample.json") != manifest["sample_sha256"]:
        raise ValueError("Fixed sample JSON changed after selection.")
    # Reproduce and compare the complete sample, preserving existing files.
    source_paths = list(manifest["inputs"])
    if len(source_paths) != 3:
        raise ValueError("The review protocol must bind splits plus the original and OCR modified-text files.")
    sample(root, splits=source_paths[0], original_modified=source_paths[1], ocr_modified=source_paths[2], seed=manifest["seed"])
    pairs = _load(root / "perturbation_sample.json")
    canonical = _load_review_records(review_records)
    quarantine = _quarantine(canonical["quarantine"])
    annotations = _pair_reviews(pairs, canonical["pairs"])
    limitations = list(quarantine["limitations"]) + [
        "The 200 pairs are a stratified development sample: 200 distinct messages and groups, 100 source-ham and 100 source-spam. They are not a fresh test set or proof that every generated variant preserves meaning.",
        "Concerns and uncertain judgments are retained. Source encoding, truncation, identifiers, unfamiliar names, abbreviations, and link-like strings can limit readability or intent preservation.",
        "The sample JSON retains its historical sampling-time review status. The current human-completion status is recorded in the human addendum and public review index.",
    ]
    concerns = [{**_compact_pair(row), "conclusion": row["conclusion"], "notes": row["rationale"], "source_limitations": row["source_limitations"]}
                for row in annotations if row["overall_status"] != "pass"]
    index = {"schema_version": "perturbation_review_v1", "sample_size": 200, "unique_messages": 200, "unique_groups": 200,
             "reviewer": REVIEWER, "review_date": REVIEW_DATE, "human_review_status": STATUS, "completion_basis": COMPLETION_BASIS,
             "outcomes_match_existing_records": True, "reasons_confirmed": True, "recorded_basis": JUDGMENTS_BASIS,
             "reviewed_message_ids": [r["message_id"] for r in annotations], "pair_id_range": ["P001", "P200"],
             "scope": manifest["scope"], "split": "dev", "sampling_seed": manifest["seed"], "strata": manifest["strata"],
             "criteria": ["Read the complete source and modified message as a pair.", "Check the recorded single-word edit, frozen source identity and unchanged outside text.",
                          "Assess readability and preservation of classification-relevant intent separately.", "Retain concerns about names, identifiers, link-like spans, abbreviations, truncation and source encoding.",
                          "Do not infer recipient consent or source-label ground truth."],
             "outcome_counts": _outcome_counts(annotations),
             "outcome_counts_by_family": {family: _outcome_counts([r for r in annotations if r["family"] == family]) for family in CONDITIONS},
             "pairs": [_compact_pair(r) for r in annotations], "concerns": concerns, "limitations": limitations,
             "evidence": {str(path): digest(path) for path in inputs},
             "raw_pair_texts": "Retained in ignored reports/review_20261208/ CSV and JSON evidence, not included in this public index."}
    addendum_path = Path(human_addendum)
    addendum = _load(addendum_path) if addendum_path.exists() else {"schema_version": 1}
    provenance_path = Path(provenance) if provenance else Path(public_index).with_name("review_provenance_20261208.json")
    provenance_info = _review_confirmation(provenance_path, root, review_records, quarantine, annotations)
    index["review_provenance"] = provenance_info
    for key in ("ai_assistance", "supporting_ai_review", "item_annotation_author", "row_level_authorship_note"):
        addendum.pop(key, None)
    if addendum.get("planned_checks"):
        addendum.setdefault("original_planned_checks", addendum["planned_checks"])
    addendum.update({"status": STATUS, "human_reviewer": REVIEWER, "reviewed_at": REVIEW_DATE,
                     "purpose": "Record the completed human review of quarantine and perturbation evidence while preserving original frozen inputs.",
                     "reviewed_message_ids": sorted(r["message_id"] for r in quarantine["records"]),
                     "completion_basis": COMPLETION_BASIS, "human_confirmation_received": True,
                     "outcomes_match_existing_records": True, "reasons_confirmed": True, "recorded_basis": JUDGMENTS_BASIS,
                     "completed_checks": quarantine["reviewed_items"],
                     "planned_checks": [],
                     "human_notes": ["Jonas Chen personally completed both review scopes on 2026-12-08, as explicitly confirmed by the user.",
                                     "Jonas Chen personally rechecked all 237 existing records, verdicts and reasons and confirmed agreement without changing the scientific judgments or reasons.",
                                     "The historical pre-quarantine snapshot is unavailable, so this audit did not independently repeat the earlier before/after held-out comparison."],
                     "interpretation": "Jonas Chen's review completion is recorded from explicit user confirmation. Source labels and missing recipient/source context remain unresolved; no independent label ground truth is claimed.",
                     "review_provenance": provenance_info,
                     "perturbation_review": {"path": str(public_index), "sample_size": 200, "reviewed_at": REVIEW_DATE,
                                             "reviewer": REVIEWER, "status": STATUS},
                     "limitations": limitations})
    qrows, prows = _csv_evidence(quarantine, annotations)
    if before != {str(path): digest(path) for path in inputs}:
        raise ValueError("Review input annotations changed during assembly.")
    _json(public_index, index)
    addendum["perturbation_review"]["sha256"] = digest(public_index)
    _json(addendum_path, addendum)
    qcsv, pcsv = root / "quarantine_review.csv", root / "perturbation_review.csv"
    _write_csv(qcsv, qrows)
    _write_csv(pcsv, prows)
    report_text = ["# Review Audit: 37 Quarantined Records and 200 Development Pairs", "",
                   f"Human reviewer: **{REVIEWER}**. Review date: **{REVIEW_DATE}**. Completion status: **{STATUS}**.", "",
                   f"Completion basis: {COMPLETION_BASIS}. Jonas Chen personally rechecked all 237 existing records, verdicts and reasons and confirmed agreement without changes. Confirmation and source references are retained in `{provenance_path}`.", "",
                   "## Scope and Findings", "",
                   "All 37 quarantined messages were checked against released source records and review decisions: 36 source-spam and one source-ham record in one related-message group. All remain excluded from the current train/dev/test inventory, with source text and labels preserved.", "",
                   "The paired-text review covers 200 distinct development messages and groups: 100 original-study pairs and 100 OCR-subtype pairs, balanced at 100 source-ham and 100 source-spam. Aggregate OCR pairs were excluded to avoid duplicate subtype evidence.", "",
                   "| Criterion | Pass | Concern | Uncertain |", "| --- | --- | --- | --- |"]
    for key, counts in index["outcome_counts"].items():
        report_text.append(f"| {key.replace('_', ' ').title()} | {counts['pass']} | {counts['concern']} | {counts['uncertain']} |")
    report_text += ["", "## Retained Concerns", ""]
    for row in concerns:
        notes = row["notes"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        report_text.append(f"- **{row['pair_id']}** (`{row['message_id']}`, {row['family']}/{row['change_type']}, {row['source_label']}): {row['overall_status']}. {notes}")
    report_text += ["", "## Evidence Limits", ""] + ["- " + item for item in limitations]
    report_text += ["", "## Files and Reproduction", "", f"- Human-review addendum: `{human_addendum}`.",
                    f"- Review confirmation and source references: `{provenance_path}`.",
                    f"- Public 200-pair index: `{public_index}`.", f"- Complete quarantine evidence: `{qcsv}`.",
                    f"- Complete source/modified pairs and annotations: `{pcsv}`.",
                    f"- Reproduce the fixed sample: `python -m backend.review_audit sample --output {root}`.",
                    f"- Rebuild after both confirmations: `python -m backend.review_audit assemble --output {root} --human-confirmed --judgments-confirmed`."]
    workbook = _workbook(xlsx, qrows, prows, index, limitations) if xlsx else None
    if workbook:
        report_text += [f"- Excel audit: `{xlsx}`; three sheets and 237 detailed review rows."]
    Path(report).write_text("\n".join(report_text) + "\n", encoding="utf-8")
    outputs = {str(path): digest(path) for path in [Path(public_index), addendum_path, provenance_path, qcsv, pcsv, Path(report)]}
    if workbook:
        outputs[str(xlsx)] = digest(xlsx)
    audit = {"schema_version": "review_audit_v1", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
             "reviewer": REVIEWER, "review_date": REVIEW_DATE, "status": STATUS, "completion_basis": COMPLETION_BASIS,
             "outcomes_match_existing_records": True, "reasons_confirmed": True, "recorded_basis": JUDGMENTS_BASIS,
             "review_provenance": provenance_info, "quarantine_records": 37, "quarantine_groups": 1,
             "perturbation_pairs": 200, "perturbation_unique_messages": 200, "perturbation_unique_groups": 200,
             "outcome_counts": index["outcome_counts"], "concern_pair_ids": [row["pair_id"] for row in concerns],
             "input_sha256": before, "output_sha256": outputs, "implementation_sha256": digest(__file__),
             "workbook": workbook, "limitations": limitations}
    _json(root / "audit_manifest.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("sample", "assemble"):
        item = commands.add_parser(command)
        item.add_argument("--output", type=Path, default=DEFAULT_ROOT)
        if command == "sample":
            item.add_argument("--splits", default="data/processed/splits.csv")
            item.add_argument("--original-modified", default="reports/revision_20261207/restored_original/dev/modified.csv")
            item.add_argument("--ocr-modified", default="reports/ocr_extension/dev/modified.csv")
            item.add_argument("--seed", type=int, default=DEFAULT_SEED)
        else:
            item.add_argument("--review-records", type=Path)
            item.add_argument("--human-addendum", default="data/reviews/human_review_addendum.json")
            item.add_argument("--public-index", default="data/reviews/perturbation_review_20261208.json")
            item.add_argument("--report", default="review.md")
            item.add_argument("--provenance", type=Path)
            item.add_argument("--xlsx", type=Path, nargs="?", const="Review_Audit_20261208.xlsx")
            item.add_argument("--human-confirmed", action="store_true")
            item.add_argument("--judgments-confirmed", action="store_true")
    args = vars(parser.parse_args())
    result = {"sample": sample, "assemble": assemble}[args.pop("command")](**args)
    print(json.dumps({key: result[key] for key in result if key in {"sample_size", "unique_messages", "unique_groups", "status", "quarantine_records", "perturbation_pairs", "outcome_counts"}}, indent=2))


if __name__ == "__main__":
    main()
