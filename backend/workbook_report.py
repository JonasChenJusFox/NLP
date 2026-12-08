"""Create the auditable Excel presentation of completed revision evidence.

XlsxWriter is an optional reporting dependency.  The source JSON, original
results and reference workbook are read-only. Every Excel formula has a cached
result; bootstrap intervals are imported, not re-estimated in the workbook.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import textwrap
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET


NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
HEADER_ROW, DATA_ROW = 6, 7
RATE_FORMAT = "0.000%"
PP_FORMAT = '0.0000" pp"'
COUNT_FORMAT = "#,##0"
DEFAULT_REFERENCE = Path("/Users/jonaschen/Desktop/SMS_Spam_Robustness_OCR_Report.xlsx")
CONDITIONS = ("substitution", "punctuation", "repetition")
RESULT_COLS = {"n": 8, "n_ham": 9, "n_spam": 10, "errors": 11, "accuracy": 12,
               "spam_precision": 13, "spam_recall": 14, "spam_f1": 15, "ham_fpr": 16}


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _column(index):
    result = ""
    index += 1
    while index:
        index, digit = divmod(index - 1, 26)
        result = chr(65 + digit) + result
    return result


def _reference(sheet, row, col):
    return "'%s'!$%s$%d" % (sheet.replace("'", "''"), _column(col), row + 1)


def _cell_index(address):
    letters, number = re.fullmatch(r"([A-Z]+)([0-9]+)", address).groups()
    column = 0
    for letter in letters:
        column = column * 26 + ord(letter) - 64
    return int(number) - 1, column - 1


def read_xlsx_snapshot(path):
    """Read values, formulas, styles and chart metadata with stdlib OOXML only."""
    with ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(t.text or "" for t in item.findall(".//s:t", NS))
                       for item in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        relationships = {item.attrib["Id"]: item.attrib["Target"]
                         for item in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        result = {}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        for sheet in workbook.find("s:sheets", NS):
            target = relationships[sheet.attrib["{" + NS["r"] + "}id"]]
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            document = ET.fromstring(archive.read(target))
            cells = {}
            for cell in document.findall(".//s:sheetData/s:row/s:c", NS):
                value_node, formula_node = cell.find("s:v", NS), cell.find("s:f", NS)
                value = value_node.text if value_node is not None else None
                kind = cell.attrib.get("t", "n")
                if value_node is not None and value is None and formula_node is not None:
                    value = ""
                if kind == "s":
                    value = strings[int(value)]
                elif kind == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall(".//s:t", NS))
                elif kind == "str" and value_node is not None and value is None:
                    value = ""
                elif kind == "b":
                    value = value == "1"
                elif kind not in {"str", "e"} and value not in (None, ""):
                    numeric = float(value)
                    value = int(numeric) if numeric.is_integer() else numeric
                cells[cell.attrib["r"]] = {"value": value,
                                             "formula": formula_node.text if formula_node is not None else None,
                                             "type": kind, "style": int(cell.attrib.get("s", 0))}
            result[sheet.attrib["name"]] = {"cells": cells, "xml": document,
                                             "merges": [m.attrib["ref"] for m in document.findall("s:mergeCells/s:mergeCell", NS)]}
        styles = ET.fromstring(archive.read("xl/styles.xml"))
        charts = [name for name in archive.namelist() if re.fullmatch(r"xl/charts/chart[0-9]+\.xml", name)]
        return {"sheets": result, "styles": styles, "charts": charts,
                "tables": [name for name in archive.namelist() if name.startswith("xl/tables/table") and name.endswith(".xml")]}


def _pick(rows, **criteria):
    matches = [row for row in rows if all(row.get(key) == value for key, value in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one workbook source row for {criteria}; found {len(matches)}.")
    return matches[0]


def _numbers(row):
    tn, fp, fn, tp = [int(row[key]) for key in ("tn", "fp", "fn", "tp")]
    total, ham, spam = tn + fp + fn + tp, tn + fp, fn + tp
    values = {"n": total, "n_ham": ham, "n_spam": spam, "errors": fp + fn,
              "accuracy": (tn + tp) / total if total else None,
              "spam_precision": tp / (tp + fp) if tp + fp else 0 if total else None,
              "spam_recall": tp / spam if spam else 0 if total else None,
              "spam_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0 if total else None,
              "ham_fpr": fp / ham if ham else None}
    for key, value in values.items():
        if key in row and row[key] is not None and (value is None or abs(float(row[key]) - value) > 1e-12):
            raise ValueError(f"Source {key} does not agree with confusion counts for {row['system']}.")
    return values


class WorkbookBuilder:
    def __init__(self, data, output):
        import xlsxwriter
        self.data = data
        self.book = xlsxwriter.Workbook(str(output), {"strings_to_urls": False})
        self.book.set_properties({"title": "NLP TA Revision Evidence", "subject": "Controlled comparison and paired uncertainty",
                                  "author": "NLP project team", "comments": "Generated from completed JSON evidence with cached formulas."})
        self.book.set_calc_mode("auto")
        self.formulas = 0
        self.result_lookup = {}
        self.ci_lookup = {}
        self.recovery_lookup = {}
        self.joint_lookup = {}
        self.protocol_lookup = {}
        common = {"font_name": "Arial", "font_size": 10, "valign": "vcenter"}
        self.formats = {}
        specifications = {
            "body": {}, "input": {"font_color": "#285A91"},
            "integer": {"num_format": COUNT_FORMAT, "font_color": "#285A91"},
            "rate": {"num_format": RATE_FORMAT, "font_color": "#285A91"},
            "raw": {"num_format": "0.000000", "font_color": "#285A91"},
            "calc_integer": {"num_format": COUNT_FORMAT, "font_color": "#006B68"},
            "calc_rate": {"num_format": RATE_FORMAT, "font_color": "#006B68"},
            "calc_raw": {"num_format": "0.000000", "font_color": "#006B68"},
            "calc_pp": {"num_format": PP_FORMAT, "font_color": "#006B68"},
            "title": {"font_size": 21, "bold": True, "font_color": "#FFFFFF", "bg_color": "#153552"},
            "subtitle": {"font_color": "#526778", "text_wrap": True},
            "header": {"bold": True, "font_color": "#FFFFFF", "bg_color": "#18344C", "text_wrap": True},
            "section": {"bold": True, "font_color": "#FFFFFF", "bg_color": "#153552"},
            "wrap": {"text_wrap": True},
            "warning": {"font_color": "#7A4C00", "bg_color": "#FFF0CC", "text_wrap": True, "bold": True},
            "good": {"font_color": "#006B68", "bg_color": "#E2F2EE", "text_wrap": True},
            "link": {"font_color": "#156A9E", "underline": True},
        }
        for name, specification in specifications.items():
            self.formats[name] = self.book.add_format({**common, **specification})

    def sheet(self, name, title, subtitle, width=10):
        ws = self.book.add_worksheet(name)
        ws.hide_gridlines(2)
        ws.set_tab_color("#147D85" if name == "Overview" else "#153552")
        ws.set_default_row(20)
        ws.set_column(0, max(width - 1, 7), 14, self.formats["body"])
        ws.merge_range(1, 0, 1, min(width - 1, 7), title, self.formats["title"])
        ws.set_row(1, 36)
        ws.merge_range(3, 0, 3, min(width - 1, 7), subtitle, self.formats["subtitle"])
        ws.set_row(3, 34)
        ws.freeze_panes(DATA_ROW, 2)
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
        ws.set_paper(9)
        ws.repeat_rows(HEADER_ROW)
        ws.set_margins(.3, .3, .4, .4)
        ws.set_footer("&LResearch working report&RPage &P of &N")
        return ws

    def write(self, ws, row, col, value, style="body"):
        if value is None:
            ws.write_blank(row, col, None, self.formats[style])
        elif isinstance(value, bool):
            ws.write_boolean(row, col, value, self.formats[style])
        elif isinstance(value, (int, float)):
            if not math.isfinite(value):
                raise ValueError("Workbook source contains a nonfinite numeric value.")
            ws.write_number(row, col, value, self.formats[style])
        else:
            ws.write_string(row, col, str(value), self.formats[style])

    def formula(self, ws, row, col, formula, value, style="calc_raw"):
        ws.write_formula(row, col, formula, self.formats[style], "" if value is None else value)
        self.formulas += 1

    def headers(self, ws, headers, start=HEADER_ROW):
        for col, name in enumerate(headers):
            self.write(ws, start, col, name, "header")
        ws.set_row(start, 34)

    def finish_table(self, ws, headers, last_row, name, start=HEADER_ROW):
        if last_row > start:
            ws.add_table(start, 0, last_row, len(headers) - 1,
                         {"name": name, "style": "Table Style Medium 2", "autofilter": True,
                          "columns": [{"header": label, "header_format": self.formats["header"]} for label in headers]})
        ws.print_area(0, 0, max(last_row, 10), len(headers) - 1)

    def result_sheet(self, name, key):
        rows = self.data[key]
        ws = self.sheet(name, name + " · Classification metrics", "Blue = imported counts/settings; teal = Excel formulas. Matched scopes retain the same changed IDs.", 23)
        headers = ["System", "Condition", "Scope", "Text version", "TN", "FP", "FN", "TP", "N", "Ham N", "Spam N",
                   "Errors", "Accuracy", "Spam precision", "Spam recall", "Spam F1", "Ham FPR", "Threshold", "LR C",
                   "Feature cap", "Actual features", "Model ID", "Selection policy"]
        self.headers(ws, headers)
        ws.set_column(0, 1, 25)
        ws.set_column(2, 3, 12)
        ws.set_column(4, 11, 10)
        ws.set_column(12, 18, 14)
        ws.set_column(19, 20, 14)
        ws.set_column(21, 21, 22)
        ws.set_column(22, 22, 30)
        for index, record in enumerate(rows, DATA_ROW):
            excel = index + 1
            values = _numbers(record)
            for col, field in enumerate(("system", "change_type", "scope", "text_version", "tn", "fp", "fn", "tp")):
                self.write(ws, index, col, record[field], "integer" if col >= 4 else "body")
            formulas = {
                "n": f"=SUM(E{excel}:H{excel})", "n_ham": f"=SUM(E{excel}:F{excel})",
                "n_spam": f"=SUM(G{excel}:H{excel})", "errors": f"=SUM(F{excel}:G{excel})",
                "accuracy": f'=IF(I{excel}=0,"",(E{excel}+H{excel})/I{excel})',
                "spam_precision": f'=IF(I{excel}=0,"",IFERROR(H{excel}/(H{excel}+F{excel}),0))',
                "spam_recall": f'=IF(I{excel}=0,"",IFERROR(H{excel}/(H{excel}+G{excel}),0))',
                "spam_f1": f'=IF(I{excel}=0,"",IFERROR(2*H{excel}/(2*H{excel}+F{excel}+G{excel}),0))',
                "ham_fpr": f'=IF(J{excel}=0,"",F{excel}/J{excel})',
            }
            for metric, formula in formulas.items():
                self.formula(ws, index, RESULT_COLS[metric], formula, values[metric],
                             "calc_integer" if metric in {"n", "n_ham", "n_spam", "errors"} else "calc_rate")
            for col, field in enumerate(("threshold", "lr_c", "feature_cap", "actual_features", "model_id", "selection_policy"), 17):
                self.write(ws, index, col, record.get(field), "raw" if field == "threshold" else "integer" if field in {"lr_c", "feature_cap", "actual_features"} else "body")
            for metric, value in values.items():
                self.result_lookup[(name, record["system"], record["change_type"], record["scope"], record["text_version"], metric)] = (_reference(name, index, RESULT_COLS[metric]), value)
        self.finish_table(ws, headers, DATA_ROW + len(rows) - 1, name.replace(" ", "") + "Table")

    def result(self, sheet, system, condition, scope, version, metric):
        return self.result_lookup[(sheet, system, condition, scope, version, metric)]

    def ci_sheet(self, name, metric_key, contrast_key, result_sheet):
        ws = self.sheet(name, name + " · Paired 95% intervals", "Point estimates reference count-derived result cells. CI bounds are imported bootstrap outputs; pp conversions and status are formulas.", 24)
        headers = ["Kind", "Unit", "Comparison", "Left / system", "Right", "Condition", "Scope", "Version", "Metric", "Messages", "Groups",
                   "Estimate raw", "CI low raw", "CI high raw", "Display estimate", "Display CI low", "Display CI high", "CI status",
                   "Left value", "Right value", "Point difference", "Valid draws", "Delta definition", "Model IDs"]
        self.headers(ws, headers)
        ws.set_column(0, 2, 18)
        ws.set_column(3, 5, 26)
        ws.set_column(6, 8, 18)
        ws.set_column(9, 10, 12)
        ws.set_column(11, 16, 17)
        ws.set_column(17, 17, 19)
        ws.set_column(18, 21, 16)
        ws.set_column(22, 23, 34)
        records = [(False, record) for record in self.data[metric_key]] + [(True, record) for record in self.data[contrast_key]]
        for index, (contrast, record) in enumerate(records, DATA_ROW):
            excel = index + 1
            left_system = record["left"] if contrast else record["system"]
            left_condition = record.get("left_change_type", record["change_type"])
            left_version = record.get("left_text_version", record["text_version"])
            left_ref, left_value = self.result(result_sheet, left_system, left_condition, record["scope"], left_version, record["metric"])
            right_system = record.get("right", "") if contrast else ""
            right_ref, right_value = self.result(result_sheet, right_system, record.get("right_change_type", record["change_type"]), record["scope"], record.get("right_text_version", record["text_version"]), record["metric"]) if contrast else (None, None)
            estimate = left_value - right_value if contrast and left_value is not None and right_value is not None else left_value if not contrast else None
            if estimate is not None and abs(estimate - record["estimate"]) > 1e-12:
                raise ValueError("Interval estimate differs from the linked confusion-count calculation.")
            labels = ["contrast" if contrast else "rate", record["unit"], record.get("comparison_kind", "absolute_rate"),
                      left_system, right_system, record["change_type"], record["scope"], record["text_version"], record["metric"], record["n_messages"], record["n_groups"]]
            for col, value in enumerate(labels):
                self.write(ws, index, col, value, "integer" if col >= 9 else "body")
            self.formula(ws, index, 18, "=" + left_ref, left_value, "calc_rate")
            if contrast:
                self.formula(ws, index, 19, "=" + right_ref, right_value, "calc_rate")
            self.formula(ws, index, 20, f'=IF(S{excel}="","",S{excel}' + (f'-T{excel})' if contrast else ')'), estimate, "calc_raw" if contrast else "calc_rate")
            self.formula(ws, index, 11, f"=U{excel}", estimate, "calc_raw" if contrast else "calc_rate")
            self.write(ws, index, 12, record["ci_low"], "raw" if contrast else "rate")
            self.write(ws, index, 13, record["ci_high"], "raw" if contrast else "rate")
            for col, source_col, value in ((14, "L", estimate), (15, "M", record["ci_low"]), (16, "N", record["ci_high"])):
                formula = f'=IF({source_col}{excel}="","",{source_col}{excel}' + ('*100)' if contrast else ')')
                self.formula(ws, index, col, formula, value * 100 if contrast and value is not None else value, "calc_pp" if contrast else "calc_rate")
            if contrast:
                status = _interval_status(record["ci_low"], record["ci_high"])
                self.formula(ws, index, 17, _status_formula(f"M{excel}", f"N{excel}"), status, "body")
            else:
                self.write(ws, index, 17, "Rate interval")
            self.write(ws, index, 21, record["valid_resamples"], "integer")
            self.write(ws, index, 22, record.get("delta_definition", "absolute rate"))
            self.write(ws, index, 23, record.get("left_model_id", record.get("model_id", "")) + (" / " + record.get("right_model_id", "") if contrast else ""))
            lookup = (name, record["unit"], left_system, right_system, record["change_type"], record["scope"], record["text_version"], record["metric"])
            self.ci_lookup[lookup] = {"row": index, "estimate": estimate, "ci_low": record["ci_low"], "ci_high": record["ci_high"], "contrast": contrast}
        self.finish_table(ws, headers, DATA_ROW + len(records) - 1, name.replace(" ", "") + "Table")
        ws.conditional_format(DATA_ROW, 17, DATA_ROW + len(records) - 1, 17, {"type": "text", "criteria": "containing", "value": "Includes zero", "format": self.formats["warning"]})

    def recovery_sheet(self):
        ws = self.sheet("Recovery", "Recovery · Span restoration and uncertainty", "Exact source-span recovery can coexist with outside-span edits. Separately trained system comparisons and fixed-model ablations are labelled separately.", 21)
        records = self.data["ocr_correction_metrics"]
        headers = ["System", "Condition", "Label", "Subtype", "N", "Corrupted spans", "Exact recovered", "Recovery rate", "Clean changed", "Clean change rate", "Extra-stage changes"]
        self.headers(ws, headers)
        ws.set_column(0, 1, 26)
        ws.set_column(2, 3, 17)
        ws.set_column(4, 10, 17)
        ws.set_column(11, 20, 17)
        for index, record in enumerate(records, DATA_ROW):
            excel = index + 1
            fields = ("system", "change_type", "label", "subtype", "n", "corrupted_source_spans", "exact_recovered")
            for col, field in enumerate(fields):
                self.write(ws, index, col, record[field], "integer" if col >= 4 else "body")
            count, exact = record["corrupted_source_spans"], record["exact_recovered"]
            rate = exact / count if count else None
            self.formula(ws, index, 7, f'=IF(F{excel}=0,"",G{excel}/F{excel})', rate, "calc_rate")
            self.write(ws, index, 8, record.get("clean_changed_messages"), "integer")
            clean_rate = record["clean_changed_messages"] / record["n"] if record.get("clean_changed_messages") is not None and record["n"] else None
            self.formula(ws, index, 9, f'=IF(OR(I{excel}="",E{excel}=0),"",I{excel}/E{excel})', clean_rate, "calc_rate")
            self.write(ws, index, 10, record.get("additional_stage_changed_messages"), "integer")
            self.recovery_lookup[(record["system"], record["change_type"], record["label"], record["subtype"])] = {"row": index, "rate": rate, "exact": exact, "eligible": count}
        self.finish_table(ws, headers, DATA_ROW + len(records) - 1, "RecoveryCounts")
        start = DATA_ROW + len(records) + 3
        ws.merge_range(start - 1, 0, start - 1, 10, "Recovery intervals · imported 95% bounds; whole-test resampling before masks", self.formats["section"])
        lower = ["System", "Reference", "Condition", "Label", "Unit", "Metric", "Exact count", "Reference exact", "Eligible count", "Estimate raw", "CI low raw", "CI high raw", "Display estimate", "Display CI low", "Display CI high", "CI status", "Valid draws", "Groups", "Comparison", "Analysis role", "Resampling messages"]
        self.headers(ws, lower, start)
        for index, record in enumerate(self.data["recovery_intervals"], start + 1):
            excel = index + 1
            contrast = bool(record["reference_system"])
            left = self.recovery_lookup[(record["system"], record["change_type"], record["label"], "all")]
            right = self.recovery_lookup[(record["reference_system"], record["change_type"], record["label"], "all")] if contrast else None
            for col, key in enumerate(("system", "reference_system", "change_type", "label", "unit", "metric")):
                self.write(ws, index, col, record[key])
            self.formula(ws, index, 6, "=" + _reference("Recovery", left["row"], 6), left["exact"], "calc_integer")
            if contrast:
                self.formula(ws, index, 7, "=" + _reference("Recovery", right["row"], 6), right["exact"], "calc_integer")
            self.formula(ws, index, 8, "=" + _reference("Recovery", left["row"], 5), left["eligible"], "calc_integer")
            formula = f'=IF(I{excel}=0,"",' + (f'(G{excel}-H{excel})' if contrast else f'G{excel}') + f'/I{excel})'
            self.formula(ws, index, 9, formula, record["estimate"], "calc_raw" if contrast else "calc_rate")
            self.write(ws, index, 10, record["ci_low"], "raw" if contrast else "rate")
            self.write(ws, index, 11, record["ci_high"], "raw" if contrast else "rate")
            for col, source_col, value in ((12, "J", record["estimate"]), (13, "K", record["ci_low"]), (14, "L", record["ci_high"])):
                self.formula(ws, index, col, f'=IF({source_col}{excel}="","",{source_col}{excel}' + ('*100)' if contrast else ')'), value * 100 if contrast and value is not None else value, "calc_pp" if contrast else "calc_rate")
            self.formula(ws, index, 15, _status_formula(f"K{excel}", f"L{excel}"), _interval_status(record["ci_low"], record["ci_high"]), "body") if contrast else self.write(ws, index, 15, "Rate interval")
            for col, field in enumerate(("valid_resamples", "n_groups", "comparison", "analysis_role", "resampling_n_messages"), 16):
                self.write(ws, index, col, record[field], "integer" if col in (16, 17, 20) else "body")
            self.ci_lookup[("Recovery", record["unit"], record["system"], record["reference_system"], record["change_type"], record["label"])] = {"row": index, "estimate": record["estimate"], "ci_low": record["ci_low"], "ci_high": record["ci_high"]}
        self.finish_table(ws, lower, start + len(self.data["recovery_intervals"]), "RecoveryIntervals", start)

    def joint_sheet(self):
        ws = self.sheet("Joint Outcomes", "Joint outcomes · Recovery versus prediction transitions", "Recovery status refers to C+OCR. Only fixed_model_ablation isolates the extra OCR stage; separate conditions and labels are not pooled.", 15)
        headers = ["Comparison", "System", "Reference", "Condition", "Label", "Scope", "Recovery status", "Transition", "Events", "Unique messages", "Groups", "Eligible", "Event fraction", "Causal diagnostic", "Meaning"]
        self.headers(ws, headers)
        ws.set_column(0, 3, 27)
        ws.set_column(4, 5, 12)
        ws.set_column(6, 7, 24)
        ws.set_column(8, 13, 17)
        ws.set_column(14, 14, 46)
        for index, record in enumerate(self.data["recovery_classification"], DATA_ROW):
            keys = ("comparison", "system", "reference_system", "change_type", "label", "scope", "recovery_status", "transition", "n_events", "n_unique_messages", "n_groups", "eligible_count")
            for col, key in enumerate(keys):
                self.write(ws, index, col, record[key], "integer" if col >= 8 else "body")
            excel = index + 1
            self.formula(ws, index, 12, f'=IF(L{excel}=0,"",I{excel}/L{excel})', record["n_events"] / record["eligible_count"] if record["eligible_count"] else None, "calc_rate")
            self.write(ws, index, 13, record["causal_interpretation"])
            meaning = "New error under the fixed model" if record["comparison"] == "fixed_model_ablation" and record["transition"] == "correct_to_wrong" else "Already wrong; not a new correction-caused error" if record["transition"] == "wrong_to_wrong" else "Descriptive system transition" if not record["causal_interpretation"] else "Fixed-model inference transition"
            self.write(ws, index, 14, meaning, "wrap")
            self.joint_lookup[(record["comparison"], record["change_type"], record["label"], record["recovery_status"], record["transition"])] = (index, record["n_events"])
        self.finish_table(ws, headers, DATA_ROW + len(self.data["recovery_classification"]) - 1, "JointOutcomes")

    def protocol_sheet(self):
        ws = self.sheet("Protocol", "Protocol · Experiment settings and evidence boundaries", "Configuration and dated review records are imported; human completion follows the recorded user confirmation.", 4)
        headers = ["Section", "Field", "Value", "Interpretation"]
        self.headers(ws, headers)
        ws.set_column(0, 0, 22)
        ws.set_column(1, 1, 34)
        ws.set_column(2, 2, 46)
        ws.set_column(3, 3, 72)
        data = self.data
        tests = _find_test_count(data.get("validation", {}))
        human = data["human_review"]
        completed = human.get("status") in {"completed", "completed_user_confirmed"}
        human_note = ("Completion explicitly confirmed by the user; detailed check findings retain their actual provenance."
                      if completed else "No completed human review is claimed while this record is pending.")
        if completed and human.get("outcomes_match_existing_records") and human.get("reasons_confirmed"):
            human_note = "User confirmed completion and agreement with every recorded judgment and item-level reason."
        pair_review = data.get("perturbation_review") or {}
        protected = data.get("protected_originals", {})
        historical = sum(record.get("source") == "git_history" for record in protected.values())
        protected_note = (f"{len(protected) - historical} workspace files retain their original SHA-256; {historical} original review records are checked in pinned Git history. Current review metadata is verified separately."
                          if historical else "Original SHA-256 values compared with pre-revision records.")
        facts = [
            ("Verification", "Tests passed", tests, "Software validation; not a research accuracy estimate."),
            ("Verification", "Protected original files", len(protected), protected_note),
            ("Human review", "Human review status", human.get("status", "pending"), human_note),
            ("Human review", "Reviewer", human.get("human_reviewer"), "Reviewer identity recorded from the user's explicit confirmation."),
            ("Human review", "Review date", human.get("reviewed_at") or human.get("requested_review_date"), "Review date and scope are retained in the dated audit record."),
            ("Human review", "Perturbation pairs reviewed", pair_review.get("sample_size", 0), "Distinct development messages/groups; per-item outcomes and concerns are retained in the dated review audit."),
            ("Data", "Training messages", data["protocol"].get("split_counts", {}).get("train", 46797), "Vocabulary, IDF, normalization evidence and classifier fit use training only."),
            ("Data", "Development messages", data["protocol"].get("split_counts", {}).get("dev", 10039), "All hyperparameter selection uses development only."),
            ("Data", "Test messages", data["protocol"].get("split_counts", {}).get("test", 10040), "Previously evaluated project test set; supplementary results are not a new blind test."),
            ("Data", "Quarantined training records", data["human_review"].get("target_record_count", 37), "Recorded source labels: 36 spam, 1 ham; no relabelling."),
            ("Statistics", "Bootstrap repetitions", data["statistics"]["resamples"], "Paired 95% percentile intervals; group primary, message sensitivity."),
            ("Statistics", "Primary sampling unit", "group", "Sample the full held-out group inventory before applying fixed matched masks."),
            ("Statistics", "Sensitivity sampling unit", "message", "All systems and clean/modified versions share sampling weights."),
            ("Statistics", "Seed", data["analysis_manifests"]["recovery"]["seed"], "Fixed resampling seed; does not estimate training/split uncertainty."),
            ("Statistics", "Frozen imported intervals", "Re-run analysis after changing inputs", "Editing workbook counts updates formula metrics only. Bootstrap CI bounds do not update until analysis and export are rerun."),
            ("Original diagnostic", "Harmful dev events", data["original_harm"]["events"], "Message-condition events; development-only diagnostic."),
            ("Original diagnostic", "Unique dev messages", data["original_harm"]["unique_messages"], "38 events arise from 18 independent original messages."),
            ("Study", "Status", data["study_status"], "Synthetic text perturbations, not real OCR engine output."),
            ("Study", "Interval interpretation", "pointwise 95%; no multiplicity correction", "An interval spanning or touching zero does not establish equivalence."),
            ("Study", "Alias interpretation", "C60_selected / C60_t05 / C60_lr2_t05", "Shared candidates; identical model + threshold are one prediction set, not independent replications."),
        ]
        assistance = data.get("ai_assistance") or {}
        for key, field, interpretation in (
                ("scope", "Scope", "Recorded assistance in organizing statistical data and drafting the data report."),
                ("human_verification", "Human verification", "The dated human review records retain the reviewer, scope, judgments and reasons.")):
            if assistance.get(key):
                facts.append(("AI assistance", field, assistance[key], interpretation))
        for index, fact in enumerate(facts, DATA_ROW):
            for col, value in enumerate(fact):
                self.write(ws, index, col, value, "warning" if fact[0] == "Human review" else "integer" if isinstance(value, int) else "wrap")
            ws.set_row(index, 70 if fact[0] == "AI assistance" else 42 if index >= DATA_ROW + 4 else 34)
            self.protocol_lookup[fact[1]] = (index, fact[2])
        start = DATA_ROW + len(facts) + 3
        ws.merge_range(start - 1, 0, start - 1, 3, "Actual fair-comparison configuration · one row per protocol alias", self.formats["section"])
        settings = [r for r in data["fair_metrics"] if r["change_type"] == "clean"]
        lower = ["Alias", "Model ID / policy", "Cap / actual features", "LR C / threshold"]
        self.headers(ws, lower, start)
        for index, row in enumerate(settings, start + 1):
            values = [row["system"], row["model_id"] + " / " + row["selection_policy"],
                      f"{row['feature_cap']} / {row['actual_features']}", f"{row['lr_c']} / {row['threshold']}"]
            for col, value in enumerate(values):
                self.write(ws, index, col, value, "wrap")
            ws.set_row(index, 35)
        self.finish_table(ws, lower, start + len(settings), "ActualSettings", start)
        tail = start + len(settings) + 4
        ws.merge_range(tail - 1, 0, tail - 1, 3, "Full protocol and validation fields", self.formats["section"])
        flattened = list(_flatten({"config": data["protocol"]["config"], "selection": data["run_manifest"].get("selected", {}), "validation": data.get("validation", {})}))
        for index, (key, value) in enumerate(flattened, tail):
            self.write(ws, index, 0, key.split(".")[0])
            self.write(ws, index, 1, key, "wrap")
            self.write(ws, index, 2, value, "wrap")
            ws.set_row(index, 32)
        ws.print_area(0, 0, tail + len(flattened), 3)

    def sources_sheet(self, source_path, reference):
        ws = self.sheet("Sources", "Sources · Hash-bound input evidence", "SHA-256 fingerprints identify the saved sources. Paths are provenance locators; ignored local artifacts do not ship with a clean checkout.", 5)
        headers = ["Role", "Path / locator", "SHA-256", "Check", "Scope / note"]
        self.headers(ws, headers)
        ws.set_column(0, 0, 28)
        ws.set_column(1, 1, 68)
        ws.set_column(2, 2, 70)
        ws.set_column(3, 3, 18)
        ws.set_column(4, 4, 58)
        rows = [("Workbook source JSON", str(source_path), _hash(source_path), "READ ONLY", "All numerical results and validation imported from this completed summary.")]
        rows.extend((key, record["path"], record["sha256"], "SOURCE", "Saved experiment evidence") for key, record in self.data["sources"].items())
        for path, record in self.data.get("protected_originals", {}).items():
            if record.get("source") == "git_history":
                commit = record["git_commit"]
                if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
                    raise ValueError("Historical review evidence requires a full Git commit SHA: " + path)
                rows.append(("Protected original (Git history)", f"git:{commit}:{path}", record["actual"],
                             "MATCH" if record["actual"] == record["expected"] else "MISMATCH",
                             "Historical expected SHA-256: " + record["expected"]))
                rows.append(("Current review metadata", path, record["current_actual"],
                             "MATCH" if record["current_actual"] == record["current_expected"] else "MISMATCH",
                             "Current metadata expected SHA-256: " + record["current_expected"]))
            else:
                rows.append(("Protected original", path, record["actual"],
                             "MATCH" if record["actual"] == record["expected"] else "MISMATCH",
                             "Pre-revision expected SHA-256: " + record["expected"]))
        rows.append(("Prior workbook", str(reference) if reference else "Not included", _hash(reference) if reference else "", "INCLUDED" if reference else "OPTIONAL ABSENT", "Only the original 12 demonstration cases/explorer and assignment coverage are carried forward; no new OCR cases."))
        for index, record in enumerate(rows, DATA_ROW):
            for col, value in enumerate(record):
                self.write(ws, index, col, value, "wrap")
            ws.set_row(index, 40)
        self.finish_table(ws, headers, DATA_ROW + len(rows) - 1, "SourceEvidence")

    def reference_sheets(self, reference):
        if reference is None:
            return {"included": False, "case_count": 0}
        snapshot = read_xlsx_snapshot(reference)
        if "Case Data" not in snapshot["sheets"]:
            raise ValueError("Reference workbook does not contain Case Data.")
        old = snapshot["sheets"]["Case Data"]["cells"]
        headers = [old[f"{_column(col)}7"]["value"] for col in range(25)]
        records = [[old[f"{_column(col)}{row}"]["value"] for col in range(25)] for row in range(8, 20)]
        if [record[0] for record in records] != list(range(1, 13)):
            raise ValueError("Expected the twelve numbered original demonstration cases.")
        ws = self.sheet("Case Data", "Selected Original Experiment Cases", "Twelve selected original-model demonstration cases; not new OCR examples, not an unbiased sample, and not aggregate accuracy evidence.", 25)
        self.headers(ws, headers)
        ws.set_column(0, 0, 8)
        ws.set_column(1, 3, 20)
        ws.set_column(4, 6, 54)
        ws.set_column(7, 8, 24)
        ws.set_column(9, 24, 20)
        for index, record in enumerate(records, DATA_ROW):
            for col, value in enumerate(record):
                self.write(ws, index, col, value, "rate" if col in (11, 12, 15, 16, 19, 20, 23, 24) else "wrap")
            ws.set_row(index, 76)
        self.finish_table(ws, headers, DATA_ROW + 11, "OriginalDemoCases")
        explorer = self.sheet("Case Explorer", "Explore an Original Experiment Case", "Selected original-model examples only. They do not estimate overall performance and are not OCR follow-up examples.", 7)
        explorer.freeze_panes(7, 1)
        explorer.set_column(0, 0, 23)
        explorer.set_column(1, 6, 18)
        self.write(explorer, 5, 0, "Case selected", "header")
        self.write(explorer, 5, 1, 1, "integer")
        self.write(explorer, 5, 2, "Choose 1–12", "subtitle")
        explorer.data_validation("B6", {"validate": "integer", "criteria": "between", "minimum": 1, "maximum": 12,
                                           "input_title": "Original demonstration", "input_message": "Choose an integer from 1 to 12.", "error_type": "stop"})
        first = records[0]
        for cell, label in (("A8", "Reference label"), ("D8", "Change type"), ("A10", "Original message"), ("A15", "Modified message"), ("A28", "Word edit"), ("A30", "Explanation")):
            row, col = _cell_index(cell)
            self.write(explorer, row, col, label, "header")
        for destination, source_col in (("B8", 2), ("E8", 1), ("B10", 4), ("B15", 5), ("B28", 3), ("B30", 6)):
            row, col = _cell_index(destination)
            if destination in {"B10", "B15", "B30"}:
                end = row + (3 if destination != "B30" else 3)
                explorer.merge_range(row, col, end, 6, "", self.formats["wrap"])
                for rr in range(row, end + 1):
                    explorer.set_row(rr, 24)
            self.formula(explorer, row, col, f"=INDEX('Case Data'!${_column(source_col)}$8:${_column(source_col)}$19,$B$6)", first[source_col], "wrap")
        for col, header in enumerate(("Model", "Original label", "Modified label", "Original score", "Modified score", "Original correct", "Modified correct")):
            self.write(explorer, 20, col, header, "header")
        explorer.set_row(20, 34)
        for row, (system, first_col) in enumerate((("A", 9), ("B", 13), ("C", 17), ("Majority", 21)), 21):
            self.write(explorer, row, 0, system)
            for col in range(1, 5):
                source_col = first_col + col - 1
                self.formula(explorer, row, col, f"=INDEX('Case Data'!${_column(source_col)}$8:${_column(source_col)}$19,$B$6)", first[source_col], "calc_rate" if col >= 3 else "body")
            for col, prediction_col in ((5, first_col), (6, first_col + 1)):
                address = _column(col - 4) + str(row + 1)
                self.formula(explorer, row, col, f'=IF({address}=$B$8,"Yes","No")', "Yes" if first[prediction_col] == first[2] else "No", "body")
        explorer.merge_range("A36:G37", "Scores are model spam probabilities, not per-message accuracy. Labels are dataset references. The original A/B/C settings are retained; this is not C-60k evidence.", self.formats["warning"])
        explorer.print_area("A1:G38")
        if "Coverage Data" in snapshot["sheets"]:
            old_coverage = snapshot["sheets"]["Coverage Data"]["cells"]
            coverage = self.sheet("Coverage Data", "Aggregate OCR-like Assignment Coverage", "Carried forward from the prior workbook. Coverage = changed / assigned; subtype=all rows are totals and must not be added to subtype rows.", 7)
            coverage_headers = [old_coverage[f"{_column(col)}7"]["value"] for col in range(7)]
            self.headers(coverage, coverage_headers)
            coverage.set_column(0, 2, 22)
            coverage.set_column(3, 6, 17)
            for row in range(8, 24):
                for col in range(6):
                    self.write(coverage, row - 1, col, old_coverage[f"{_column(col)}{row}"]["value"], "integer" if col >= 3 else "body")
                assigned = old_coverage[f"E{row}"]["value"]
                changed = old_coverage[f"F{row}"]["value"]
                self.formula(coverage, row - 1, 6, f'=IF(E{row}=0,"",F{row}/E{row})', changed / assigned if assigned else None, "calc_rate")
            self.finish_table(coverage, coverage_headers, 22, "PriorAssignmentCoverage")
            coverage.merge_range("A26:G27", "Aggregate test coverage is 8,918 / 10,040. The subtype assignment rows partition each label; they are not separate independent test sets.", self.formats["warning"])
        return {"included": True, "path": str(reference), "sha256": _hash(reference), "case_count": len(records)}

    def overview(self, source_path):
        ws = self.book.get_worksheet_by_name("Overview")
        ws.set_column(0, 0, 29)
        ws.set_column(1, 1, 24)
        ws.set_column(2, 4, 19)
        ws.set_column(5, 5, 21)
        ws.set_column(6, 7, 20)
        ws.freeze_panes(7, 2)
        ws.merge_range("A2:H2", "NLP Paper Revision · Experiments and Evidence", self.formats["title"])
        ws.set_row(1, 38)
        ws.merge_range("A4:H4", "Supplementary experiments on the previously evaluated project test set. Feature budgets, thresholds, recovery and classification are assessed separately. Blue: imported facts; teal: auditable Excel formulas.", self.formats["subtitle"])
        ws.set_row(3, 35)
        for col, value in enumerate(("Comparison / metric", "Condition / scope", "Estimate", "95% CI lower", "95% CI upper", "CI status", "Interpretation", "")):
            self.write(ws, HEADER_ROW, col, value, "header")
        ws.set_row(HEADER_ROW, 34)
        items = []
        for condition in CONDITIONS:
            key = ("Fair CI", "group", "C60_t05", "B60_t05", condition, "matched", "modified", "spam_f1")
            items.append(("C60 − B60 · Spam F1", condition, "Fair CI", self.ci_lookup[key], 14, "Both: 60k features / threshold 0.5 / LR C=2"))
        recovery = self.ci_lookup[("Recovery", "group", "C+OCR", "C", "ocr_like", "all")]
        items.append(("C+OCR − C · Recovery", "OCR / matched", "Recovery", recovery, 12, "Exact span recovery; assess downstream utility separately"))
        f1 = self.ci_lookup[("OCR CI", "group", "C+OCR", "C", "ocr_like", "matched", "modified", "spam_f1")]
        items.append(("C+OCR − C · Spam F1", "OCR / matched", "OCR CI", f1, 14, "System comparison; does not isolate correction alone"))
        for row, (label, scope, sheet, item, source_col, note) in enumerate(items, DATA_ROW):
            self.write(ws, row, 0, label)
            self.write(ws, row, 1, scope)
            for offset, field in enumerate(("estimate", "ci_low", "ci_high")):
                self.formula(ws, row, 2 + offset, "=" + _reference(sheet, item["row"], source_col + offset), item[field] * 100 if item[field] is not None else None, "calc_pp")
            status_col = 15 if sheet == "Recovery" else 17
            self.formula(ws, row, 5, "=" + _reference(sheet, item["row"], status_col), _interval_status(item["ci_low"], item["ci_high"]), "wrap")
            ws.merge_range(row, 6, row, 7, note, self.formats["wrap"])
            ws.set_row(row, 35)
        ws.merge_range("A15:H15", "Mechanism diagnostics and review limits", self.formats["section"])
        fixed = "fixed_model_ablation"
        harm = self.joint_lookup[(fixed, "ocr_like", "all", "exact_recovery", "correct_to_wrong")]
        still = self.joint_lookup[(fixed, "ocr_like", "all", "exact_recovery", "wrong_to_wrong")]
        helped = self.joint_lookup[(fixed, "ocr_like", "all", "exact_recovery", "wrong_to_correct")]
        details = [
            (15, "Exact recovery, incorrect classification", f"={_reference('Joint Outcomes', harm[0], 8)}+{_reference('Joint Outcomes', still[0], 8)}", harm[1] + still[1], f"{harm[1] + still[1]} = {harm[1]} new error + {still[1]} already-wrong cases; do not attribute all errors to correction."),
            (16, "Correction: correct → wrong", "=" + _reference("Joint Outcomes", harm[0], 8), harm[1], "Same fitted classifier and threshold; only the additional OCR stage is switched."),
            (17, "Already wrong → still wrong", "=" + _reference("Joint Outcomes", still[0], 8), still[1], "Exact text recovery does not guarantee correct classification."),
            (18, "Additional OCR: wrong → correct", "=" + _reference("Joint Outcomes", helped[0], 8), helped[1], "Report improvements alongside new errors to show both effects."),
        ]
        for row, label, formula, cached, note in details:
            ws.merge_range(row, 0, row, 2, label, self.formats["body"])
            self.formula(ws, row, 3, formula, cached, "calc_integer")
            ws.merge_range(row, 4, row, 7, note, self.formats["wrap"])
            ws.set_row(row, 30)
        human = self.data["human_review"]
        human_done = human.get("status") in {"completed", "completed_user_confirmed"}
        human_note = (f"{human.get('human_reviewer', 'Not recorded')} / {human.get('reviewed_at', 'Not recorded')}. Completion confirmed by the user; see the dated audit records."
                      if human_done else "Pending: no completed human review is recorded for this scope.")
        if human_done and human.get("outcomes_match_existing_records") and human.get("reasons_confirmed"):
            human_note = (f"{human.get('human_reviewer')} / {human.get('reviewed_at')}. "
                          "User confirmed completion and agreement with all recorded judgments and reasons.")
        historical = sum(record.get("source") == "git_history" for record in self.data.get("protected_originals", {}).values())
        protected_note = (f"{len(self.data.get('protected_originals', {})) - historical} unchanged workspace files; {historical} original review records verified in Git history. Current review metadata is also checked."
                          if historical else "All recorded SHA-256 values match their pre-revision fingerprints.")
        for row, field, label, note in ((20, "Human review status", "37-record quarantine · Human review", human_note),
                                         (21, "Perturbation pairs reviewed", "Original / perturbed pairs reviewed", "Distinct development messages and groups; findings and uncertain cases remain in the dated audit."),
                                         (22, "Tests passed", "Software tests passed", "Software regression validation; not evidence of research accuracy."),
                                         (23, "Protected original files", "Protected original evidence", protected_note)):
            source_row, value = self.protocol_lookup[field]
            ws.merge_range(row, 0, row, 2, label, self.formats["warning"] if row == 20 else self.formats["body"])
            self.formula(ws, row, 3, "=" + _reference("Protocol", source_row, 2), value, "warning" if row == 20 else "calc_integer")
            ws.merge_range(row, 4, row, 7, note, self.formats["warning"] if row == 20 else self.formats["wrap"])
            ws.set_row(row, 36)
        ws.merge_range("A26:H27", "C60_selected, C60_t05 and C60_lr2_t05 share candidates and select the same model/threshold here; they are not three independent replications. Intervals are conditional on fixed models, one split and synthetic noise; they do not cover multiple training seeds or real OCR.", self.formats["warning"])
        ws.set_row(25, 26)
        ws.set_row(26, 26)
        ws.merge_range("A29:H29", "Perturbed classification at a common threshold · Data linked to Fair Results", self.formats["section"])
        self.headers(ws, ["Condition", "B60_t05", "C_original", "C60_t05"], 47)
        series_values = []
        for row, condition in enumerate(CONDITIONS, 48):
            self.write(ws, row, 0, condition)
            for col, system in enumerate(("B60_t05", "C_original", "C60_t05"), 1):
                reference, value = self.result("Fair Results", system, condition, "matched", "modified", "spam_f1")
                self.formula(ws, row, col, "=" + reference, value, "calc_rate")
                series_values.append(value)
        chart = self.book.add_chart({"type": "line"})
        for col, color in enumerate(("#153552", "#7A8C9A", "#109B9B"), 1):
            chart.add_series({"name": "='Overview'!$%s$48" % _column(col),
                              "categories": "='Overview'!$A$49:$A$51",
                              "values": "='Overview'!$%s$49:$%s$51" % (_column(col), _column(col)),
                              "line": {"color": color, "width": 2.5}, "marker": {"type": "circle", "size": 5}})
        chart.set_title({"name": "Spam F1 · matched changed messages"})
        chart.set_y_axis({"name": "Spam F1", "num_format": "0.0%", "min": math.floor((min(series_values) - .002) * 1000) / 1000,
                          "max": math.ceil((max(series_values) + .002) * 1000) / 1000, "major_gridlines": {"visible": True, "line": {"color": "#E5ECEF"}}})
        chart.set_x_axis({"name": "Controlled perturbation"})
        chart.set_legend({"position": "bottom"})
        chart.set_style(13)
        chart.set_size({"width": 1060, "height": 320})
        ws.insert_chart("A31", chart, {"x_offset": 3, "y_offset": 3})
        ws.merge_range("A53:H54", "Read: Fair Results / CI → Original Results / CI → OCR Results / CI → Recovery → Joint Outcomes. Editing counts updates formula metrics, but frozen CIs require rerunning analysis and export. The original 12 cases are demonstrations, not estimates of overall performance.", self.formats["subtitle"])
        ws.merge_range("A56:H56", "Source JSON SHA-256: " + _hash(source_path), self.formats["subtitle"])
        ws.print_area("A1:H57")


def _interval_status(low, high):
    if low is None or high is None:
        return "Undefined"
    return "Includes zero" if low <= 0 <= high else "Below zero" if high < 0 else "Above zero"


def _status_formula(low, high):
    return f'=IF(OR({low}="",{high}=""),"Undefined",IF(AND({low}<=0,{high}>=0),"Includes zero",IF({high}<0,"Below zero","Above zero")))'


def _find_test_count(validation):
    preferred = ("python_tests_passed", "pytest_passed", "tests_passed", "passed")
    for key in preferred:
        if key in validation and isinstance(validation[key], int) and not isinstance(validation[key], bool):
            return validation[key]
    for value in validation.values():
        if isinstance(value, dict):
            result = _find_test_count(value)
            if result is not None:
                return result
    return None


def _flatten(value, prefix=""):
    for key, item in value.items():
        name = prefix + "." + key if prefix else key
        if isinstance(item, dict):
            yield from _flatten(item, name)
        elif isinstance(item, list):
            yield name, json.dumps(item, ensure_ascii=False)
        else:
            yield name, item


def build_workbook(source, output, *, reference=None, copy_to=None, overwrite=False):
    """Build and verify an Excel workbook, preserving the read-only sources."""
    source, output = Path(source), Path(output)
    reference = Path(reference) if reference is not None else DEFAULT_REFERENCE if DEFAULT_REFERENCE.is_file() else None
    if reference is not None and not reference.is_file():
        raise ValueError("Requested reference workbook does not exist.")
    if output.exists() and not overwrite:
        raise ValueError("Workbook already exists; choose another output or pass --overwrite.")
    protected = {path.resolve(): _hash(path) for path in (source, reference) if path is not None}
    destinations = [output.resolve()] + ([Path(copy_to).resolve()] if copy_to else [])
    if any(path in protected for path in destinations):
        raise ValueError("Workbook outputs must not replace a source or reference file.")
    data = json.loads(source.read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    builder = WorkbookBuilder(data, output)
    overview = builder.book.add_worksheet("Overview")
    overview.hide_gridlines(2)
    for sheet, key in (("Fair Results", "fair_metrics"), ("Original Results", "original_metrics"), ("OCR Results", "ocr_metrics")):
        builder.result_sheet(sheet, key)
    for sheet, metrics, contrasts, results in (("Fair CI", "fair_intervals", "fair_contrasts", "Fair Results"),
                                               ("Original CI", "original_intervals", "original_contrasts", "Original Results"),
                                               ("OCR CI", "ocr_intervals", "ocr_contrasts", "OCR Results")):
        builder.ci_sheet(sheet, metrics, contrasts, results)
    builder.recovery_sheet()
    builder.joint_sheet()
    builder.protocol_sheet()
    builder.sources_sheet(source, reference)
    reference_info = builder.reference_sheets(reference)
    builder.overview(source)
    order = ["Overview", "Fair Results", "Fair CI", "Original Results", "Original CI", "OCR Results", "OCR CI", "Recovery", "Joint Outcomes", "Protocol", "Sources", "Case Explorer", "Case Data", "Coverage Data"]
    builder.book.worksheets_objs.sort(key=lambda ws: order.index(ws.name))
    builder.book.close()
    if any(_hash(path) != fingerprint for path, fingerprint in protected.items()):
        raise ValueError("A read-only workbook source changed during generation.")
    verification = verify_workbook(output)
    if copy_to:
        destination = Path(copy_to)
        if destination.exists() and not overwrite:
            raise ValueError("Workbook copy already exists; choose another destination or pass --overwrite.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, destination)
        if _hash(output) != _hash(destination):
            raise ValueError("Workbook copy hash differs.")
    return {"output": str(output), "sha256": _hash(output), "source_sha256": _hash(source),
            "reference": reference_info, "formula_count": builder.formulas, **verification}


def verify_workbook(path):
    snapshot = read_xlsx_snapshot(path)
    errors = []
    formulas = 0
    for name, sheet in snapshot["sheets"].items():
        for address, cell in sheet["cells"].items():
            if cell["type"] == "e" or cell["value"] in ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!"):
                errors.append(name + "!" + address)
            if cell["formula"] is not None:
                formulas += 1
                if cell["value"] is None:
                    errors.append(name + "!" + address + " missing cached formula value")
                if "!" in cell["formula"] and re.search(r"(?<!')\b(?:Overview|Protocol|Recovery)!", cell["formula"]):
                    errors.append(name + "!" + address + " unquoted cross-sheet reference")
    if errors or not snapshot["charts"] or not snapshot["tables"]:
        raise ValueError("Workbook OOXML verification failed: " + "; ".join(errors or ["missing native chart or structured tables"]))
    return {"sheets": list(snapshot["sheets"]), "formula_cells": formulas,
            "native_charts": len(snapshot["charts"]), "tables": len(snapshot["tables"]), "formula_errors": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("docs/revision-results.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--copy-to", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    result = build_workbook(**vars(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
