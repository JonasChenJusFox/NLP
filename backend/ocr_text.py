"""Opt-in synthetic OCR-like edits and a conservative text post-corrector."""

import copy
import json
import random
import re
from collections import Counter
from pathlib import Path

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from backend.text import ConservativeNormalizer, METHODS, perturb, tokenize


DEFAULT_OCR_CONFIG = Path(__file__).with_name("ocr_config.json")
SUBTYPES = ("letter_digit", "multi_character", "internal_space")


def load_ocr_config(path=DEFAULT_OCR_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(config)
    return config


def validate_config(config):
    if config["format_version"] != 1 or config["max_changed_words"] != 1:
        raise ValueError("OCR extension requires format_version=1 and max_changed_words=1.")
    if type(config["seed"]) is not int:
        raise ValueError("OCR seed must be an integer.")
    noise, correction = config["perturbation"], config["correction"]
    if set(noise["subtype_weights"]) != set(SUBTYPES):
        raise ValueError("Configure all three OCR subtypes.")
    if any(not isinstance(w, (int, float)) or not 0 < w < float("inf")
           for w in noise["subtype_weights"].values()):
        raise ValueError("Subtype weights must be finite and positive.")
    if set(noise["mappings"]) != set(SUBTYPES[:2]):
        raise ValueError("Configure letter_digit and multi_character mappings.")
    for subtype, pairs in noise["mappings"].items():
        if not pairs or len({tuple(pair) for pair in pairs}) != len(pairs):
            raise ValueError("Mappings must be nonempty and unique.")
        for source, output in pairs:
            if not re.fullmatch("[a-z]+", source) or not re.fullmatch("[a-z0-9]+", output) or source == output:
                raise ValueError("Mappings require lowercase ASCII letters to letters/digits.")
            if subtype == "letter_digit" and not (len(source) == len(output) == 1 and output.isdigit()):
                raise ValueError("letter_digit requires one letter to one digit.")
            if subtype == "multi_character" and (not output.isalpha() or max(len(source), len(output)) < 2):
                raise ValueError("multi_character requires a multiple-character confusion.")
    for value in (noise["min_word_length"], noise["min_fragment_length"],
                  correction["min_df"], correction["min_context_df"], correction["min_fragment_length"]):
        if type(value) is not int or value < 1:
            raise ValueError("Lengths and count thresholds must be positive integers.")
    if not 1 <= correction["min_frequency_ratio"] < float("inf"):
        raise ValueError("min_frequency_ratio must be finite and at least one.")


def _sites(word, subtype, noise):
    if subtype == "internal_space":
        limit = noise["min_fragment_length"]
        return [(i, i, " ") for i in range(limit, len(word) - limit + 1)]
    sites = []
    for source, output in noise["mappings"][subtype]:
        for i in range(len(word) - len(source) + 1):
            if word[i:i + len(source)].lower() == source:
                replacement = output.upper() if word[i:i + len(source)].isupper() else output
                sites.append((i, i + len(source), replacement))
    return sites


def perturb_ocr(text, seed=42, config=None, subtype=None):
    """Choose subtype, then word, then one operation. No eligibility fallback."""
    config = config if config is not None else load_ocr_config()
    if subtype is not None and subtype not in SUBTYPES:
        raise ValueError(f"Unknown OCR subtype: {subtype}")
    noise = config["perturbation"]
    rng = random.Random(seed)
    chosen = subtype or rng.choices(SUBTYPES, weights=[noise["subtype_weights"][s] for s in SUBTYPES])[0]
    tokens = tokenize(text)
    eligible = []
    for index, token in enumerate(tokens):
        word = token["value"]
        if not token["protected"] and word.isascii() and re.fullmatch("[a-zA-Z]+", word) and len(word) >= noise["min_word_length"]:
            sites = _sites(word, chosen, noise)
            if sites:
                eligible.append((index, sites))
    selected, operation = None, None
    if eligible:
        selected, sites = rng.choice(eligible)
        operation = rng.choice(sites)
    edits, cursor = [], 0
    for index, token in enumerate(tokens):
        raw = token["value"]
        output = raw
        if index == selected:
            start, end, replacement = operation
            output = raw[:start] + replacement + raw[end:]
            edits.append({"source_start": token["start"], "source_end": token["start"] + len(raw),
                          "output_start": cursor, "output_end": cursor + len(output),
                          "original": raw, "replacement": output, "subtype": chosen,
                          "operation_source_start": token["start"] + start,
                          "operation_source_end": token["start"] + end,
                          "operation_original": raw[start:end], "operation_replacement": replacement})
        token.update(output=output, changed=output != raw, source_end=token["start"] + len(raw),
                     output_start=cursor, output_end=cursor + len(output))
        cursor += len(output)
    return {"text": "".join(t["output"] for t in tokens), "tokens": tokens, "edits": edits,
            "changed": selected is not None, "subtype": chosen,
            "eligible_word_count": len(eligible), "changed_word_count": int(selected is not None),
            "edit_operation_count": int(selected is not None)}


def perturb_extension(text, method="ocr_like", seed=42, config=None, subtype=None):
    """Original methods delegate unchanged; OCR is deliberately opt-in."""
    if method in METHODS:
        return perturb(text, method, seed)
    if method != "ocr_like":
        raise ValueError(f"Unknown change type: {method}")
    return perturb_ocr(text, seed, config, subtype)


def _plain(token):
    return token["word"] and token["value"].isascii() and bool(re.fullmatch("[a-z]+", token["value"]))


class OCRNormalizer(BaseEstimator, TransformerMixin):
    """One inverse confusion or evidenced fragment merge, with abstention."""

    def __init__(self, config=None):
        self.config = config

    def fit(self, X, y=None):
        self.config_ = copy.deepcopy(self.config if self.config is not None else load_ocr_config())
        validate_config(self.config_)
        self.vocabulary_, self.frequency_, self.context_ = Counter(), Counter(), Counter()
        self.protection_ = ConservativeNormalizer()
        for text in X:
            tokens = tokenize(text)
            # Counts use both labels and training text only. Case is retained for protection at inference.
            words = [t["value"].lower() for t in tokens if t["word"] and re.fullmatch("[a-zA-Z]+", t["value"])]
            self.vocabulary_.update(set(words))
            self.frequency_.update(words)
            pairs = set()
            for i in range(len(tokens) - 2):
                a, gap, b = tokens[i:i + 3]
                if a["word"] and b["word"] and gap["value"] == " ":
                    pairs.add((a["value"].lower(), b["value"].lower()))
            self.context_.update(pairs)
        return self

    def transform(self, X):
        check_is_fitted(self, "vocabulary_")
        return [self.normalize(text)["text"] for text in X]

    def _inverse_candidates(self, raw):
        candidates = set()
        for pairs in self.config_["perturbation"]["mappings"].values():
            for source, noisy in pairs:
                for i in range(len(raw) - len(noisy) + 1):
                    if raw[i:i + len(noisy)] == noisy:
                        candidates.add(raw[:i] + source + raw[i + len(noisy):])
        return sorted(candidates - {raw})

    def _context_support(self, tokens, start_index, end_index, candidate):
        support = 0
        if start_index >= 2 and tokens[start_index - 1]["value"] == " " and _plain(tokens[start_index - 2]):
            support = max(support, self.context_[(tokens[start_index - 2]["value"], candidate)])
        if end_index + 2 < len(tokens) and tokens[end_index + 1]["value"] == " " and _plain(tokens[end_index + 2]):
            support = max(support, self.context_[(candidate, tokens[end_index + 2]["value"])])
        return support

    def normalize(self, text):
        check_is_fitted(self, "vocabulary_")
        tokens = tokenize(text)
        cfg = self.config_["correction"]
        proposals, records = [], []
        for i, token in enumerate(tokens):
            if not token["word"]:
                continue
            raw = token["value"]
            candidates = self._inverse_candidates(raw)
            if not candidates:
                continue  # OOV alone is not an error signal.
            if token["protected"] or self.protection_._protected_word(token) or not raw.isascii():
                reason = "protected"
            elif raw in self.vocabulary_:
                reason = "known_word"
            else:
                reason = None
            evidence = [{"text": c, "df": self.vocabulary_[c], "count": self.frequency_[c],
                         "context_df": self._context_support(tokens, i, i, c)} for c in candidates]
            supported = [c for c in evidence if c["df"] >= cfg["min_df"]]
            if reason is None:
                if len(supported) > 1:
                    reason = "ambiguous"
                elif not supported:
                    reason = "insufficient_evidence"
                else:
                    best = supported[0]
                    if best["count"] < cfg["min_frequency_ratio"] * max(1, self.frequency_[raw]):
                        reason = "insufficient_frequency"
                    elif best["context_df"] < cfg["min_context_df"]:
                        reason = "insufficient_context"
                    else:
                        reason = "accepted"
            record = {"input_start": token["start"], "input_end": token["start"] + len(raw),
                      "original": raw, "output": supported[0]["text"] if reason == "accepted" else raw,
                      "kind": "inverse_confusion", "candidates": evidence,
                      "accepted": reason == "accepted", "reason": reason}
            records.append(record)
            if record["accepted"]:
                proposals.append(record)
        for i in range(len(tokens) - 2):
            left, gap, right = tokens[i:i + 3]
            if not (left["word"] and right["word"] and gap["value"] == " "):
                continue
            a, b = left["value"], right["value"]
            joined = a + b
            # Ordinary spaces, names, abbreviations, and two established words are protected.
            if min(len(a), len(b)) < cfg["min_fragment_length"] or not (_plain(left) and _plain(right)):
                continue
            if joined not in self.vocabulary_:
                continue
            support = self._context_support(tokens, i, i + 2, joined)
            if a in self.vocabulary_ and b in self.vocabulary_:
                reason = "valid_fragments"
            elif self.vocabulary_[joined] < cfg["min_df"]:
                reason = "insufficient_evidence"
            elif self.frequency_[joined] < cfg["min_frequency_ratio"] * max(1, self.frequency_[a], self.frequency_[b]):
                reason = "insufficient_frequency"
            elif support < cfg["min_context_df"]:
                reason = "insufficient_context"
            else:
                reason = "accepted"
            raw = text[left["start"]:right["start"] + len(b)]
            record = {"input_start": left["start"], "input_end": right["start"] + len(b),
                      "original": raw, "output": joined if reason == "accepted" else raw,
                      "kind": "fragment_merge", "accepted": reason == "accepted", "reason": reason,
                      "candidates": [{"text": joined, "df": self.vocabulary_[joined],
                                      "count": self.frequency_[joined], "context_df": support}]}
            records.append(record)
            if record["accepted"]:
                proposals.append(record)
        # Reject every overlapping proposal instead of selecting an arbitrary correction.
        conflicts = {id(a) for a in proposals for b in proposals if a is not b
                     and a["input_start"] < b["input_end"] and b["input_start"] < a["input_end"]}
        for record in proposals:
            if id(record) in conflicts:
                record.update(accepted=False, reason="ambiguous_overlap", output=record["original"])
        edits = sorted((r for r in proposals if r["accepted"]), key=lambda r: r["input_start"])
        output, cursor, delta = [], 0, 0
        for record in edits:
            start, end = record["input_start"], record["input_end"]
            output.extend((text[cursor:start], record["output"]))
            record.update(output_start=start + delta, output_end=start + delta + len(record["output"]))
            delta += len(record["output"]) - (end - start)
            cursor = end
        output.append(text[cursor:])
        for record in records:
            if not record["accepted"]:
                span = project_span(record["input_start"], record["input_end"], edits)
                record.update(output_start=span[0] if span else None, output_end=span[1] if span else None)
        return {"text": "".join(output), "records": records, "edits": edits,
                "changed": bool(edits)}


def project_span(start, end, edits):
    """Map a half-open span through disjoint edits; reject boundary-crossing edits."""
    for edit in edits:
        a, b = edit["input_start"], edit["input_end"]
        if a < start < b or a < end < b:
            return None
    def shift(position):
        return position + sum(len(e["output"]) - (e["input_end"] - e["input_start"])
                              for e in edits if e["input_end"] <= position)
    return shift(start), shift(end)


def normalize_trace(model, text, extra=True):
    """Audit both stages, keeping each stage's own input/output coordinates."""
    base = model.named_steps["normalize"].normalize(text)
    base_edits, cursor = [], 0
    for token in base["tokens"]:
        if token["changed"]:
            base_edits.append({"input_start": token["start"], "input_end": token["start"] + len(token["value"]),
                               "output_start": cursor, "output_end": cursor + len(token["output"]),
                               "original": token["value"], "output": token["output"]})
        cursor += len(token["output"])
    ocr = model.named_steps["ocr"].normalize(base["text"]) if extra and "ocr" in model.named_steps else {
        "text": base["text"], "records": [], "edits": [], "changed": False}
    return {"text": ocr["text"], "base_text": base["text"], "base_records": base["records"],
            "ocr_records": ocr["records"], "stages": [base_edits, ocr["edits"]],
            "additional_stage_changed": ocr["text"] != base["text"]}


def recovery(source_text, variant, trace):
    """Exact edited-source-span recovery, independent of classification correctness."""
    if not variant["changed"]:
        return {"eligible": False, "exact": False, "recovered_span": None, "outside_span_changed": False}
    edit = variant["edits"][0]
    span = (edit["output_start"], edit["output_end"])
    for stage in trace["stages"]:
        span = project_span(*span, stage)
        if span is None:
            break
    observed = trace["text"][span[0]:span[1]] if span is not None else None
    outside = span is None or (trace["text"][:span[0]] != source_text[:edit["source_start"]]
                               or trace["text"][span[1]:] != source_text[edit["source_end"]:])
    return {"eligible": True, "exact": observed == edit["original"], "recovered_span": observed,
            "outside_span_changed": outside, "whole_message_exact": trace["text"] == source_text}
