# Synthetic OCR-like noise: follow-up experiment

This extension studies text-level corruption and post-correction for the SMS
classifiers. It does not train an image-to-text model. Generated inputs are
**synthetic OCR-like noise**, not actual OCR output or an estimate of real OCR
error distributions. No Proposal file was available in this checkout.

The main project's test set has already been evaluated. This is a follow-up
extension using that partition, not a claim of a completely unseen test set.
Correction settings are specified before final evaluation; test results must
not drive further rule selection or attempts to outperform B.

## Research connection and verified references

1. Robin Schaefer and Clemens Neudecker. 2020. **A Two-Step Approach for
   Automatic OCR Post-Correction.** Proceedings of the 4th Joint SIGHUM Workshop
   on Computational Linguistics for Cultural Heritage, Social Sciences,
   Humanities and Literature, pp. 52–57. International Committee on Computational
   Linguistics. [Paper and bibliography](https://aclanthology.org/2020.latechclfl-1.6/).
   Their historical German OCR experiment uses a detector before an LSTM
   corrector. Filtering likely errors reduces erroneous changes to correct
   characters relative to their one-step approach. This motivates detection
   and abstention here; our lexical rules do not reproduce their neural system
   or transfer its measured performance to SMS.

2. Thi Tuyet Hai Nguyen, Adam Jatowt, Mickaël Coustaty, and Antoine Doucet.
   **Survey of Post-OCR Processing Approaches.** ACM Computing Surveys 54(6),
   Article 124, 37 pp. DOI: [10.1145/3453476](https://doi.org/10.1145/3453476).
   The [author-hosted version](https://adammo12.github.io/adamjatowt/cs21.pdf)
   records July 2021 publication; bibliographic indexing of the volume also
   uses 2022. Sections 2 and 5 discuss error detection, single/multiple-character
   transformations, word-boundary errors, and lexical/contextual evidence.
   These support a bounded candidate inventory and context checks, while
   motivating separate text-restoration and downstream-classification measures.

3. Christophe Rigaud, Antoine Doucet, Mickaël Coustaty, and Jean-Philippe Moreux.
   2019. **ICDAR 2019 Competition on Post-OCR Text Correction.** ICDAR,
   pp. 1588–1593. [Authors' deposited paper](https://zenodo.org/records/3459116).
   The competition separates error detection and correction and uses aligned
   OCR/reference text. Its task design supports explicit character-span
   accounting rather than comparing output token indices.

4. Guillaume Chiron, Antoine Doucet, Mickaël Coustaty, Muriel Visani, and
   Jean-Philippe Moreux. 2017. **Impact of OCR errors on the use of digital
   libraries: Towards a better access to information.** ACM/IEEE Joint
   Conference on Digital Libraries. DOI: 10.1109/JCDL.2017.7991582.
   [Research-group-hosted paper](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/0799158228129.pdf).
   Its error table includes OCR `rn` for reference `m`, supporting a
   multiple-character confusion example.

The original C and this extension both use bounded transformation candidates
and training-vocabulary evidence. C+OCR adds an explicit confusion-pattern
gate, frequency/context requirements, and abstention on competing candidates.
Recovering corrupted words can restore classifier features, but modifying
valid source content can also remove useful features or introduce false
positives. Informal SMS spelling makes aggressive dictionary correction
particularly unsuitable.

References and claims were checked against the linked primary sources on
2026-11-30. The literature motivates the error classes; the exact small
inventory and equal sampling weights below are controlled experimental
choices, not frequencies estimated from those papers.

## Configured noise and audit interface

`backend/ocr_config.json` defines the seed, mappings, subtype weights and
acceptance thresholds. The inventory is:

| Subtype | One operation inside one original word |
| --- | --- |
| `letter_digit` | `o → 0` or `l → 1` |
| `multi_character` | `m → rn` or `rn → m` |
| `internal_space` | Insert one ASCII space, leaving at least two characters on either side |

Letter/digit rules are illustrative visual-confusion hypotheses. The `m/rn`
rules model fragmentation/merging; internal spaces model word segmentation.
Only ASCII alphabetic words of at least three characters are eligible. Case is
preserved for generated letter replacements; the corrector still protects
capitalization. URLs, emails, phone numbers and numeric spans use the existing
tokenizer's protections. Ordinals and alphanumeric tokens are ineligible.

Each condition uses the existing `message_seed(seed, message_id)` convention,
with no label input. For aggregate `ocr_like`, draw one of the three subtypes
with equal weights **before** checking eligibility. Choose uniformly among
eligible original words, then uniformly among applicable operations. If that
subtype has no eligible word, retain the input with `changed=false`; do not
switch subtypes. The same budgets and rules apply to both labels.

Each subtype also has its own independently generated condition. Those are
separate analyses and are never pooled to construct the aggregate. Every
aggregate metric contains each source message exactly once. All generation
occurs after loading and validating frozen train/dev/test partitions.

`perturb_extension` delegates the three original methods to their original
implementation and adds opt-in `ocr_like`. The original default `METHODS`, API
and browser controls remain the main experiment's three methods. Existing
return fields (`text`, `tokens`, `changed`, word counts) are retained.

An edit logs the whole original word's `[source_start, source_end)` and noisy
`[output_start, output_end)`, original/replacement text, subtype, and the single
operation's source offsets and replacement. All offsets count Python Unicode
characters, not UTF-8 bytes. An inserted space still edits one source word.

## C+OCR and the fixed-model ablation

Training and inference use the same pipeline:

```text
original conservative normalization → OCR post-correction → word TF-IDF → LR
```

The OCR stage fits document frequency, token counts and adjacent-word context
document frequencies from normalized **training text only, from both labels**.
No prediction input updates these counts. Original normalization is fitted on
the same training partition. Only development data select LR regularization
and the spam threshold, using mean F1 on clean and aggregate `ocr_like` dev,
with the original FPR/proximity-to-0.5/grid-order tie breaks.

Correction parameters are predefined, not selected against test results:

- A word needs an inverse configured confusion pattern; OOV alone does not
  trigger correction. A word seen in training is retained, even at low count.
- Preserve the original normalizer's possible-name/abbreviation, capitalization,
  apostrophe, ordinal and numeric protections. There is no global `rn → m`
  or `0 → o` substitution.
- Generate candidates by reversing exactly one configured operation. Require
  exactly one candidate with training document frequency at least 5, token
  frequency at least 5 times the source count (with a floor of 1), and a left
  or right training context observed in at least 2 training documents.
- Consider fragment merging only across one literal space, with lowercase
  ASCII fragments at least two characters long. At least one fragment must be
  absent from training. The joined word must satisfy the same document/context
  checks and exceed 5 times either fragment's token count (floor 1).
- Reject all overlapping accepted proposals, rather than resolving conflicts
  by iteration order. Unsupported or insufficiently evidenced inputs remain.

Audit records include candidates and their counts/context support, acceptance,
rejection reasons, original/output strings, and stage-specific input/output
spans. Base and OCR stage offsets belong to different coordinate systems.

**System comparison:** the frozen original C versus a separately trained C+OCR.
This includes training/preprocessing/parameter-selection differences.

**Fixed-model ablation:** `C+OCR` versus `C+OCR_without_ocr` uses the identical
fitted C+OCR TF-IDF vectorizer, classifier and threshold. Only the additional
OCR stage is toggled; original normalization remains active. `run.json` records
hashes of those shared fitted components. Only this comparison isolates
prediction changes due to the additional stage for that fixed model.

## Metrics and source-text interpretation

`metrics.csv` reuses the main experiment's spam precision/recall/F1, ham FPR,
confusion counts (`tn,fp,fn,tp`), full/matched scopes and modified-minus-clean
deltas. Matched pairs use exactly the actually changed message IDs. An empty
scope has undefined rates, and ham FPR is undefined when no ham is present.

`coverage.csv` records label totals, assigned-subtype counts, changed counts
and changed/assigned coverage. `subtype=all` is the total for that condition;
other rows partition assignments, including unchanged assigned messages.

`correction_metrics.csv` reports C, C+OCR and the fixed-model ablation:

- **Exact recovery:** numerator = recorded corrupted source words/spans restored
  exactly; denominator = actually corrupted source spans, one per changed
  message. Offset projection through both normalizer stages handles character
  expansion/contraction, prior edits and fragment merging. A correction that
  crosses an edited span's boundary cannot be credited as exact recovery.
- **Clean-input modification:** messages whose final normalized text differs
  from the unperturbed dataset source / all clean messages in the label group.
  This includes original normalization; `additional_stage_changed_messages`
  separately records changes attributable to the extra OCR stage.
- Audit records also distinguish full-message exact restoration and changes
  outside the corrupted source span. No word-level modification-rate claim is
  made, and CER is not reported.

The dataset source is the reference, not verified correct spelling. It may
contain informal forms or preexisting errors. Changing that text does not
establish a linguistic correction. An output change is not necessarily a
recovery, and a correct classification is not necessarily correct restoration.

Development-only `errors.csv`, `error_examples.csv` and `error_summary.json`
cover successful/missed recovery, ambiguity, clean or other unperturbed
content changes, correct-to-incorrect classification changes in the fixed
model, and exact recovery with an incorrect classification. Counts are
message-condition events; categories can overlap. Zero observations in a
category are reported as zero, not replaced with invented examples.

## Reproduce, inspect, freeze, evaluate

Run from the repository root with Python 3.9+ and the original recorded
scikit-learn 1.6.1. Use the repository requirements; no neural models or new
OCR package is needed. For an isolated environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt scikit-learn==1.6.1
```

The following commands assume the original frozen artifact, its manifest,
freeze record and matching splits are present:

```sh
.venv/bin/python -m backend.ocr_experiment baseline --original-freeze reports/freeze.json
.venv/bin/python -m backend.ocr_experiment train --original-freeze reports/freeze.json
.venv/bin/python -m backend.ocr_experiment evaluate --split dev --original-freeze reports/freeze.json
```

Inspect `reports/ocr_extension/dev/error_summary.json`, `error_examples.csv`,
coverage, correction metrics and classification metrics. If development
inspection warrants a rule revision, update the config and retrain into **new**
artifact/report paths, then inspect again before freezing. For the predefined
configuration in this extension, freeze with:

```sh
.venv/bin/python -m backend.ocr_experiment freeze --original-freeze reports/freeze.json
.venv/bin/python -m backend.ocr_experiment evaluate --split test --original-freeze reports/freeze.json --freeze reports/ocr_extension/freeze.json
```

`--splits`, `--original`, `--config`, `--extension` and `--output` support
alternative extension runs (see each subcommand's `--help`). Evaluation of a
trained extension always uses its embedded configuration. `--original-freeze`
is optional for synthetic fixtures or a newly reproduced baseline; omitting
it does not turn that baseline into the original frozen model.

Training refuses to overwrite artifacts; evaluation refuses a nonempty output
directory. Freeze records bind the artifact, original provenance, code/config,
generator and development-report hashes. Final test requires an unchanged
freeze and writes a completion receipt; a completed freeze cannot be evaluated
again by this entry point.

If the original files are missing, the original-frozen comparison cannot run.
To reproduce a **new** baseline, use the root README's dataset preparation,
review and training commands, outputting to a distinct artifact. Then pass
that artifact/split path to the extension and label its results as reproduced,
not the original frozen comparison. Do not bypass a hash/version mismatch.

## Observed formal results

The formal baseline, C+OCR training, development analysis, freeze and final
follow-up test were actually run using 46,797 training, 10,039 development and
10,040 test messages. The original frozen model is `9439f39e3b9e7f45`;
the extension is `0a5e55ba59107402`, selected LR `C=2`, threshold `0.5`.
All four original-system dev metric tables exactly match the separately run
baseline evaluation. Original artifact and split hashes still validate.

Full-set results on the aggregate synthetic OCR-like **test** condition:

| System | Spam F1 | Ham FPR |
| --- | ---: | ---: |
| Majority | 0.00% | 0.00% |
| A | 97.87% | 0.73% |
| B | 98.78% | 0.60% |
| Original C | 97.83% | 0.78% |
| C+OCR | 97.90% | 0.75% |
| C+OCR without additional OCR stage, fixed model | 97.83% | 0.78% |

Among 8,918 actually corrupted test source spans, original C exactly restores
1,525 (17.10%), while C+OCR restores 3,412 (38.26%). The fixed-model ablation
without the OCR stage restores 1,525. These text gains yield a small
classification improvement, with B still best. The internal-space test
condition slightly worsens F1 with C+OCR (97.66% versus C's 97.67%); this is
reported without adjusting the frozen rules.

On clean test input, original C modifies 112/10,040 messages (1.12%) and C+OCR
modifies 114/10,040 (1.14%). The extra OCR stage changes 2 clean messages. These
are source-text differences, not confirmed spelling corrections or errors.

Development analysis recorded 13,463 successful and 22,309 missed span-recovery
events across the four noisy conditions. There were 12 fixed-model
correct-to-incorrect classification events, 155 exact recoveries with an
incorrect classification, and no observed ambiguity rejections in real dev
inputs. The ambiguity rejection branch is exercised by a synthetic test with
two supported candidates. The extra stage changed 3 clean development
messages. These event counts overlap and must not be read as unique-message
counts. Predefined evidence thresholds were retained after this inspection.

A separate dated verification package now covers 37 quarantined training
records and 200 development original/perturbed pairs, including 100 OCR-subtype
pairs. It records Jonas Chen and 2026-12-08, with human completion based on the
user's explicit confirmation. The reviewer also confirmed agreement with all
existing judgments and item-level reasons. These findings preserve concerns
and uncertainty about names, destinations, commands and incomplete source
messages. This later audit does not change the frozen models, labels, rules or
reported classification metrics. See [the dated review audit](../review.md).

The compact [result summary](ocr-extension-results.json) retains full and
matched aggregate metrics, subtype full metrics, correction denominators,
class/subtype coverage, development category counts and provenance hashes.
Full per-message predictions, edits and compressed audit logs remain under
the ignored `reports/ocr_extension/` tree. Python verification passed all
100 tests; the existing Worker build/validation, 3 Worker tests, 60 API
references, 400 prediction fixtures and 3,736 text comparisons passed.

## Files, validation and limitations

- `backend/ocr_text.py`: opt-in generator, detector/corrector, traced alignment.
- `backend/ocr_config.json`: explicit synthetic inventory and evidence thresholds.
- `backend/ocr_experiment.py`: baseline, train, evaluate and freeze entry points.
- `tests/test_ocr_extension.py`: invariant tests and an end-to-end synthetic
  experiment, including freeze/test and provenance rejection paths.
- `artifacts/ocr_extension/`, `reports/ocr_extension/`: ignored local generated
  artifacts and audits, separate from all original outputs.
- `docs/ocr-extension-results.json`: compact generated formal-result summary,
  when a formal run has actually completed; no source SMS content is included.

```sh
.venv/bin/python -m pytest -q
cd cloudflare-demo
node scripts/build.mjs
node scripts/validate-artifact.mjs
node --test tests/worker.test.mjs
node edge/test-model.mjs
node tests/text-parity.mjs
```

The original hash-covered files (`text.py`, `models.py`, `prepare.py`,
`train.py`, `evaluate.py`) and original fitted artifacts are preserved.
`load_bundle` retains its implementation and version checks; the extension
records its own implementation and generator hashes separately. The original
four-system API response and frozen export remain the defaults. The frontend
and Cloudflare inference now also support the user-requested opt-in release:
select synthetic OCR-like noise (mixed or one of its three subtypes), or enable
the C+OCR comparison on an original edit method. The view includes separate
OCR-stage correction decisions, edited-word recovery, and the fixed-model
ablation. This is text post-correction, not image OCR extraction.

`backend/ocr_demo.py` verifies the extension's original-model, split,
implementation and package provenance before local inference.
`cloudflare-demo/scripts/export-ocr.py` verifies the recorded freeze and exports
the fitted weights and training evidence without retraining or repeating final
test evaluation. The original artifact remains `9439f39e3b9e7f45`; the OCR
artifact is `0a5e55ba59107402`. See the frontend and Cloudflare READMEs for API
fields, export commands and Python-to-Worker parity checks.

This study has a deliberately small error inventory and one-word budget.
Real-word errors, capitalized names, multiple corruptions, many numeric cases,
single-character fragments and two individually known split fragments may
remain uncorrected. A lowercase unseen name cannot be identified perfectly by
these heuristics. Original normalization runs first and can already resolve
or misinterpret digit confusion (its `1 → i` rule is retained), so OCR recovery
is incremental and not guaranteed. Context and frequency safeguards sacrifice
recall. Synthetic performance does not establish general OCR performance,
universal robustness or statistical significance.
