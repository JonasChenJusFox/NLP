# TA revision: reproduction and evidence

The revision preserves the original fitted experiment and adds a separate
C-60k comparison, paired uncertainty analysis, and recovery diagnostics.
The supplemental evaluation reuses the previously evaluated project test set.

## Evidence shipped in Git

- [`revision-results.json`](revision-results.json): complete aggregate metrics,
  paired confidence intervals, recovery/classification tables, configuration,
  validation results and source fingerprints from the executed revision.
- [`../report.md`](../report.md): readable update and results report.
- [`../paper.md`](../paper.md): evidence-bound prompt for manuscript revision.
- [`ocr-extension.md`](ocr-extension.md) and
  [`ocr-extension-results.json`](ocr-extension-results.json): the original
  OCR follow-up methods, aggregate results and provenance (Appendix C).
- [`../data/reviews/label_review.json`](../data/reviews/label_review.json):
  the quarantine decision record with dated human confirmation. Its original
  frozen version is bound to the pinned Git commit in `supersedes`.
- [`../data/reviews/human_review_addendum.json`](../data/reviews/human_review_addendum.json):
  the dated 37-record verification addendum, with user-confirmed human completion.
- [`../review.md`](../review.md) and
  [`../data/reviews/perturbation_review_20261208.json`](../data/reviews/perturbation_review_20261208.json):
  the scope, check criteria, and findings for the 37 quarantined records and
  200 original/perturbed development pairs, reviewed by Jonas Chen on 2026-12-08.

This document replaces the paper's long Appendix B. Cite a fixed commit permalink
after the revision is committed; no new commit or publication is implied here.

## Matching local frozen inputs

Raw/processed data, fitted models, full predictions and reports are excluded by
`.gitignore`. A clean checkout contains aggregate evidence and code, not these
large local artifacts. Reproducing this exact supplemental run requires:

```text
data/processed/splits.csv
artifacts/models.joblib
artifacts/models.json
reports/freeze.json
reports/{dev,test}/metrics.csv
reports/dev/normalization_harm_review.csv
reports/ocr_extension/test/{metrics.csv,predictions.csv,correction_metrics.csv}
reports/ocr_extension/test/normalization_audit.jsonl.gz
```

Use matching frozen inputs obtained from the project owner, or independently
reproduce the original study and retain a separate freeze for that reproduction.
Do not substitute a newly trained model while calling it the recorded original.
The original pin, cleaning, train-only review, selection protocol and source
fingerprints remain documented in the original study and OCR documentation.

The recorded environment is Python 3.9.6, scikit-learn 1.6.1, NumPy 2.0.2,
pandas 2.3.3 and joblib 1.5.3. The matching original model ID is
`9439f39e3b9e7f45`; the reviewed split SHA-256 is
`cdbcdc3dcd5413614bca6396ffd8d78ad48e6380a268d1d283cb5355e912b8fc`.

## Controlled comparison

Choose new output directories for every reproduction. The commands below use
`revision_reproduction`; they refuse to overwrite an existing run.

```sh
python -m backend.fair_comparison prepare \
  --output reports/revision_reproduction \
  --artifacts artifacts/revision_reproduction
python -m backend.fair_comparison train --output reports/revision_reproduction
# Inspect fair/dev, candidate search and selected parameters before freezing.
python -m backend.fair_comparison freeze --output reports/revision_reproduction
python -m backend.fair_comparison test --output reports/revision_reproduction
```

Preparation restores the original dev/test predictions and requires agreement
with all historical confusion counts and metrics. Training fits exactly three
new C candidates with word feature cap 60,000 and LR C in `[0.5, 1, 2]`. Only dev
scores select the original threshold-grid policy and the common-0.5 policy.
Original B's saved dev search selects the same LR C at threshold 0.5, allowing
the baseline to reuse its fitted model. The LR-C=2.0/common-0.5 diagnostic uses
an already fitted candidate. Actual fitted dimensions are recorded.

`C60_selected`, `C60_t05` and `C60_lr2_t05` are protocol aliases. If they select
the same fitted model and threshold, they are identical predictions, not
independent replications. Matching feature caps controls the cap, not all
aspects of effective capacity or computational cost.

## Paired uncertainty and recovery analysis

```sh
python -m backend.bootstrap \
  --predictions reports/revision_reproduction/restored_original/test/predictions.csv \
  --output reports/revision_reproduction/analysis/original --unit both --resamples 10000
python -m backend.bootstrap \
  --predictions reports/revision_reproduction/fair/test/predictions.csv \
  --output reports/revision_reproduction/analysis/fair --unit both --resamples 10000 \
  --contrasts configs/revision/fair_contrasts.json
python -m backend.bootstrap \
  --predictions reports/ocr_extension/test/predictions.csv \
  --output reports/revision_reproduction/analysis/ocr --unit both --resamples 10000
python -m backend.recovery_analysis \
  --predictions reports/ocr_extension/test/predictions.csv \
  --audit reports/ocr_extension/test/normalization_audit.jsonl.gz \
  --output reports/revision_reproduction/analysis/recovery --resamples 10000 \
  --original-harm reports/dev/normalization_harm_review.csv
```

The primary bootstrap samples complete related-message groups; message sampling
is a sensitivity analysis. All systems and text versions share each draw.
The full held-out inventory is sampled before each condition's fixed changed-ID
mask is applied. Rates are recomputed from aggregated counts. Outputs use raw
rates; percentage and percentage-point presentation multiplies them by 100.
Confidence intervals are pointwise 95% percentile intervals, conditional on the
fitted models, frozen split and synthetic perturbations. They do not estimate
training-seed, split or real-OCR distribution uncertainty. An interval containing
zero does not establish equivalence.

Recovery events distinguish exact span restoration, modifications outside the
span, and fixed-model correct/wrong transitions. C versus C+OCR is a separately
trained system comparison; C+OCR versus the same model skipping its additional OCR stage
isolates that inference-time stage. The original 38 harmful events from 18 dev
messages remain development diagnostics.

## Reports, workbook and verification

```sh
python -m pytest -q
python -m backend.report --revision-root reports/revision_reproduction
python -m pip install -r requirements-report.txt
python -m backend.workbook_report --source docs/revision-results.json \
  --output NLP_Revision_Report_Reproduction.xlsx
```

`backend.report` reads completed evidence to generate `report.md`, `paper.md` and
`docs/revision-results.json`; it performs no fitting or parameter selection.
Per-analysis manifests bind input files, statistical settings, code hashes and
output hashes. The recorded run additionally verifies protected original files
against its `protected-inputs.json` captured before the revision.

The Excel report is a presentation of these same machine-readable results.
Bootstrap intervals are imported analysis outputs; F1/FPR, rate conversions and
displayed deltas are auditable workbook calculations. Human completion in the
dated review records is based on the user's explicit confirmation. The reviewer
also confirmed agreement with all 237 existing judgments and item-level reasons.
Human confirmation, record mappings and source checksums are stored in
[`../data/reviews/review_provenance_20261208.json`](../data/reviews/review_provenance_20261208.json).
Unavailable recipient context does not become verified label ground truth.

AI assistance included organizing and summarizing statistical data and drafting
the data report. Numerical results were generated by reproducible analysis
scripts from saved experiment outputs. Jonas Chen reviewed the 37 quarantined
records and 200 original/perturbed development pairs on 2026-12-08 and confirmed
agreement with the recorded judgments and item-level reasons.

Complete review judgments and reasons are consolidated in the local
`reports/review_20261208/review_records.json`. The fixed sample and its sampling
manifest are retained; superseded annotation inputs and duplicate sample slices
are removed. Original quarantine decision metadata is verifiable in Git commit
`9edc7bef7f7a36326c85be51344f864231cda06d`; current decision metadata records the
confirmed human review. The protection check distinguishes 18 unchanged
workspace files from two original review records checked against Git history.
Frozen experiment logs remain the historical record of the executed run.
Historical verification requires a Git checkout containing that commit as an
ancestor of `HEAD`. A ZIP download or a shallow checkout missing the commit
cannot perform this verification until the required history is available.

The workbook tool accepts an optional `--reference /path/to/previous-report.xlsx`
to retain the original 12 selected demonstration cases, their editable case
explorer, and the existing coverage table. These examples are not new OCR
observations or an unbiased evaluation sample. The reference is read-only.
The delivered workbook uses the owner's previous
`SMS_Spam_Robustness_OCR_Report.xlsx`; its fingerprint is in the Sources sheet.
XlsxWriter 3.2.9 was explicitly authorized for this run because the prescribed
artifact-tool runtime was unavailable. The optional report dependency is kept
separate from the frozen model environment requirements.
