# SMS Spam Robustness — Cloudflare Deployment

Live demo: https://nlpsms.cc

This directory deploys the SMS demonstration directly to Cloudflare Workers
through Wrangler. The page and prediction API share one origin and are publicly
accessible without ChatGPT authentication. Predictions run entirely in the
Worker; no Python server, external prediction service, database or runtime
secret is required. The application processes submitted messages in memory.

## Frozen Models

`edge/model-data.json` contains parameters exported from the parent project's
fitted `artifacts/models.joblib`, model ID `9439f39e3b9e7f45`. The export preserves
the existing parameters and does not retrain or select thresholds.

| System | Representation | Classifier | Spam threshold |
| --- | --- | --- | ---: |
| Majority | Majority-class baseline | Always predicts ham | 0.5 |
| A | Word TF-IDF, 1–2 grams | Logistic Regression | 0.5 |
| B | Character TF-IDF, 3–5 grams | Logistic Regression | 0.4 |
| C | Conservative normalization, then word TF-IDF | Logistic Regression | 0.5 |
| C+OCR (opt-in) | Normalization, OCR post-correction, word TF-IDF | Logistic Regression | 0.5 |
| C+OCR without additional OCR stage | Same fitted C+OCR model; base normalization only | Logistic Regression | 0.5 |

`edge/ocr-data.json` separately exports the frozen follow-up artifact, model ID
`0a5e55ba59107402`. `edge/ocr-export-manifest.json` records its freeze, weights
and provenance hashes. No retraining or threshold selection occurs during export.
The original export and model ID are preserved. OCR is opt-in; the default
request still returns the original four predictions.

`edge/model.mjs` implements TF-IDF and classification from the exported weights.
`edge/text.mjs` preserves protected content, the one-word edit budget, seeded
changes and normalization logs. `edge/unicode.mjs` pins the experiment's Python
Unicode 13 behavior. Normalization evidence comes only from training text.
`edge/model-export-manifest.json` records source and exported-parameter hashes.

## Build and Validate

Run these commands from this directory using Node.js with built-in
`fetch`, `Request` and `Response` support. The build needs no npm dependencies.

```sh
node scripts/build.mjs
node scripts/validate-artifact.mjs
node --test tests/worker.test.mjs
node --test tests/ocr-parity.test.mjs
node edge/test-model.mjs
node tests/text-parity.mjs
```

The build produces the self-contained Worker at `dist/server/index.js` and
`dist/build-manifest.json`, which records model and Worker hashes. Fixed weights
initialize during Worker startup. Test fixtures and Python packages are not
included in the deployed Worker. `dist/` and `.wrangler/` are disposable local
build/cache directories; run the build before artifact or API checks.

The retained regression fixtures cover 60 synthetic API responses, 400 model
predictions and 3,736 text comparisons, including Unicode and protected content.
An additional 268 synthetic OCR API responses and 24 correction-stage cases
check seeded subtype selection, Unicode offsets, correction decisions, recovery
and both C+OCR prediction paths against Python, with score tolerance `1e-10`.
`tests/text-fixtures.json` is intentionally larger because it preserves the
reference cases required by the text-parity test. These Node checks run without
Python or downloaded experiment reports.

The `scripts/export_model.py`, `export-unicode.py`, `export-api-fixtures.py` and
`export-text-fixtures.py` scripts regenerate model parameters or references when
the parent project's Python dependencies and frozen artifacts are available.
They are development tools, not runtime dependencies.

Regenerate the OCR export and synthetic fixtures using the parent environment:

```sh
../.venv/bin/python scripts/export-ocr.py
```

This verifies the original provenance and OCR freeze without repeating test-set
evaluation. OCR evidence uses a shared word dictionary and lossless deltas of
sorted context-pair indices. The build also shares byte-identical feature lists
and base-normalizer data. All counts and Float64 weights are retained, keeping
the self-contained Worker within Cloudflare's compressed deployment budget.

## Routes

- `/`: input, original and OCR edit methods, normalization logs and before/after predictions.
- `POST /api/analyze`: accepts a non-empty message of at most 2,000 Unicode
  characters, an edit method and an unsigned 32-bit integer seed; uses the same
  response schema as the Python API.
- `GET /api/health`: original and OCR readiness and frozen model IDs.

Use `method: "ocr_like"` and optional `subtype: "letter_digit"`,
`"multi_character"` or `"internal_space"`. Omit subtype for seeded mixed
selection. OCR noise automatically includes the follow-up; `include_ocr: true`
also adds it to original edit methods. The response adds a two-stage correction
trace, edited-word recovery, and C+OCR / fixed-model ablation predictions.
The demo uses synthetic text errors, not image extraction or real OCR output.

Spam scores estimate the spam class probability. They are not per-message
accuracy; evaluation metrics require labelled data.

## Deploy

Authenticate to your own Cloudflare account, then deploy:

```sh
npx --yes wrangler@4.166.0 login
npm run deploy:cloudflare
```

`wrangler.jsonc` builds the Worker, binds `nlpsms.cc` and retains the existing
`workers.dev` alias. Credentials stay in Wrangler's authentication store outside
this project. Existing valid authentication can be reused.

To check the published page, assets, health endpoint, reference predictions and
input boundaries without sending authentication headers or cookies:

```sh
node tests/online-smoke.mjs https://nlpsms.cc
```
