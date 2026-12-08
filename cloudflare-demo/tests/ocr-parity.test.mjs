import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import worker from '../dist/server/index.js';
import { createOCRNormalizer } from '../edge/ocr.mjs';
import { createWorker } from '../worker/index.js';

const fixtures = JSON.parse(await readFile(new URL('./ocr-fixtures.json', import.meta.url), 'utf8'));

test('OCR correction gates, records and Unicode spans reproduce Python', () => {
  for (const stage of fixtures.stages) {
    const normalizer = createOCRNormalizer(stage.spec);
    for (const fixture of stage.cases) assert.deepEqual(normalizer.normalize(fixture.text), fixture.expected, fixture.text);
  }
});

test('frozen OCR API reproduces seeded edits, both stages, recovery and six-model predictions', async () => {
  let maxError = 0;
  for (const [index, fixture] of fixtures.requests.entries()) {
    const response = await worker.fetch(new Request('https://demo.example/api/analyze', {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(fixture.request)
    }));
    assert.equal(response.status, 200, `fixture ${index}`);
    const actual = await response.json();
    assert.equal(actual.ocr.model_id, fixtures.model_id);
    assert.equal(actual.predictions['C+OCR'].threshold, actual.predictions['C+OCR_without_ocr'].threshold);
    for (const [system, predictions] of Object.entries(fixture.expected.predictions)) for (const condition of ['original', 'modified']) {
      const expected = predictions[condition].score;
      const error = Math.abs(actual.predictions[system][condition].score - expected);
      maxError = Math.max(maxError, error);
      assert.ok(error <= 1e-10, `fixture ${index} ${system} ${condition}: ${error}`);
      actual.predictions[system][condition].score = expected;
    }
    assert.deepEqual(actual, fixture.expected, `fixture ${index}`);
  }
  console.log(JSON.stringify({ ocr_api_reference_cases: fixtures.requests.length, max_score_error: maxError }));
});

test('missing optional OCR export leaves original inference available and returns 503 for OCR', async () => {
  const data = JSON.parse(await readFile(new URL('../edge/model-data.json', import.meta.url), 'utf8'));
  const originalOnly = createWorker(() => data, {});
  for (const [payload, expected] of [[{text:'claim free prize'}, 200], [{text:'claim free prize',include_ocr:true}, 503],
    [{text:'claim free prize',method:'ocr_like'}, 503]]) {
    const response = await originalOnly.fetch(new Request('https://demo.example/api/analyze', {method:'POST',body:JSON.stringify(payload)}));
    assert.equal(response.status, expected);
  }
});
