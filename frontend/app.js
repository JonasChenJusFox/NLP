/* Transformations and models share the Python backend's frozen training vocabulary. */
const examples = {
  spam: 'Congratulations! Claim your free prize now. Call 07700900123 to collect your reward.',
  ham: 'Are you free for coffee tomorrow? Please call me after work.',
  protected: 'Your free trial is ready. Visit https://example.com/free or call +1 212-555-0199. Email hello@example.com.',
  ocr: 'hello corner meeting tomorrow friend'
};
const $ = id => document.getElementById(id);
let pending = null;
const subtypeNames = { letter_digit: 'letter / digit confusion', multi_character: 'multiple-character confusion', internal_space: 'internal space' };

function renderRecords(id, records) {
  $(id).replaceChildren(...(records.length ? records : ['No changes needed.']).map(record => {
    const li = document.createElement('li');
    li.textContent = record;
    return li;
  }));
}

function renderOCR(ocr) {
  const trace = ocr.normalized, characters = Array.from(trace.text), target = $('ocr-text');
  target.replaceChildren();
  let cursor = 0;
  for (const edit of trace.stages[1]) {
    target.append(document.createTextNode(characters.slice(cursor, edit.output_start).join('')));
    const mark = document.createElement('mark');
    mark.className = 'normalized-mark';
    mark.textContent = characters.slice(edit.output_start, edit.output_end).join('');
    target.append(mark);
    cursor = edit.output_end;
  }
  target.append(document.createTextNode(characters.slice(cursor).join('')));
  renderRecords('ocr-records', trace.ocr_records.map(record => {
    const decision = record.accepted ? `${record.original} → ${record.output}` : `Unchanged: ${record.original}`;
    const evidence = record.candidates.map(c => `${c.text} (document frequency ${c.df}, count ${c.count}, context ${c.context_df})`).join('; ');
    return `${decision}. ${record.reason.replaceAll('_', ' ')}. Candidates: ${evidence || 'none'}.`;
  }));
  const extra = trace.stages[1].length;
  const recovery = ocr.recovery;
  let message = `${extra} additional OCR correction${extra === 1 ? '' : 's'}.`;
  if (recovery?.eligible) {
    message += recovery.exact ? ' Edited source word restored exactly.' : ' Edited source word not restored exactly.';
    if (recovery.outside_span_changed) message += ' Text outside that word also changed.';
    if (recovery.whole_message_exact) message += ' Full message matches the original.';
  } else if (recovery) message += ' No word was modified; recovery is not applicable.';
  $('ocr-summary').textContent = message;
}

function renderTokens(id, tokens, normalized = false) {
  const target = $(id);
  target.replaceChildren();
  for (const token of tokens) {
    const node = document.createElement(token.changed ? 'mark' : 'span');
    node.textContent = token.output;
    if (normalized && token.changed) node.className = 'normalized-mark';
    target.append(node);
  }
}

function clearResults() {
  for (const id of ['original-text', 'perturbed-text', 'normalized-text', 'ocr-text']) $(id).textContent = '—';
  $('change-count').textContent = 'No results yet.';
  renderRecords('records', ['No results yet.']);
  renderRecords('ocr-records', ['No results yet.']);
  $('ocr-summary').textContent = 'No OCR results yet.';
  document.querySelectorAll('[data-prediction]').forEach(cell => { cell.textContent = '—'; });
  $('model-status').textContent = 'Apply a change to compare the trained models.';
}

function updateInput() {
  if (pending) pending.abort();
  pending = null;
  $('generate').disabled = false;
  const isOCR = $('method').value === 'ocr_like';
  $('ocr-options').hidden = !isOCR;
  if (isOCR) $('include-ocr').checked = true;
  $('include-ocr').disabled = isOCR;
  document.querySelectorAll('[data-ocr]').forEach(node => { node.hidden = !$('include-ocr').checked; });
  document.querySelector('.text-grid').classList.toggle('with-ocr', $('include-ocr').checked);
  $('count').textContent = `${Array.from($('message').value).length} characters`;
  clearResults();
  $('status').textContent = 'Seed: 42. At most one eligible word changes. URLs, email addresses and numbers are preserved.';
}

async function run() {
  const text = $('message').value;
  if (!text.trim()) {
    clearResults();
    $('status').textContent = 'Enter an English message first.';
    $('message').focus();
    return;
  }
  if (pending) pending.abort();
  const controller = new AbortController();
  pending = controller;
  clearResults();
  $('generate').disabled = true;
  $('status').textContent = 'Running models…';
  try {
    const request = { text, method: $('method').value, seed: 42, include_ocr: $('include-ocr').checked };
    if (request.method === 'ocr_like' && $('ocr-subtype').value) request.subtype = $('ocr-subtype').value;
    const response = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
      signal: controller.signal
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(typeof error.detail === 'string' ? error.detail : 'The service could not process this message.');
    }
    const result = await response.json();
    if (pending !== controller) return;
    $('original-text').textContent = result.original_text;
    renderTokens('perturbed-text', result.modified.tokens);
    renderTokens('normalized-text', result.normalized.tokens, true);
    const restored = result.normalized.tokens.filter(token => token.changed).length;
    $('change-count').textContent = `${result.modified.changed_word_count} word modified; ${restored} words normalized.`;
    $('status').textContent = result.modified.changed
      ? 'Modified one word. Seed: 42.'
      : 'No eligible English words for this change. Text unchanged.';
    if (result.modified.subtype) $('status').textContent += ` OCR subtype: ${subtypeNames[result.modified.subtype]}.`;
    const records = result.normalized.records.map(record => {
      if (record.reason === 'vocabulary_match') return `${record.original} → ${record.output} (training vocabulary)`;
      if (record.reason === 'protected') return `Protected, unchanged: ${record.original}`;
      if (record.reason === 'ambiguous') return `Ambiguous, unchanged: ${record.original} (${record.candidates.join(', ')})`;
      return `No vocabulary match, unchanged: ${record.original}`;
    });
    renderRecords('records', records);
    if (result.ocr) renderOCR(result.ocr);
    for (const [system, predictions] of Object.entries(result.predictions)) {
      for (const version of ['original', 'modified']) {
        const prediction = predictions[version];
        $(`${system}-${version}`).textContent = `${prediction.label} (spam score: ${prediction.score.toFixed(3)})`;
      }
    }
    $('model-status').textContent = `Model version: ${result.model_id}.${result.ocr ? ` OCR version: ${result.ocr.model_id}.` : ''} Scores are estimated spam probabilities; each model uses its development-selected threshold.`;
  } catch (error) {
    if (error.name !== 'AbortError' && pending === controller) {
      clearResults();
      $('status').textContent = error instanceof TypeError
        ? 'Cannot reach the prediction service. Check your connection and try again.'
        : error.message;
    }
  } finally {
    if (pending === controller) {
      pending = null;
      $('generate').disabled = false;
    }
  }
}

document.querySelectorAll('[data-example]').forEach(button => button.addEventListener('click', () => {
  $('message').value = examples[button.dataset.example];
  if (button.dataset.example === 'ocr') {
    $('method').value = 'ocr_like';
    $('ocr-subtype').value = 'multi_character';
  }
  updateInput();
}));
$('message').addEventListener('input', updateInput);
$('method').addEventListener('change', updateInput);
$('ocr-subtype').addEventListener('change', updateInput);
$('include-ocr').addEventListener('change', updateInput);
$('generate').addEventListener('click', run);
$('reset').addEventListener('click', () => {
  $('message').value = examples.spam;
  $('method').value = 'substitution';
  $('ocr-subtype').value = '';
  $('include-ocr').checked = false;
  updateInput();
});
$('message').value = examples.spam;
updateInput();
