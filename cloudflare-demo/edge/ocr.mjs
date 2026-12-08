/* Port of the frozen synthetic OCR generator and conservative post-corrector. */
import { tokenize, PythonRandom, createTextProcessor } from './text.mjs';

export const OCR_SUBTYPES = Object.freeze(['letter_digit', 'multi_character', 'internal_space']);
const cpLength = text => Array.from(text).length;
const cpSlice = (text, start, end) => Array.from(text).slice(start, end).join('');
const plain = token => token.word && /^[a-z]+$/.test(token.value);
const compare = (a, b) => {
  const left = Array.from(a, c => c.codePointAt(0)), right = Array.from(b, c => c.codePointAt(0));
  for (let i = 0; i < Math.min(left.length, right.length); i++) if (left[i] !== right[i]) return left[i] - right[i];
  return left.length - right.length;
};

export function perturbOCR(text, seed, config, subtype = null) {
  const noise = config.perturbation, rng = new PythonRandom(seed);
  let chosen = subtype;
  if (chosen === null) {
    const total = OCR_SUBTYPES.reduce((sum, type) => sum + noise.subtype_weights[type], 0);
    const draw = rng.random() * total;
    let cumulative = 0;
    chosen = OCR_SUBTYPES.find(type => { cumulative += noise.subtype_weights[type]; return draw < cumulative; });
  }
  if (!OCR_SUBTYPES.includes(chosen)) throw new Error('Unknown OCR subtype.');
  const tokens = tokenize(text), eligible = [];
  for (const [index, token] of tokens.entries()) {
    const word = token.value;
    if (token.protected || !/^[a-zA-Z]+$/.test(word) || word.length < noise.min_word_length) continue;
    const sites = [];
    if (chosen === 'internal_space') {
      for (let i = noise.min_fragment_length; i <= word.length - noise.min_fragment_length; i++) sites.push([i, i, ' ']);
    } else {
      for (const [source, output] of noise.mappings[chosen]) {
        for (let i = 0; i <= word.length - source.length; i++) {
          const part = word.slice(i, i + source.length);
          if (part.toLowerCase() === source) sites.push([i, i + source.length, part === part.toUpperCase() ? output.toUpperCase() : output]);
        }
      }
    }
    if (sites.length) eligible.push([index, sites]);
  }
  let selected = null, operation = null;
  if (eligible.length) {
    const [index, sites] = eligible[rng.randbelow(eligible.length)];
    selected = index;
    operation = sites[rng.randbelow(sites.length)];
  }
  let cursor = 0;
  const edits = [];
  for (const [index, token] of tokens.entries()) {
    const raw = token.value;
    let output = raw;
    if (index === selected) {
      const [start, end, replacement] = operation;
      output = raw.slice(0, start) + replacement + raw.slice(end);
      edits.push({ source_start: token.start, source_end: token.start + cpLength(raw),
        output_start: cursor, output_end: cursor + cpLength(output), original: raw, replacement: output, subtype: chosen,
        operation_source_start: token.start + start, operation_source_end: token.start + end,
        operation_original: raw.slice(start, end), operation_replacement: replacement });
    }
    Object.assign(token, { output, changed: output !== raw, source_end: token.start + cpLength(raw),
      output_start: cursor, output_end: cursor + cpLength(output) });
    cursor += cpLength(output);
  }
  return { text: tokens.map(t => t.output).join(''), tokens, edits, changed: selected !== null, subtype: chosen,
    eligible_word_count: eligible.length, changed_word_count: Number(selected !== null), edit_operation_count: Number(selected !== null) };
}

function projectSpan(start, end, edits) {
  if (edits.some(e => (e.input_start < start && start < e.input_end) || (e.input_start < end && end < e.input_end))) return null;
  const shift = position => position + edits.filter(e => e.input_end <= position)
    .reduce((sum, e) => sum + cpLength(e.output) - (e.input_end - e.input_start), 0);
  return [shift(start), shift(end)];
}

export function createOCRNormalizer(spec) {
  if (spec.evidence_format !== 'indexed_context_deltas_v1') throw new Error('Unsupported OCR evidence format.');
  const vocabulary = new Map(spec.words.flatMap((word, i) => spec.document_frequency[i] ? [[word, spec.document_frequency[i]]] : []));
  const frequency = new Map(spec.words.flatMap((word, i) => spec.token_frequency[i] ? [[word, spec.token_frequency[i]]] : []));
  const wordIndices = new Map(spec.words.map((word, index) => [word, index]));
  const context = new Map();
  let contextKey = 0;
  for (let i = 0; i < spec.context_deltas.length; i += 2) {
    contextKey += spec.context_deltas[i];
    context.set(contextKey, spec.context_deltas[i + 1]);
  }
  const protection = createTextProcessor({ vocabulary: {} });
  const config = spec.config, cfg = config.correction;
  const df = word => vocabulary.get(word) ?? 0;
  const count = word => frequency.get(word) ?? 0;
  const pairCount = (a, b) => {
    const left = wordIndices.get(a), right = wordIndices.get(b);
    return left === undefined || right === undefined ? 0 : context.get(left * spec.words.length + right) ?? 0;
  };
  function support(tokens, start, end, candidate) {
    let value = 0;
    if (start >= 2 && tokens[start - 1].value === ' ' && plain(tokens[start - 2])) value = Math.max(value, pairCount(tokens[start - 2].value, candidate));
    if (end + 2 < tokens.length && tokens[end + 1].value === ' ' && plain(tokens[end + 2])) value = Math.max(value, pairCount(candidate, tokens[end + 2].value));
    return value;
  }
  function candidates(raw) {
    const found = new Set();
    for (const pairs of Object.values(config.perturbation.mappings)) for (const [source, noisy] of pairs) {
      const characters = Array.from(raw);
      for (let i = 0; i <= characters.length - noisy.length; i++) {
        if (characters.slice(i, i + noisy.length).join('') === noisy) found.add(characters.slice(0, i).join('') + source + characters.slice(i + noisy.length).join(''));
      }
    }
    found.delete(raw);
    return Array.from(found).sort(compare);
  }
  function normalize(text) {
    const tokens = tokenize(text), records = [], proposals = [];
    for (const [i, token] of tokens.entries()) {
      if (!token.word) continue;
      const raw = token.value, possible = candidates(raw);
      if (!possible.length) continue;
      let reason = null;
      if (token.protected || protection.protectedWord(raw) || !/^[\x00-\x7f]*$/.test(raw)) reason = 'protected';
      else if (vocabulary.has(raw)) reason = 'known_word';
      const evidence = possible.map(c => ({ text: c, df: df(c), count: count(c), context_df: support(tokens, i, i, c) }));
      const supported = evidence.filter(c => c.df >= cfg.min_df);
      if (reason === null) {
        if (supported.length > 1) reason = 'ambiguous';
        else if (!supported.length) reason = 'insufficient_evidence';
        else if (supported[0].count < cfg.min_frequency_ratio * Math.max(1, count(raw))) reason = 'insufficient_frequency';
        else if (supported[0].context_df < cfg.min_context_df) reason = 'insufficient_context';
        else reason = 'accepted';
      }
      const record = { input_start: token.start, input_end: token.start + cpLength(raw), original: raw,
        output: reason === 'accepted' ? supported[0].text : raw, kind: 'inverse_confusion', candidates: evidence,
        accepted: reason === 'accepted', reason };
      records.push(record);
      if (record.accepted) proposals.push(record);
    }
    for (let i = 0; i < tokens.length - 2; i++) {
      const [left, gap, right] = tokens.slice(i, i + 3);
      if (!left.word || !right.word || gap.value !== ' ') continue;
      const a = left.value, b = right.value, joined = a + b;
      if (Math.min(cpLength(a), cpLength(b)) < cfg.min_fragment_length || !plain(left) || !plain(right) || !vocabulary.has(joined)) continue;
      const contextSupport = support(tokens, i, i + 2, joined);
      let reason;
      if (vocabulary.has(a) && vocabulary.has(b)) reason = 'valid_fragments';
      else if (df(joined) < cfg.min_df) reason = 'insufficient_evidence';
      else if (count(joined) < cfg.min_frequency_ratio * Math.max(1, count(a), count(b))) reason = 'insufficient_frequency';
      else if (contextSupport < cfg.min_context_df) reason = 'insufficient_context';
      else reason = 'accepted';
      const raw = cpSlice(text, left.start, right.start + cpLength(b));
      const record = { input_start: left.start, input_end: right.start + cpLength(b), original: raw,
        output: reason === 'accepted' ? joined : raw, kind: 'fragment_merge', accepted: reason === 'accepted', reason,
        candidates: [{ text: joined, df: df(joined), count: count(joined), context_df: contextSupport }] };
      records.push(record);
      if (record.accepted) proposals.push(record);
    }
    const conflicts = new Set(proposals.filter(a => proposals.some(b => a !== b && a.input_start < b.input_end && b.input_start < a.input_end)));
    for (const record of conflicts) Object.assign(record, { accepted: false, reason: 'ambiguous_overlap', output: record.original });
    const edits = proposals.filter(r => r.accepted).sort((a, b) => a.input_start - b.input_start);
    let output = '', cursor = 0, delta = 0;
    for (const record of edits) {
      output += cpSlice(text, cursor, record.input_start) + record.output;
      Object.assign(record, { output_start: record.input_start + delta, output_end: record.input_start + delta + cpLength(record.output) });
      delta += cpLength(record.output) - (record.input_end - record.input_start);
      cursor = record.input_end;
    }
    output += cpSlice(text, cursor);
    for (const record of records) if (!record.accepted) {
      const span = projectSpan(record.input_start, record.input_end, edits);
      Object.assign(record, { output_start: span?.[0] ?? null, output_end: span?.[1] ?? null });
    }
    return { text: output, records, edits, changed: edits.length > 0 };
  }
  return { normalize };
}

export function createOCRProcessor(data) {
  const base = createTextProcessor(data.normalizer), ocr = createOCRNormalizer(data.ocr);
  function normalizeTrace(text) {
    const normalized = base.normalize(text), edits = [];
    let cursor = 0;
    for (const token of normalized.tokens) {
      if (token.changed) edits.push({ input_start: token.start, input_end: token.start + cpLength(token.value),
        output_start: cursor, output_end: cursor + cpLength(token.output), original: token.value, output: token.output });
      cursor += cpLength(token.output);
    }
    const extra = ocr.normalize(normalized.text);
    return { text: extra.text, base_text: normalized.text, base_records: normalized.records, ocr_records: extra.records,
      stages: [edits, extra.edits], additional_stage_changed: extra.text !== normalized.text };
  }
  function recovery(originalText, variant, trace) {
    if (!variant.changed) return { eligible: false, exact: false, recovered_span: null, outside_span_changed: false };
    const edit = variant.edits[0];
    let span = [edit.output_start, edit.output_end];
    for (const stage of trace.stages) { span = projectSpan(...span, stage); if (span === null) break; }
    const observed = span ? cpSlice(trace.text, ...span) : null;
    return { eligible: true, exact: observed === edit.original, recovered_span: observed,
      outside_span_changed: span === null || cpSlice(trace.text, 0, span[0]) !== cpSlice(originalText, 0, edit.source_start)
        || cpSlice(trace.text, span[1]) !== cpSlice(originalText, edit.source_end), whole_message_exact: trace.text === originalText };
  }
  return { normalizeTrace, recovery, perturb: (text, seed, subtype) => perturbOCR(text, seed, data.config, subtype) };
}
