// Unit tests for assets/sy-dera-assessment.js (run with: node --test Frontend/SY-Dera/tests)
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

const A = require(path.join(__dirname, '..', 'assets', 'sy-dera-assessment.js'));

const ID = '6650f0c2a1b2c3d4e5f60718';

function memoryStorage() {
  const m = new Map();
  return {
    getItem: k => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => m.set(k, String(v)),
    removeItem: k => m.delete(k),
    clear: () => m.clear()
  };
}

function jsonResponse(status, body) {
  return { ok: status >= 200 && status < 300, status, json: async () => body };
}

function setup({ token = 'tok-123', fetchImpl } = {}) {
  globalThis.SYDeraAccount = { getApiBase: () => 'http://api.test', getToken: () => token };
  globalThis.sessionStorage = memoryStorage();
  globalThis.localStorage = memoryStorage();
  const calls = [];
  globalThis.fetch = async (url, opts) => {
    calls.push({ url, opts });
    return fetchImpl ? fetchImpl(url, opts) : jsonResponse(200, {});
  };
  return calls;
}

const mockAssessment = {
  id: ID,
  user_id: 'u1',
  created_at: '2026-12-02T10:00:00Z',
  body_site: 'Left Arm',
  symptoms: ['Itching', 'Dryness'],
  triggers: ['Weather'],
  notes: 'windy day',
  image_filename: 'abc.jpg',
  image_url: '/uploads/abc.jpg',
  ai_result: {
    is_mock: true,
    disclaimer: 'MOCK RESULT - NOT A CLINICAL OR MEDICAL DIAGNOSIS.',
    overall_severity: 'moderate',
    confidence_score: 0.74,
    indicators: [{ name: 'Redness', description: 'x', score_percentage: 68, level_label: 'Moderate' }],
    observations: 'Illustrative mock observation.',
    suggested_general_guidance: ['Moisturise'],
    prediction_label: null,
    model_raw_output: null
  }
};

/* ---------------- formatting and normalisation ---------------- */

test('escapeHTML escapes markup', () => {
  assert.equal(A.escapeHTML('<img src=x onerror="a">&\''), '&lt;img src=x onerror=&quot;a&quot;&gt;&amp;&#39;');
  assert.equal(A.escapeHTML(null), '');
});

test('severityLabel never invents a severity', () => {
  assert.equal(A.severityLabel('moderate'), 'Moderate');
  assert.equal(A.severityLabel('SEVERE'), 'Severe');
  for (const v of [null, undefined, '', 'critical', 3]) assert.equal(A.severityLabel(v), 'Not graded');
});

test('normalizeAssessment maps a mock response', () => {
  const a = A.normalizeAssessment(mockAssessment);
  assert.equal(a.id, ID);
  assert.equal(a.bodySite, 'Left Arm');
  assert.equal(a.severity, 'moderate');
  assert.equal(a.isMock, true);
  assert.equal(a.confidence, 0.74);
  assert.deepEqual(a.indicators, [{ name: 'Redness', description: 'x', score: 68, level: 'Moderate' }]);
  assert.deepEqual(a.guidance, ['Moisturise']);
  assert.equal(a.predictionLabel, null);
  assert.equal(a.modelRawOutput, null);
});

test('normalizeAssessment handles null and missing AI fields safely', () => {
  const a = A.normalizeAssessment({
    id: ID,
    created_at: null,
    symptoms: null,
    triggers: undefined,
    ai_result: { overall_severity: null, confidence_score: null, indicators: null, suggested_general_guidance: 'x', is_mock: false }
  });
  assert.equal(a.severity, null);
  assert.equal(a.confidence, null);
  assert.deepEqual(a.indicators, []);
  assert.deepEqual(a.guidance, []);
  assert.deepEqual(a.symptoms, []);
  assert.equal(a.isMock, false);
  assert.equal(a.bodySite, 'Unspecified');
  assert.equal(A.normalizeAssessment({ id: ID }).severity, null);
  assert.equal(A.normalizeAssessment(null), null);
});

test('indicator scores are clamped and invalid indicators dropped', () => {
  const a = A.normalizeAssessment({ ai_result: { indicators: [
    { name: 'A', score_percentage: 140 }, { name: 'B', score_percentage: 'x' }, { description: 'no name' }, null
  ] } });
  assert.deepEqual(a.indicators.map(i => [i.name, i.score]), [['A', 100], ['B', null]]);
});

test('classifier fields are passed through when present', () => {
  const a = A.normalizeAssessment({ id: ID, ai_result: {
    is_mock: false, prediction_label: 'not_indicated', model_raw_output: 0.81,
    model_output_semantics: 'sigmoid P(non_eczema)', decision_threshold: 0.6
  } });
  assert.equal(A.predictionLabelText(a.predictionLabel), 'Model training class not indicated');
  assert.equal(a.modelRawOutput, 0.81);
  assert.equal(a.decisionThreshold, 0.6);
  assert.equal(A.predictionLabelText(null), null);
});

test('resolveImageUrl builds absolute URLs against the API base', () => {
  setup();
  assert.equal(A.resolveImageUrl('/uploads/a.jpg'), 'http://api.test/uploads/a.jpg');
  assert.equal(A.resolveImageUrl('uploads/a.jpg', 'http://x/'), 'http://x/uploads/a.jpg');
  assert.equal(A.resolveImageUrl('https://cdn/a.jpg'), 'https://cdn/a.jpg');
  assert.equal(A.resolveImageUrl(''), '');
});

/* ---------------- ids and navigation ---------------- */

test('assessment ids are read from the query string and validated', () => {
  setup();
  assert.equal(A.getIdFromSearch('?id=' + ID), ID);
  assert.equal(A.getIdFromSearch('?id=../../etc'), null);
  assert.equal(A.getIdFromSearch(''), null);
  assert.equal(A.pageUrl('10_analysis_results', ID), '../10_analysis_results/code.html?id=' + ID);
  assert.equal(A.pageUrl('10_analysis_results', 'bad'), '../10_analysis_results/code.html');
});

test('resolveAssessmentId falls back to the latest cached assessment', () => {
  setup();
  assert.equal(A.resolveAssessmentId(''), null);
  A.rememberLatest(mockAssessment);
  assert.equal(A.resolveAssessmentId(''), ID);
  const other = '0123456789abcdef01234567';
  assert.equal(A.resolveAssessmentId('?id=' + other), other);
  assert.equal(A.getCachedLatest(ID).body_site, 'Left Arm');
  assert.equal(A.getCachedLatest(other), null);
});

test('body map areas are read from localStorage safely', () => {
  setup();
  assert.deepEqual(A.getBodyMapAreas(), []);
  localStorage.setItem('sydera_body_map_v1', JSON.stringify(['Left Arm', 'Neck']));
  assert.deepEqual(A.getBodyMapAreas(), ['Left Arm', 'Neck']);
  localStorage.setItem('sydera_body_map_v1', '{broken');
  assert.deepEqual(A.getBodyMapAreas(), []);
});

/* ---------------- API calls ---------------- */

test('buildAnalyzeFormData sends every field as multipart form data', async () => {
  const file = new File([new Uint8Array([1, 2, 3])], 'scan.jpg', { type: 'image/jpeg' });
  const form = A.buildAnalyzeFormData(file, {
    bodySite: 'Left Arm', symptoms: ['Itching', ' '], triggers: ['Weather'], notes: '  note  '
  });
  assert.equal(form.get('file').name, 'scan.jpg');
  assert.equal(form.get('body_site'), 'Left Arm');
  assert.equal(form.get('symptoms'), '["Itching"]');
  assert.equal(form.get('triggers'), '["Weather"]');
  assert.equal(form.get('notes'), 'note');
  const empty = A.buildAnalyzeFormData(file, {});
  assert.equal(empty.get('body_site'), 'Unspecified');
  assert.equal(empty.get('notes'), null);
});

test('submitAssessment POSTs to the analyze endpoint with the bearer token', async () => {
  const calls = setup({ fetchImpl: () => jsonResponse(201, mockAssessment) });
  const file = new File([new Uint8Array([1])], 'scan.jpg', { type: 'image/jpeg' });
  const res = await A.submitAssessment(file, { bodySite: 'Neck', symptoms: [], triggers: [] });
  assert.equal(res.ok, true);
  assert.equal(res.status, 201);
  assert.equal(calls[0].url, 'http://api.test/api/v1/assessments/analyze');
  assert.equal(calls[0].opts.method, 'POST');
  assert.equal(calls[0].opts.headers.Authorization, 'Bearer tok-123');
  assert.ok(calls[0].opts.body instanceof FormData);
  assert.equal(calls[0].opts.headers['Content-Type'], undefined, 'browser must set the multipart boundary');
});

test('API errors are turned into readable messages', async () => {
  setup({ fetchImpl: () => jsonResponse(400, { detail: 'Invalid file type' }) });
  const file = new File([new Uint8Array([1])], 'x.pdf', { type: 'application/pdf' });
  const res = await A.submitAssessment(file, {});
  assert.equal(res.ok, false);
  assert.equal(res.error, 'Invalid file type');
  assert.match(A.describeApiError(422, { detail: [{ msg: 'field required' }] }), /field required/);
  assert.match(A.describeApiError(401, null), /sign in/);
  assert.match(A.describeApiError(503, null), /unavailable/);
});

test('network failures are reported without throwing', async () => {
  setup({ fetchImpl: () => { throw new TypeError('Failed to fetch'); } });
  const res = await A.fetchAssessment(ID);
  assert.equal(res.ok, false);
  assert.equal(res.status, 0);
  assert.match(res.error, /Could not reach/);
});

test('fetchAssessment rejects invalid ids without calling the API', async () => {
  const calls = setup();
  const res = await A.fetchAssessment('not-an-id');
  assert.equal(res.ok, false);
  assert.equal(calls.length, 0);
});

test('loadAssessment returns the API record and caches it', async () => {
  const calls = setup({ fetchImpl: () => jsonResponse(200, mockAssessment) });
  const res = await A.loadAssessment(ID);
  assert.equal(calls[0].url, 'http://api.test/api/v1/assessments/' + ID);
  assert.equal(res.assessment.severity, 'moderate');
  assert.equal(res.fromCache, false);
  assert.equal(A.getCachedLatest(ID).id, ID);
});

test('loadAssessment uses the cached copy only when offline', async () => {
  setup({ fetchImpl: () => { throw new Error('offline'); } });
  A.rememberLatest(mockAssessment);
  const offline = await A.loadAssessment(ID);
  assert.equal(offline.fromCache, true);
  assert.equal(offline.assessment.id, ID);

  setup({ fetchImpl: () => jsonResponse(404, { detail: 'Assessment record not found.' }) });
  A.rememberLatest(mockAssessment);
  const missing = await A.loadAssessment(ID);
  assert.equal(missing.assessment, null);
  assert.equal(missing.status, 404);
  assert.equal(missing.error, 'Assessment record not found.');
});

/* ---------------- experimental preview ---------------- */

test('experimental status is false unless the backend says enabled', async () => {
  setup({ fetchImpl: () => jsonResponse(200, { enabled: false }) });
  assert.equal(await A.fetchExperimentalStatus(), false);
  setup({ fetchImpl: () => { throw new Error('down'); } });
  assert.equal(await A.fetchExperimentalStatus(), false);
  const calls = setup({ fetchImpl: () => jsonResponse(200, { enabled: true }) });
  assert.equal(await A.fetchExperimentalStatus(), true);
  assert.equal(calls[0].url, 'http://api.test/api/v1/experimental/status');
  assert.equal(calls[0].opts.headers.Authorization, undefined);
});

test('experimental preview posts the image and normalises the response', async () => {
  const body = {
    experimental: true, clinically_validated: false, saved: false,
    warning: 'Experimental result. Not clinically validated. Not a medical diagnosis.',
    model_name: 'weighted_mobilenetv2_best', raw_output: 0.43217, raw_output_semantics: 'sigmoid P(non_eczema)',
    decision_rule: 'raw_output < threshold', provisional_threshold: 0.6, threshold_status: 'candidate',
    provisional_training_class_indication: 'eczema_training_class_indicated',
    preprocessing_id: 'mobilenet_v2|tensorflow-bilinear|stretch|224x224|exif=0', preprocessing_status: 'candidate_x',
    limitations: ['Not a diagnosis.']
  };
  const calls = setup({ fetchImpl: () => jsonResponse(200, body) });
  const file = new File([new Uint8Array([1])], 'skin.jpg', { type: 'image/jpeg' });
  const res = await A.submitExperimentalPreview(file);
  assert.equal(calls[0].url, 'http://api.test/api/v1/experimental/model-preview');
  assert.equal(calls[0].opts.headers.Authorization, 'Bearer tok-123');
  const r = A.normalizeExperimentalResult(res.data);
  assert.equal(r.rawOutputText, '0.4322');
  assert.match(r.indicationText, /training 'Eczema \(EC\)' class/);
  assert.equal(r.warning, 'Experimental result. Not clinically validated. Not a medical diagnosis.');
  assert.deepEqual(r.limitations, ['Not a diagnosis.']);
});

test('non-experimental or malformed preview payloads are rejected', () => {
  assert.equal(A.normalizeExperimentalResult({ raw_output: 0.5 }), null);
  assert.equal(A.normalizeExperimentalResult({ experimental: true, raw_output: 'x' }), null);
  assert.equal(A.normalizeExperimentalResult(null), null);
});

/* ---------------- image-quality check ---------------- */

test('quality status is false unless the backend enables it', async () => {
  setup({ fetchImpl: () => jsonResponse(200, { enabled: false }) });
  assert.equal(await A.fetchQualityStatus(), false);
  setup({ fetchImpl: () => { throw new Error('down'); } });
  assert.equal(await A.fetchQualityStatus(), false);
  const calls = setup({ fetchImpl: () => jsonResponse(200, { enabled: true }) });
  assert.equal(await A.fetchQualityStatus(), true);
  assert.equal(calls[0].url, 'http://api.test/api/v1/image-quality/status');
});

test('checkImageQuality posts the image with the bearer token', async () => {
  const calls = setup({ fetchImpl: () => jsonResponse(200, { status: 'ACCEPTABLE' }) });
  const file = new File([new Uint8Array([1])], 'skin.jpg', { type: 'image/jpeg' });
  const res = await A.checkImageQuality(file);
  assert.equal(res.ok, true);
  assert.equal(calls[0].url, 'http://api.test/api/v1/image-quality/check');
  assert.equal(calls[0].opts.method, 'POST');
  assert.equal(calls[0].opts.headers.Authorization, 'Bearer tok-123');
  assert.ok(calls[0].opts.body instanceof FormData);
});

test('accepted quality result uses the required message', () => {
  const q = A.normalizeQualityResult({ status: 'ACCEPTABLE', acceptable: true, method: 'cnn' });
  assert.equal(q.accepted, true);
  assert.equal(q.message, 'Image quality looks good. You can continue with your skin assessment.');
  assert.equal(q.issue, null);
  assert.equal(A.QUALITY_CHECKING_MESSAGE, 'Checking image quality...');
});

test('rejected quality results show the detected issue and the required guidance', () => {
  const expected = {
    blurry: 'Please hold your phone steady and retake the photo.',
    underexposed: 'Please capture the image in better lighting.',
    poor_lighting: 'Please capture the image in better lighting.',
    overexposed: 'Avoid direct flash or excessive brightness.',
    low_resolution: 'Please upload a higher-resolution image.',
    obstructed: 'Make sure the skin area is clearly visible.'
  };
  for (const [issue, guidance] of Object.entries(expected)) {
    const q = A.normalizeQualityResult({ status: 'REJECTED', issue });  // server text missing -> client fallback
    assert.equal(q.accepted, false);
    assert.equal(q.issue, issue);
    assert.equal(q.guidance, guidance);
    assert.ok(q.issueLabel);
  }
  const server = A.normalizeQualityResult({ status: 'REJECTED', issue: 'blurry', issue_label: 'Blurry image', guidance: 'Server text' });
  assert.equal(server.guidance, 'Server text');
  assert.equal(A.normalizeQualityResult({ status: 'MAYBE' }), null);
  assert.equal(A.normalizeQualityResult(null), null);
});

test('analyze 422 quality rejections are recognised and described', () => {
  const payload = { detail: { code: 'image_quality_rejected', message: 'Blurry image. Please hold your phone steady and retake the photo.',
    image_quality: { status: 'REJECTED', issue: 'blurry', issue_label: 'Blurry image', guidance: 'Please hold your phone steady and retake the photo.' } } };
  const q = A.getQualityRejection(payload);
  assert.equal(q.issue, 'blurry');
  assert.match(A.describeApiError(422, payload), /Blurry image/);
  assert.equal(A.getQualityRejection({ detail: 'other error' }), null);
  assert.equal(A.getQualityRejection(null), null);
});
