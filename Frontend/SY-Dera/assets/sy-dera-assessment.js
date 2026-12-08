/**
 * SY-DERA assessment helpers shared by the scan, results, history and details pages.
 *
 * - Talks to the existing FastAPI endpoints (/api/v1/assessments, /api/v1/experimental).
 * - Reuses SYDeraAccount (sy-dera-account.js) for the API base URL and stored JWT.
 * - Normalises responses so that missing or null AI fields never break rendering.
 * - Never invents values: absent severity / indicators / confidence stay absent.
 *
 * Works in the browser (window.SYDeraAssessment) and in Node (module.exports) for tests.
 */
(function (root, factory) {
  'use strict';
  const api = factory(root);
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.SYDeraAssessment = api;
})(typeof window !== 'undefined' ? window : globalThis, function (root) {
  'use strict';

  const DEFAULT_API_BASE = 'https://sy-dera.onrender.com';
  const LATEST_KEY = 'syderaLatestAssessment';
  const LATEST_ID_KEY = 'syderaLatestAssessmentId';
  const BODY_MAP_KEY = 'sydera_body_map_v1';
  const EXPERIMENTAL_WARNING = 'Experimental result. Not clinically validated. Not a medical diagnosis.';
  const SEVERITIES = ['mild', 'moderate', 'severe'];

  /* ---------------- environment ---------------- */

  function account() {
    return root && root.SYDeraAccount ? root.SYDeraAccount : null;
  }

  function getApiBase() {
    const acc = account();
    if (acc && typeof acc.getApiBase === 'function') return acc.getApiBase();
    return String((root && root.SY_DERA_API_BASE) || DEFAULT_API_BASE).replace(/\/+$/, '');
  }

  function getToken() {
    const acc = account();
    if (acc && typeof acc.getToken === 'function') return acc.getToken();
    try {
      return root.sessionStorage.getItem('sydera_token') || root.localStorage.getItem('sydera_token');
    } catch (_) {
      return null;
    }
  }

  function storage(kind) {
    try { return root[kind] || null; } catch (_) { return null; }
  }

  /* ---------------- formatting ---------------- */

  function escapeHTML(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, c => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }

  function formatDateTime(value) {
    if (!value) return 'Unknown date';
    const d = new Date(value);
    if (isNaN(d)) return 'Unknown date';
    return d.toLocaleDateString(undefined, { day: '2-digit', month: 'short', year: 'numeric' }) +
      ' · ' + d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
  }

  function normalizeSeverity(value) {
    const s = String(value == null ? '' : value).trim().toLowerCase();
    return SEVERITIES.includes(s) ? s : null;
  }

  function severityLabel(value) {
    const s = normalizeSeverity(value);
    return s ? s.charAt(0).toUpperCase() + s.slice(1) : 'Not graded';
  }

  function predictionLabelText(label) {
    if (label === 'eczema_class_indicated') return 'Model training class indicated';
    if (label === 'not_indicated') return 'Model training class not indicated';
    return null;
  }

  function clampPercent(value) {
    const n = Number(value);
    if (!isFinite(n)) return null;
    return Math.max(0, Math.min(100, Math.round(n)));
  }

  /* ---------------- normalisation ---------------- */

  function asStringList(value) {
    if (!Array.isArray(value)) return [];
    return value.map(v => (v == null ? '' : String(v).trim())).filter(Boolean);
  }

  function normalizeIndicators(value) {
    if (!Array.isArray(value)) return [];
    return value
      .filter(i => i && typeof i === 'object' && i.name)
      .map(i => ({
        name: String(i.name),
        description: i.description ? String(i.description) : '',
        score: clampPercent(i.score_percentage),
        level: i.level_label ? String(i.level_label) : ''
      }));
  }

  /**
   * Convert an assessment API response (full record or cached copy) into a safe view model.
   * Missing values remain null/empty; nothing is fabricated.
   */
  function normalizeAssessment(raw) {
    if (!raw || typeof raw !== 'object') return null;
    const ai = raw.ai_result && typeof raw.ai_result === 'object' ? raw.ai_result : {};
    const confidence = Number(ai.confidence_score);
    const rawOutput = Number(ai.model_raw_output);
    return {
      id: raw.id ? String(raw.id) : null,
      createdAt: raw.created_at || null,
      bodySite: raw.body_site ? String(raw.body_site) : 'Unspecified',
      symptoms: asStringList(raw.symptoms),
      triggers: asStringList(raw.triggers),
      notes: raw.notes ? String(raw.notes) : '',
      imageUrl: raw.image_url ? String(raw.image_url) : '',
      isMock: ai.is_mock !== false,
      disclaimer: ai.disclaimer ? String(ai.disclaimer) : 'Not a medical diagnosis.',
      severity: normalizeSeverity(ai.overall_severity),
      confidence: ai.confidence_score == null || !isFinite(confidence) ? null : confidence,
      indicators: normalizeIndicators(ai.indicators),
      observations: ai.observations ? String(ai.observations) : '',
      guidance: asStringList(ai.suggested_general_guidance),
      predictionLabel: ai.prediction_label || null,
      modelRawOutput: ai.model_raw_output == null || !isFinite(rawOutput) ? null : rawOutput,
      modelOutputSemantics: ai.model_output_semantics || null,
      decisionThreshold: ai.decision_threshold == null ? null : Number(ai.decision_threshold),
      modelName: ai.model_name || null
    };
  }

  function resolveImageUrl(imageUrl, apiBase) {
    if (!imageUrl) return '';
    if (/^https?:\/\//i.test(imageUrl)) return imageUrl;
    const base = String(apiBase || getApiBase()).replace(/\/+$/, '');
    return base + (imageUrl.startsWith('/') ? imageUrl : '/' + imageUrl);
  }

  /* ---------------- ids and caching ---------------- */

  function isValidAssessmentId(id) {
    return typeof id === 'string' && /^[a-f0-9]{24}$/i.test(id);
  }

  function getIdFromSearch(search) {
    try {
      const params = new URLSearchParams(search || '');
      const id = (params.get('id') || '').trim();
      return isValidAssessmentId(id) ? id : null;
    } catch (_) {
      return null;
    }
  }

  function rememberLatest(assessment) {
    const ss = storage('sessionStorage');
    if (!ss || !assessment) return;
    try {
      ss.setItem(LATEST_KEY, JSON.stringify(assessment));
      if (assessment.id) ss.setItem(LATEST_ID_KEY, String(assessment.id));
    } catch (_) {}
  }

  function getCachedLatest(expectedId) {
    const ss = storage('sessionStorage');
    if (!ss) return null;
    try {
      const parsed = JSON.parse(ss.getItem(LATEST_KEY) || 'null');
      if (!parsed || typeof parsed !== 'object') return null;
      if (expectedId && parsed.id !== expectedId) return null;
      return parsed;
    } catch (_) {
      return null;
    }
  }

  /** Resolve the assessment id for a page: ?id=... first, then the latest cached assessment. */
  function resolveAssessmentId(search) {
    const fromUrl = getIdFromSearch(search);
    if (fromUrl) return fromUrl;
    const ss = storage('sessionStorage');
    try {
      const cachedId = ss ? ss.getItem(LATEST_ID_KEY) : null;
      return isValidAssessmentId(cachedId) ? cachedId : null;
    } catch (_) {
      return null;
    }
  }

  function pageUrl(folder, id) {
    return '../' + folder + '/code.html' + (isValidAssessmentId(id) ? '?id=' + encodeURIComponent(id) : '');
  }

  function getBodyMapAreas() {
    const ls = storage('localStorage');
    try {
      const areas = JSON.parse((ls && ls.getItem(BODY_MAP_KEY)) || '[]');
      return Array.isArray(areas) ? areas.map(String).filter(Boolean) : [];
    } catch (_) {
      return [];
    }
  }

  /* ---------------- API ---------------- */

  function describeApiError(status, payload) {
    const detail = payload && payload.detail;
    let text = '';
    if (typeof detail === 'string') text = detail;
    else if (Array.isArray(detail)) text = detail.map(d => (d && d.msg) || '').filter(Boolean).join('; ');
    else if (detail && typeof detail === 'object' && detail.message) text = String(detail.message);
    if (status === 0) return 'Could not reach the SY-DERA backend at ' + getApiBase() + '. Make sure it is running.';
    if (status === 401) return 'Your session has expired. Please sign in again.';
    if (status === 404) return text && text !== 'Not Found' ? text : 'The requested item was not found.';
    if (status === 413) return text || 'The image is too large (maximum 10 MB).';
    if (status === 503) return text || 'The service is temporarily unavailable.';
    return text || ('Request failed (HTTP ' + status + ').');
  }

  async function request(path, options) {
    const opts = options || {};
    const headers = Object.assign({ Accept: 'application/json' }, opts.headers || {});
    const token = getToken();
    if (token && opts.auth !== false) headers.Authorization = 'Bearer ' + token;
    let response;
    try {
      response = await root.fetch(getApiBase() + path, { method: opts.method || 'GET', headers, body: opts.body });
    } catch (err) {
      return { ok: false, status: 0, data: null, error: describeApiError(0, null) };
    }
    let data = null;
    try { data = await response.json(); } catch (_) {}
    if (!response.ok) {
      return { ok: false, status: response.status, data, error: describeApiError(response.status, data) };
    }
    return { ok: true, status: response.status, data, error: null };
  }

  function buildAnalyzeFormData(file, fields) {
    const f = fields || {};
    const form = new FormData();
    form.append('file', file, (file && file.name) || 'skin_scan.jpg');
    form.append('body_site', (f.bodySite && String(f.bodySite).trim()) || 'Unspecified');
    form.append('symptoms', JSON.stringify(asStringList(f.symptoms)));
    form.append('triggers', JSON.stringify(asStringList(f.triggers)));
    const notes = f.notes ? String(f.notes).trim().slice(0, 1000) : '';
    if (notes) form.append('notes', notes);
    return form;
  }

  function submitAssessment(file, fields) {
    return request('/api/v1/assessments/analyze', { method: 'POST', body: buildAnalyzeFormData(file, fields) });
  }

  function fetchAssessment(id) {
    if (!isValidAssessmentId(id)) {
      return Promise.resolve({ ok: false, status: 400, data: null, error: 'Invalid assessment identifier.' });
    }
    return request('/api/v1/assessments/' + encodeURIComponent(id));
  }

  /** Load an assessment by id, using the cached copy from the analyze response when the API is unreachable. */
  async function loadAssessment(id) {
    const result = await fetchAssessment(id);
    if (result.ok) {
      rememberLatest(result.data);
      return { assessment: normalizeAssessment(result.data), status: result.status, error: null, fromCache: false };
    }
    if (result.status === 0) {
      const cached = getCachedLatest(id);
      if (cached) return { assessment: normalizeAssessment(cached), status: 0, error: null, fromCache: true };
    }
    return { assessment: null, status: result.status, error: result.error, fromCache: false };
  }

  /* ---------------- image-quality check (experimental) ---------------- */

  const QUALITY_CHECKING_MESSAGE = 'Checking image quality...';
  const QUALITY_ACCEPTED_MESSAGE = 'Image quality looks good. You can continue with your skin assessment.';
  const QUALITY_GUIDANCE = {
    blurry: { label: 'Blurry image', guidance: 'Please hold your phone steady and retake the photo.' },
    underexposed: { label: 'Image too dark', guidance: 'Please capture the image in better lighting.' },
    poor_lighting: { label: 'Poor lighting', guidance: 'Please capture the image in better lighting.' },
    overexposed: { label: 'Overexposed image', guidance: 'Avoid direct flash or excessive brightness.' },
    low_resolution: { label: 'Low resolution', guidance: 'Please upload a higher-resolution image.' },
    obstructed: { label: 'Skin area obstructed', guidance: 'Make sure the skin area is clearly visible.' }
  };

  async function fetchQualityStatus() {
    const result = await request('/api/v1/image-quality/status', { auth: false });
    return Boolean(result.ok && result.data && result.data.enabled === true);
  }

  function checkImageQuality(file) {
    const form = new FormData();
    form.append('file', file, (file && file.name) || 'skin_image.jpg');
    return request('/api/v1/image-quality/check', { method: 'POST', body: form });
  }

  /** Normalise a quality result (from /image-quality/check or a 422 rejection). Never invents values. */
  function normalizeQualityResult(data) {
    if (!data || typeof data !== 'object' || (data.status !== 'ACCEPTABLE' && data.status !== 'REJECTED')) return null;
    const accepted = data.status === 'ACCEPTABLE';
    const known = data.issue && QUALITY_GUIDANCE[data.issue] ? QUALITY_GUIDANCE[data.issue] : null;
    return {
      accepted,
      issue: accepted ? null : (data.issue || null),
      issueLabel: accepted ? null : (data.issue_label || (known && known.label) || 'Image quality issue'),
      guidance: accepted ? null : (data.guidance || (known && known.guidance) || 'Please upload another image.'),
      message: accepted ? QUALITY_ACCEPTED_MESSAGE : (data.message || 'Image quality is insufficient. Please upload another image.'),
      method: data.method || null,
      experimental: data.experimental !== false
    };
  }

  /** Extract a quality rejection from an API error payload (HTTP 422 from /assessments/analyze). */
  function getQualityRejection(payload) {
    const detail = payload && payload.detail;
    if (!detail || typeof detail !== 'object' || detail.code !== 'image_quality_rejected') return null;
    return normalizeQualityResult(detail.image_quality);
  }

  /* ---------------- experimental preview ---------------- */

  async function fetchExperimentalStatus() {
    const result = await request('/api/v1/experimental/status', { auth: false });
    return Boolean(result.ok && result.data && result.data.enabled === true);
  }

  function submitExperimentalPreview(file) {
    const form = new FormData();
    form.append('file', file, (file && file.name) || 'skin_image.jpg');
    return request('/api/v1/experimental/model-preview', { method: 'POST', body: form });
  }

  function indicationText(value) {
    if (value === 'eczema_training_class_indicated') return "Provisional indication: the model's training 'Eczema (EC)' class";
    if (value === 'eczema_training_class_not_indicated') return "Provisional indication: not the model's training 'Eczema (EC)' class";
    return 'No indication available';
  }

  function normalizeExperimentalResult(data) {
    if (!data || typeof data !== 'object') return null;
    const raw = Number(data.raw_output);
    if (data.experimental !== true || !isFinite(raw)) return null;
    return {
      rawOutput: raw,
      rawOutputText: raw.toFixed(4),
      semantics: data.raw_output_semantics || '',
      threshold: Number(data.provisional_threshold),
      thresholdStatus: data.threshold_status || 'provisional',
      decisionRule: data.decision_rule || '',
      indication: data.provisional_training_class_indication || null,
      indicationText: indicationText(data.provisional_training_class_indication),
      preprocessingId: data.preprocessing_id || '',
      preprocessingStatus: data.preprocessing_status || '',
      modelName: data.model_name || '',
      limitations: asStringList(data.limitations),
      warning: EXPERIMENTAL_WARNING
    };
  }

  return {
    DEFAULT_API_BASE,
    EXPERIMENTAL_WARNING,
    LATEST_KEY,
    LATEST_ID_KEY,
    getApiBase,
    getToken,
    escapeHTML,
    formatDateTime,
    normalizeSeverity,
    severityLabel,
    predictionLabelText,
    clampPercent,
    normalizeAssessment,
    resolveImageUrl,
    isValidAssessmentId,
    getIdFromSearch,
    resolveAssessmentId,
    rememberLatest,
    getCachedLatest,
    pageUrl,
    getBodyMapAreas,
    describeApiError,
    request,
    buildAnalyzeFormData,
    submitAssessment,
    fetchAssessment,
    loadAssessment,
    QUALITY_CHECKING_MESSAGE,
    QUALITY_ACCEPTED_MESSAGE,
    QUALITY_GUIDANCE,
    fetchQualityStatus,
    checkImageQuality,
    normalizeQualityResult,
    getQualityRejection,
    fetchExperimentalStatus,
    submitExperimentalPreview,
    indicationText,
    normalizeExperimentalResult
  };
});
