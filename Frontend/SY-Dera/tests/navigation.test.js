// Static navigation checks: every relative page link and local script/image reference must exist.
// Run with: node --test Frontend/SY-Dera/tests
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.join(__dirname, '..');
const pages = fs.readdirSync(ROOT, { withFileTypes: true })
  .filter(d => d.isDirectory() && fs.existsSync(path.join(ROOT, d.name, 'code.html')))
  .map(d => path.join(ROOT, d.name, 'code.html'));

const read = file => fs.readFileSync(file, 'utf8');

test('all numbered pages exist', () => {
  assert.ok(pages.length >= 19, 'expected the SY-DERA page folders');
});

test('every ../NN_page/code.html reference points to an existing page', () => {
  const missing = [];
  for (const page of pages) {
    for (const m of read(page).matchAll(/\.\.\/([0-9]{2}_[a-z0-9_]+)\/code\.html/g)) {
      if (!fs.existsSync(path.join(ROOT, m[1], 'code.html'))) missing.push(`${path.relative(ROOT, page)} -> ${m[1]}`);
    }
  }
  assert.deepEqual(missing, []);
});

test('pageUrl() targets used in scripts exist', () => {
  const missing = [];
  for (const page of pages) {
    for (const m of read(page).matchAll(/pageUrl\('([0-9]{2}_[a-z0-9_]+)'/g)) {
      if (!fs.existsSync(path.join(ROOT, m[1], 'code.html'))) missing.push(`${path.relative(ROOT, page)} -> ${m[1]}`);
    }
  }
  assert.deepEqual(missing, []);
});

test('local <script src> files exist', () => {
  const missing = [];
  for (const page of pages) {
    for (const m of read(page).matchAll(/<script src="(\.\.\/[^"]+)"/g)) {
      if (!fs.existsSync(path.join(path.dirname(page), m[1]))) missing.push(`${path.relative(ROOT, page)} -> ${m[1]}`);
    }
  }
  assert.deepEqual(missing, []);
});

test('pages using SYDeraAssessment load the helper after the account script', () => {
  for (const page of pages) {
    const html = read(page);
    if (!/SYDeraAssessment/.test(html)) continue;
    const acc = html.indexOf('sy-dera-account.js');
    const helper = html.indexOf('sy-dera-assessment.js');
    assert.ok(helper > -1, `${path.relative(ROOT, page)} uses SYDeraAssessment but does not load it`);
    assert.ok(acc > -1 && acc < helper, `${path.relative(ROOT, page)} must load sy-dera-account.js first`);
  }
});

test('connected result pages no longer contain hard-coded demo results', () => {
  for (const name of ['10_analysis_results', '11_severity_result_dark_mode', '13_assessment_saved', '16_assessment_details']) {
    const html = read(path.join(ROOT, name, 'code.html'));
    assert.doesNotMatch(html, /68%|Example indicators|Demo severity|illustrative values only|6\.0<span/i, name);
    assert.match(html, /SYDeraAssessment/, name);
  }
});

test('experimental preview link is hidden by default and shows the required warning', () => {
  const dash = read(path.join(ROOT, '05_home_dashboard', 'code.html'));
  assert.match(dash, /id="experimentalLink"[^>]*style="display:none"/);
  const exp = read(path.join(ROOT, '20_experimental_model_preview', 'code.html'));
  assert.match(exp, /Experimental result\. Not clinically validated\. Not a medical diagnosis\./);
  assert.match(exp, /id="formCard" hidden/);
  assert.match(exp, /fetchExperimentalStatus/);
});

test('capture page runs the quality check and gates Continue on it', () => {
  const html = read(path.join(ROOT, '06_skin_analysis_capture', 'code.html'));
  assert.match(html, /id="quality-box"[^>]*hidden/);
  assert.match(html, /checkImageQuality\(file\)/);
  assert.match(html, /fetchQualityStatus/);
  assert.match(html, /go\.disabled = true;\s*\n\s*hint\.textContent = 'Photo selected\.';/);
  const symptoms = read(path.join(ROOT, '08_symptoms_and_triggers', 'code.html'));
  assert.match(symptoms, /getQualityRejection\(result\.data\)/);
  assert.match(symptoms, /Choose another photo/);
});
