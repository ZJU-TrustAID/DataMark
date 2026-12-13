/* Run the real polling/rendering code with HTTP and DOM stubs; no model is loaded.
 * Usage: node serve/tests/test_decision_browser.js
 */
const assert = require('node:assert/strict');
const { boot, job } = require('./test_live_state.cjs');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const chapter = path.resolve(__dirname, '../..');
const legacyPages = [path.join(chapter, 'toolkit/toolkit.html')];
// Also verify the maintained original page when running in the merge workspace.
const original = path.join(chapter, '../original/webdemo/toolkit.html');
if (fs.existsSync(original)) legacyPages.push(original);

async function renderLegacy(file, report) {
  let code = fs.readFileSync(file, 'utf8');
  if (file.endsWith('.html')) code = code.match(/<script>([\s\S]*?)<\/script>/)[1];
  assert.match(code, /metaLoad\(\);\s*$/);
  code = code.replace(/metaLoad\(\);\s*$/, '');
  const nodes = new Map();
  const node = id => {
    if (!nodes.has(id)) nodes.set(id, { innerHTML: '', addEventListener() {} });
    return nodes.get(id);
  };
  let requests = 0;
  const context = vm.createContext({
    document: { getElementById: node, querySelectorAll: () => [], addEventListener() {} },
    window: {}, clearTimeout() {},
    setTimeout() { throw new Error('Unexpected retry/active-job polling'); },
    fetch: async url => {
      requests++;
      if (url.includes('api/job?id=')) return { json: async () => ({
        id: 'regression', status: 'done', elapsed: 1, report,
      }) };
      if (url.includes('api/job/regression/report')) return { json: async () => ({ detection: report }) };
      throw new Error('Unexpected request: ' + url);
    },
  });
  vm.runInContext(code + '\nS.job = "regression"; poll();', context, { filename: file });
  await new Promise(setImmediate);
  assert.equal(requests, 2);
  assert.equal(node('open-btn').disabled, false);
  return node('metrics').innerHTML;
}

const cases = [
  { name: 'historical 5% report', report: { p: 0.018352883864710037, alpha: 0.05, decision: 'watermarked' }, verdict: '检出', threshold: 'α=5%' },
  { name: 'same p at 1%', report: { p: 0.018352883864710037, alpha: 0.01, decision: 'clean' }, verdict: '未检出', threshold: 'α=1%' },
  { name: 'backend decision authoritative', report: { p: 0.01835, alpha: 0.01, decision: 'watermarked' }, verdict: '检出', threshold: 'α=1%' },
  { name: 'fallback below threshold', report: { p: 0.01835, alpha: 0.05 }, verdict: '检出', threshold: 'α=5%' },
  { name: 'fallback equal threshold', report: { p: 0.01, alpha: 0.01 }, verdict: '未检出', threshold: 'α=1%' },
  { name: 'zero p is valid', report: { p: 0, alpha: 0.01 }, verdict: '检出', threshold: 'α=1%' },
  { name: 'missing p', report: { p: null, alpha: 0.05 }, verdict: '无法判定', threshold: 'α=5%' },
  { name: 'missing alpha', report: { p: 0.001 }, verdict: '无法判定', threshold: '阈值未提供' },
  { name: 'preserve known decision without alpha', report: { p: 0.001, decision: 'clean' }, verdict: '未检出', threshold: '阈值未提供' },
  { name: 'invalid values', report: { p: NaN, alpha: Infinity, decision: 'unknown' }, verdict: '无法判定', threshold: '阈值未提供' },
  { name: 'zero alpha is invalid', report: { p: 0, alpha: 0 }, verdict: '无法判定', threshold: '阈值未提供' },
  { name: 'out of range p', report: { p: -0.1, alpha: 0.05 }, verdict: '无法判定', threshold: 'α=5%' },
];

(async () => {
  let count = 0;
  for (const test of cases) {
    const id = 'regression';
    const record = job(id);
    const ui = await boot({ jobs: [record] });
    assert.equal(ui.node('history-select').value, id);
    await ui.respond('api/job?id=' + id, record);
    const { p, ...detection } = test.report;
    // Non-finite values in older reports arrive as null on the JSON wire.
    const report = JSON.parse(JSON.stringify({
      method: 'canary_memory', detection: { p_value: p, score: .5, n: 20, ...detection },
    }));
    await ui.respond('api/job/' + id + '/report', report);
    const summary = ui.node('live-result-summary');
    const state = { '检出': 'watermarked', '未检出': 'clean', '无法判定': 'unknown' }[test.verdict];
    const threshold = test.threshold === '阈值未提供' ? '未提供' : test.threshold.slice(2);
    assert.equal(summary.attrs['data-decision'], state, test.name);
    assert.ok(summary.textContent.includes(test.verdict), test.name);
    assert.ok(ui.node('metrics').innerHTML.includes('<span>显著性水平 α</span><b>' + threshold + '</b>'), test.name);
    assert.equal(ui.node('open-btn').disabled, false);
    const jobRequests = ui.calls.filter(call => call.url.startsWith('api/job'));
    assert.deepEqual(jobRequests.map(call => call.url), ['api/job?id=' + id, 'api/job/' + id + '/report']);
    assert.ok(jobRequests.every(call => !call.pending));
    assert.equal(ui.timers.size, 0);
    count++;
  }
  for (const file of legacyPages) {
    for (const test of cases) {
      const html = await renderLegacy(file, { score: 0.5, n: 20, ...test.report });
      assert.ok(html.includes('<b>' + test.verdict + '</b>'), file + ': ' + test.name + ': ' + html);
      assert.ok(html.includes(test.threshold), file + ': ' + test.name + ': ' + html);
      assert.equal(html.includes('class="on"'), test.verdict === '检出', file + ': ' + test.name);
      count++;
    }
  }
  console.log(count + ' frontend rendering regression cases passed (' + (legacyPages.length + 1) + ' pages).');
})().catch(error => { console.error(error); process.exitCode = 1; });
