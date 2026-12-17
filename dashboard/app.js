'use strict';
/* FrameGuard dashboard. Reads saved results (data.js snapshot or /api/state) and never invents a number. */
const $ = id => document.getElementById(id);
const C = window.FGCharts;
let state = window.FRAMEGUARD_DATA || {histories: [], reports: [], dependencies: {}, checkpoints: []};
let stateText = '', shown = 50, mediaURL = null, busy = false, selection = 0;
const cache = new Map();

// ---- Formatting and small helpers ---------------------------------------------------------------
const finite = Number.isFinite;
const pct = (v, d = 1) => finite(v) ? `${(v * 100).toFixed(d)}%` : '–';
const dec = (v, d = 3) => finite(v) ? v.toFixed(d) : '–';
const num = v => finite(v) ? v.toLocaleString('en-IN') : '–';
const signed = (v, d = 3) => finite(v) ? `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}` : '–';
function el(tag, text, className) { const e = document.createElement(tag); if (text !== undefined && text !== null) e.textContent = text; if (className) e.className = className; return e; }
function memo(key, compute) { if (!cache.has(key)) cache.set(key, compute()); return cache.get(key); }
const logit = p => Math.log(p / (1 - p));
function band(threshold) {
  const margin = state.uncertain_margin ?? 1.5;
  if (!finite(threshold) || threshold <= 0 || threshold >= 1) return null;
  return [-1, 1].map(s => 1 / (1 + Math.exp(-(logit(threshold) + s * margin))));
}
const inBand = (score, b) => b && score > b[0] && score < b[1];
const modelName = m => m === 'temporal' ? 'CNN + LSTM' : 'CNN only';

function table(host, headers, rows, {emph = () => false, rowClass = () => '', numeric = []} = {}) {
  host = typeof host === 'string' ? $(host) : host;
  host.replaceChildren();
  if (!rows.length) { host.append(el('p', 'Nothing saved for this selection.', 'empty')); return; }
  const t = el('table'), head = el('tr');
  headers.forEach((h, i) => { const th = el('th', h, numeric.includes(i) ? 'num' : ''); th.scope = 'col'; head.append(th); });
  const thead = el('thead'); thead.append(head); t.append(thead);
  const body = el('tbody');
  rows.forEach((row, r) => {
    const tr = el('tr'); const cls = [emph(r) ? 'emph' : '', rowClass(r)].filter(Boolean).join(' '); if (cls) tr.className = cls;
    row.forEach((value, i) => { const td = el('td', undefined, numeric.includes(i) ? 'num' : ''); if (value instanceof Node) td.append(value); else td.textContent = value; tr.append(td); });
    body.append(tr);
  });
  t.append(body); host.append(t);
}
function tag(text, tone) { return el('span', text, `tag${tone ? ' ' + tone : ''}`); }
function barCell(value, text, key = 'k-lstm', min = 0) {
  const wrap = el('div', undefined, 'cell-bar'), track = el('div', undefined, 'track'), fill = el('div', undefined, `fill ${key}`);
  fill.style.width = `${Math.max(0, Math.min(1, (value - min) / (1 - min))) * 100}%`;
  track.append(fill); wrap.append(track, el('span', text)); return wrap;
}

// ---- Report access --------------------------------------------------------------------------------
function sortedReports() { return [...(state.reports || [])].sort((a, b) => (a.report.split === 'external') - (b.report.split === 'external')); }
function currentReport() { return state.reports.find(r => r.name === $('report-select').value)?.report; }
function domainOrder(names) {
  const rank = n => n === 'All datasets' ? 0 : n.includes('unseen') ? 3 : n.startsWith('FF++ ') ? 2 : 1;
  return [...names].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}
function inDomain(p, domain) { return p.domains ? p.domains.includes(domain) : p.dataset === domain; }
function predictionsFor(report, model, domain) { return (report?.[`${model}_predictions`] || []).filter(p => inDomain(p, domain)); }
function isUnseen(report, domain) { return domain.includes('unseen') || report?.split === 'external'; }

/** Everything derived from one (report, model, group) selection, computed once. */
function stats(reportName, report, model, domain) {
  return memo(`${reportName}|${model}|${domain}`, () => {
    const m = report?.metrics?.[model]?.[domain];
    const preds = predictionsFor(report, model, domain);
    if (!m || !preds.length) return null;
    const b = band(m.threshold), curve = C.curves(preds), calib = C.calibration(preds);
    const decided = preds.filter(p => !inBand(p.score, b)), unsure = preds.filter(p => inBand(p.score, b));
    const right = ps => ps.filter(p => (p.score >= m.threshold) === (p.label === 1)).length;
    return {m, preds, band: b, curve, calib, ci: C.bootstrapAuc(preds), mcc: C.rates(C.confusion(preds, m.threshold)).mcc,
      unsureShare: unsure.length / preds.length, decidedAccuracy: decided.length ? right(decided) / decided.length : null,
      unsureAccuracy: unsure.length ? right(unsure) / unsure.length : null};
  });
}
function paired(reportName, report, domain) {
  return memo(`pair|${reportName}|${domain}`, () => {
    const ms = report?.metrics?.spatial?.[domain], mt = report?.metrics?.temporal?.[domain];
    if (!ms || !mt) return null;
    const spatial = new Map(predictionsFor(report, 'spatial', domain).map(p => [`${p.dataset}|${p.video_id}`, p]));
    const cells = {both: 0, lstm: 0, cnn: 0, neither: 0};
    for (const t of predictionsFor(report, 'temporal', domain)) {
      const s = spatial.get(`${t.dataset}|${t.video_id}`); if (!s) continue;
      const lr = (t.score >= mt.threshold) === (t.label === 1), cr = (s.score >= ms.threshold) === (s.label === 1);
      cells[lr && cr ? 'both' : lr ? 'lstm' : cr ? 'cnn' : 'neither']++;
    }
    return {...cells, p: C.mcnemar(cells.lstm, cells.cnn), n: cells.both + cells.lstm + cells.cnn + cells.neither};
  });
}

// ---- Summary ----------------------------------------------------------------------------------------
function summary() {
  const reports = sortedReports(), main = reports[0];
  $('ruler').replaceChildren(); $('ruler-key').replaceChildren();
  ['fact-uncertain', 'fact-lstm', 'fact-run'].forEach(id => $(id).replaceChildren());
  runFact();
  if (!main) {
    $('headline').textContent = 'No evaluation has been saved yet.';
    $('lede').textContent = 'Train and evaluate a model, and this page will summarise how well it separates real from manipulated faces.';
    $('ruler').append(el('p', 'The ruler fills in after the first evaluation report is saved.', 'empty'));
    return;
  }
  const rows = reports.flatMap(r => domainOrder(Object.keys(r.report.metrics?.temporal || {})).map(domain => ({r, domain, unseen: isUnseen(r.report, domain)})));
  const known = rows.find(x => !x.unseen && x.domain === 'All datasets') || rows.find(x => !x.unseen);
  const unseen = rows.filter(x => x.unseen);
  const km = known?.r.report.metrics.temporal[known.domain];
  const um = unseen[0] ? unseen[0].r.report.metrics.temporal[unseen[0].domain] : null;
  $('headline').textContent = km && um
    ? `Gets ${pct(km.accuracy, 0)} of test videos right on deepfake methods it learned, but catches only ${pct(um.recall, 0)} of fakes from a method it never saw.`
    : km ? `Gets ${pct(km.accuracy, 0)} of held-out test videos right.` : 'Results are saved but incomplete.';
  const datasets = [...new Set((main.report.temporal_predictions || []).map(p => p.dataset))];
  $('lede').textContent = `CNN + LSTM, scored per video on ${num(km?.count)} held-out test videos from ${datasets.join(', ').replace(/, ([^,]*)$/, ' and $1')}. Thresholds were chosen on validation data only. No test video, and no video it was made from, was seen in training; Celeb-DF also keeps its people apart, but FF++ and DFDC have no identity labels.`;

  // The ruler: every group's ROC-AUC on a 0.5 (chance) to 1.0 scale, both models, bootstrap interval for the LSTM.
  rulerScale($('ruler'), 'Test group');
  for (const {r, domain, unseen: u} of rows) {
    const mt = r.report.metrics.temporal[domain], ms = r.report.metrics.spatial?.[domain];
    rulerRow($('ruler'), {name: domain.replace(' (unseen method)', ''), unseen: u, lstm: mt, cnn: ms?.roc_auc, ci: stats(r.name, r.report, 'temporal', domain)?.ci,
      note: `${num(mt.count)} videos${u ? (domain.includes('unseen') ? ', method never trained on' : ', dataset never trained on') : ''}`});
  }
  rulerKey($('ruler-key'));

  // Fact strip: the uncertain band, the LSTM's contribution, and the run.
  const s = known && stats(known.r.name, known.r.report, 'temporal', known.domain);
  const fu = $('fact-uncertain'); fu.append(el('h3', 'When it answers'));
  if (s?.band) {
    fu.append(el('div', pct(s.decidedAccuracy), 'big'),
      el('p', `correct on the ${pct(1 - s.unsureShare, 0)} of ${known.domain === 'All datasets' ? 'test' : known.domain} videos it gives a verdict for. The other ${pct(s.unsureShare, 0)} score too close to the threshold, where it was right only ${pct(s.unsureAccuracy, 0)} of the time, so the site answers "uncertain".`));
  } else fu.append(el('p', 'Appears once a threshold is saved.'));
  const pr = known && paired(known.r.name, known.r.report, known.domain);
  const fl = $('fact-lstm'); fl.append(el('h3', 'Does the LSTM help?'));
  const ss = known?.r.report.metrics.spatial?.[known.domain];
  if (pr && ss && km) {
    fl.append(el('div', `${signed(km.f1 - ss.f1)} F1`, 'big'),
      el('p', `F1 ${dec(ss.f1)} with the CNN alone, ${dec(km.f1)} with the LSTM. The LSTM fixes ${num(pr.lstm)} videos the CNN gets wrong and breaks ${num(pr.cnn)}; McNemar ${pr.p < .001 ? 'p < 0.001' : `p = ${dec(pr.p)}`}, ${pr.p < .05 ? 'a real difference at the 5% level' : 'not significant at the 5% level'}.`));
  } else fl.append(el('p', 'Appears once both models are evaluated.'));
}

const rulerPos = v => `${Math.max(0, Math.min(1, (v - .5) / .5)) * 100}%`;
function rulerScale(host, label) {
  const scale = el('div', undefined, 'ruler-scale'), ticks = el('div', undefined, 'ruler-ticks');
  [.5, .6, .7, .8, .9, 1].forEach(v => { const t = el('span', v === .5 ? '0.5 chance' : v.toFixed(1)); t.style.left = `${(v - .5) / .5 * 100}%`; ticks.append(t); });
  scale.append(el('span', label), ticks, el('span', 'ROC-AUC'));
  host.append(scale);
}
function rulerRow(host, {name, note, unseen, lstm, cnn, ci}) {
  const row = el('div', undefined, `ruler-row${unseen ? ' unseen' : ''}`);
  const label = el('div', undefined, 'ruler-name');
  label.append(document.createTextNode(name), el('small', note));
  const track = el('div', undefined, 'ruler-track'); track.append(el('span', undefined, 'ruler-chance'));
  if (ci) { const c = el('span', undefined, 'ruler-ci'); c.style.left = rulerPos(ci[0]); c.style.width = `calc(${rulerPos(ci[1])} - ${rulerPos(ci[0])})`; track.append(c); }
  if (finite(cnn)) { const d = el('span', undefined, 'ruler-dot k-cnn'); d.style.left = rulerPos(cnn); d.title = `CNN only: ${dec(cnn)}`; track.append(d); }
  const d = el('span', undefined, 'ruler-dot k-lstm'); d.style.left = rulerPos(lstm.roc_auc); d.title = `CNN + LSTM: ${dec(lstm.roc_auc)}${ci ? ` (95% CI ${dec(ci[0])}–${dec(ci[1])})` : ''}`; track.append(d);
  const value = el('div', dec(lstm.roc_auc), 'ruler-value'); value.append(el('small', `${pct(lstm.recall, 0)} of fakes caught`));
  row.append(label, track, value); host.append(row);
}
function rulerKey(host) {
  for (const [key, text] of [['k-lstm', 'CNN + LSTM (value shown)'], ['k-cnn', 'CNN only']]) { const s = el('span'); s.append(el('i', undefined, key), text); host.append(s); }
}

// ---- Progress across runs ---------------------------------------------------------------------------
const runNumber = r => +(/^run(\d+)/.exec(r.name)?.[1] || 0);
function runLabels(runs) { const last = Math.max(0, ...runs.map(runNumber)); return runs.map(r => `Run ${runNumber(r) || last + 1}`); }
function runChanges(e = {}, p) {
  if (!p) return e.protocol === 'mixed' ? 'Pooled FF++, Celeb-DF v2 and DFDC' : 'FF++ real and Deepfakes only';
  const out = [];
  if (e.protocol !== p.protocol) out.push(e.protocol === 'mixed' ? 'Celeb-DF v2, DFDC and 3 more FF++ methods pooled in; FaceShifter held out' : `protocol ${e.protocol}`);
  if (e.augment && !p.augment) out.push('training augmentation');
  if (e.max_samples !== p.max_samples && e.max_samples) out.push(`${e.max_samples} frames per video (was ${p.max_samples})`);
  if (e.sbi && !p.sbi) out.push(`self-blended images (${Math.round(e.sbi * 100)}% of real crops)`);
  if (e.detector !== p.detector && e.detector) out.push(e.detector === 'blazeface+yunet' ? 'YuNet face-detector fallback' : `detector ${e.detector}`);
  return out.length ? `Added ${out.join('; ')}` : 'Same settings';
}
const testName = t => t.external ? `${t.group} (dataset never trained on)` : t.group.replace(' (unseen method)', ' (method never trained on)');
const testShort = t => t.external ? `${t.group} (dataset)` : t.group.replace('FF++ ', '').replace(' (unseen method)', ' (method)');
function runCi(label, t) { return memo(`progress:${label}:${t.group}`, () => C.bootstrapAuc(t.predictions.map(([l, s]) => ({label: l, score: s})))); }

// Like-for-like evidence that the newest run is the best one, each item skipped when its data is missing.
function whyLatest(runs, labels) {
  const list = $('why-list'), first = runs[0], last = runs.at(-1), L0 = labels[0], LN = labels.at(-1);
  list.replaceChildren(); $('why-caveat').textContent = '';
  $('why-title').textContent = `Why ${LN} is the best model`;
  if (runs.length < 2) { list.append(el('li', 'Appears once there are two runs to compare.', 'empty')); return; }
  const item = (claim, before, after, unit, text) => {
    const li = el('li'), body = el('div', undefined, 'ev-text'), fig = el('div', undefined, 'ev-figure');
    body.append(el('h3', claim), el('p', text));
    fig.append(el('span', before, 'ev-before'), el('span', '→', 'ev-arrow'), el('strong', after), el('small', unit));
    li.append(body, fig); list.append(li);
  };
  const g = last.groups || {}, methods = Object.keys(g).filter(k => k.startsWith('FF++ ') && !k.includes('unseen'));
  const datasets = Object.keys(g).filter(k => !k.startsWith('FF++ ') && k !== 'All datasets');
  const hardest = methods.reduce((h, k) => !h || g[k].recall < g[h].recall ? k : h, null);
  const ffOnly = !first.experiment?.protocol;  // Run 1 protocol: FF++ real videos and Deepfakes fakes only

  if (first.known.group !== last.known.group) item('It sits a much harder test',
    num(first.known.temporal.count), num(last.known.temporal.count), 'test videos',
    `${L0} was tested on one dataset and one manipulation method. ${LN} is tested on ${datasets.length} datasets and ${methods.length} methods${hardest ? `, including ${hardest.replace('FF++ ', '')}, the hardest (${pct(g[hardest].recall, 0)} of its fakes caught)` : ''}. Its accuracy of ${pct(last.known.temporal.accuracy)} against ${pct(first.known.temporal.accuracy)} comes from that harder test; the comparisons below put the two runs on equal terms.`);
  if (ffOnly && g['FF++ Deepfakes']) item(`On ${L0}'s own kind of test, it catches more fakes`,
    pct(first.known.temporal.recall), pct(g['FF++ Deepfakes'].recall), 'Deepfakes fakes caught',
    `Real FF++ videos against Deepfakes fakes was the only test ${L0} knew. ${LN} catches ${pct(g['FF++ Deepfakes'].recall)} of those fakes against ${pct(first.known.temporal.recall)}, with ROC-AUC ${dec(g['FF++ Deepfakes'].roc_auc)} against ${dec(first.known.temporal.roc_auc)}. The test videos differ, because the split changed when datasets were added.`);
  if (first.unseen?.external && g[first.unseen.group]) item(`${L0} fails on a dataset it never saw`,
    pct(first.unseen.temporal.recall, 0), pct(g[first.unseen.group].recall, 0), `${first.unseen.group} fakes caught`,
    `${L0} caught ${pct(first.unseen.temporal.recall, 0)} of ${first.unseen.group} fakes (ROC-AUC ${dec(first.unseen.temporal.roc_auc)}). ${LN} trained on other ${first.unseen.group} videos and identities and catches ${pct(g[first.unseen.group].recall, 0)} (${dec(g[first.unseen.group].roc_auc)}). A detector that knows one dataset misses the next one.`);
  const prev = last.unseen && [...runs.slice(0, -1)].reverse().find(r => r.unseen?.group === last.unseen.group);
  if (prev) {
    const pairs = (a, b) => { const m = new Map(a.predictions.map(p => [p[2], p])); return b.predictions.filter(p => m.has(p[2])).map(p => [m.get(p[2]), p]).map(([x, y]) => [{label: x[0], score: x[1]}, {label: y[0], score: y[1]}]); };
    const pl = labels[runs.indexOf(prev)];
    const u = memo(`paired:${pl}:${LN}:unseen`, () => C.pairedAucDelta(pairs(prev.unseen, last.unseen)));
    const k = prev.known.group === last.known.group ? memo(`paired:${pl}:${LN}:known`, () => C.pairedAucDelta(pairs(prev.known, last.known))) : null;
    const ci = r => `${signed(r.ci[0])} to ${signed(r.ci[1])}`;
    if (u) item('Better on a method it never trained on, on the same videos', dec(u.before), dec(u.after), `${last.unseen.group.replace(' (unseen method)', '')} ROC-AUC`,
      `On the ${num(u.count)} videos both ${pl} and ${LN} scored, ROC-AUC changed by ${signed(u.delta)} (95% interval ${ci(u)})${u.ci[0] > 0 ? ', so the gain is not chance' : ''}.${k ? ` On the ${num(k.count)} videos of trained methods both scored, the change is ${signed(k.delta)} (${ci(k)}): no loss where it was already strong.` : ''}`);
  }
  const covered = [first.scored / first.total, last.scored / last.total];
  if (covered[1] > covered[0]) item('It gives an answer more often', pct(covered[0], 0), pct(covered[1], 0), 'test videos scored',
    `${LN} scores ${num(last.scored)} of ${num(last.total)} test videos across all its datasets; ${L0} scored ${num(first.scored)} of ${num(first.total)} from one.${last.experiment?.detector === 'blazeface+yunet' ? ' A second face detector now finds the small and distant faces the first one missed.' : ''}`);
  const ff = g['FaceForensics++'];
  $('why-caveat').textContent = `Where ${LN} is weaker: ${covered[1] < covered[0] ? `it scores ${pct(covered[1], 0)} of its test videos against ${pct(covered[0], 0)} for ${L0}, ` : ''}${ff && ffOnly ? `it flags ${pct(ff.false_positive_rate)} of real FF++ videos against ${pct(first.known.temporal.false_positive_rate)} for ${L0}, because one threshold now serves three datasets, and ` : ''}${last.unseen ? `it still misses ${pct(1 - last.unseen.temporal.recall, 0)} of ${last.unseen.group.replace(' (unseen method)', '')} fakes at its threshold.` : ''}`;
}

function progress() {
  const runs = state.runs || [], labels = runLabels(runs);
  ['progress-known', 'progress-key', 'progress-unseen'].forEach(id => $(id).replaceChildren());
  if (!runs.length) {
    $('progress-title').textContent = 'No training runs saved yet.';
    $('progress-lede').textContent = 'Each finished run, and every run archived under runs/archive/, appears here.';
    table('progress-table', [], []);
    return;
  }
  const last = runs.at(-1), lastLabel = labels.at(-1);
  whyLatest(runs, labels);
  const sameTest = last.unseen ? runs.findIndex(r => r.unseen?.group === last.unseen.group) : -1;
  const first = sameTest >= 0 && sameTest < runs.length - 1 ? sameTest : null;
  $('progress-title').textContent = first !== null
    ? `From ${labels[first]} to ${lastLabel}, ranking of fakes from a ${last.unseen?.external ? 'dataset' : 'method'} it never saw rose from ${dec(runs[first].unseen.temporal.roc_auc)} to ${dec(last.unseen.temporal.roc_auc)}, and scored test videos from ${pct(runs[first].scored / runs[first].total, 0)} to ${pct(last.scored / last.total, 0)}.`
    : `${runs.length} training run${runs.length > 1 ? 's' : ''} saved.`;
  $('progress-lede').textContent = runs.length > 1
    ? `${labels[0]} trained and tested on ${runs[0].known.group} alone (${num(runs[0].known.temporal.count)} test videos). ${lastLabel} is tested on ${num(last.known.temporal.count)} videos from ${last.known.group === 'All datasets' ? 'three datasets' : last.known.group}, a harder test, so its seen-fakes score is not directly comparable with ${labels[0]}'s.`
    : '';

  rulerScale($('progress-known'), 'Run');
  runs.forEach((r, i) => rulerRow($('progress-known'), {name: labels[i], lstm: r.known.temporal, cnn: r.known.spatial_auc, ci: runCi(labels[i], r.known),
    note: `${r.known.group}, ${num(r.known.temporal.count)} videos`}));
  rulerKey($('progress-key'));
  rulerScale($('progress-unseen'), 'Run');
  runs.forEach((r, i) => { if (r.unseen) rulerRow($('progress-unseen'), {name: labels[i], unseen: true, lstm: r.unseen.temporal, cnn: r.unseen.spatial_auc, ci: runCi(labels[i], r.unseen),
    note: `${testName(r.unseen)}, ${num(r.unseen.temporal.count)} videos`}); });
  const groups = [...new Set(runs.filter(r => r.unseen).map(r => r.unseen.group))];
  $('progress-unseen-note').textContent = groups.length > 1
    ? `Each run's test of fakes made in a way that was kept out of its training. The test changed: ${groups.map(g => runs.filter(r => r.unseen?.group === g).map(r => labels[runs.indexOf(r)]).join(' and ') + ' used ' + g.replace(' (unseen method)', '')).join('; ')}. Compare rows that share a test.`
    : 'Each run’s test of fakes made in a way that was kept out of its training.';

  table('progress-table', ['Run', 'What changed', 'Videos scored', 'ROC-AUC', 'Accuracy', 'F1', 'Fakes caught', 'Real flagged', 'Never-seen test', 'Its ROC-AUC', 'Its fakes caught'],
    runs.map((r, i) => { const k = r.known.temporal, u = r.unseen?.temporal;
      return [labels[i], runChanges(r.experiment || {}, i ? runs[i - 1].experiment || {} : null), `${num(r.scored)} of ${num(r.total)} (${pct(r.scored / r.total, 0)})`,
        dec(k.roc_auc), pct(k.accuracy), dec(k.f1), pct(k.recall), pct(k.false_positive_rate), r.unseen ? testShort(r.unseen) : '–', dec(u?.roc_auc), pct(u?.recall)]; }),
    {numeric: [3, 4, 5, 6, 7, 9, 10], emph: i => i === runs.length - 1});

  // Learning curves: the newest run takes the primary colour; older runs step back through the palette.
  const recent = runs.slice(-3), keys = ['k-lstm', 'k-cnn', 'k-p3'];
  for (const [stage, chart, title] of [['spatial', 'progress-cnn-chart', 'CNN validation ROC-AUC by run'], ['temporal', 'progress-lstm-chart', 'LSTM validation ROC-AUC by run']]) {
    const series = recent.map((r, i) => ({name: labels[runs.indexOf(r)], key: keys[recent.length - 1 - i], markers: true,
      points: (r.histories[stage] || []).map((v, e) => [e + 1, v])})).filter(s => s.points.length);
    const n = Math.max(2, ...series.map(s => s.points.length)), low = Math.min(.9, ...series.flatMap(s => s.points.map(p => p[1])).filter(finite));
    C.lineChart($(chart), {width: 560, height: 300, title, empty: 'No training history saved.',
      x: {min: 1, max: n, label: 'Epoch', ticks: Array.from({length: n}, (_, i) => i + 1), format: v => String(v)},
      y: {min: Math.max(0, Math.floor(low * 10) / 10), max: 1, label: 'Val. ROC-AUC'}, series});
  }
}

function runFact() {
  const fr = $('fact-run'), e = state.experiment, inv = state.inventory;
  fr.append(el('h3', 'This run'));
  const dl = el('dl');
  const add = (k, v) => { if (v === undefined || v === null || v === '') return; dl.append(el('dt', k), el('dd', v)); };
  add('Data', inv ? `${num(inv.selected_videos)} videos, ${num(state.prepared_videos)} usable` : undefined);
  add('Hardware', e?.device ? `${e.device === 'cuda' ? 'GPU' : 'CPU'}${e.amp === 'on' ? ', mixed precision' : ''}` : undefined);
  add('Training', e?.epochs_per_stage ? `${e.epochs_per_stage} epochs per stage, batch ${e.batch_size}` : undefined);
  add('Frames', e?.max_samples ? `${e.max_samples} per video (~${Math.round(e.max_samples / 8)} s)` : undefined);
  add('Augmentation', e?.augment === undefined ? undefined : e.augment ? 'flip, rescale, blur, colour, JPEG' : 'none');
  add('Finished', e?.updated_at && e.phase === 'completed' ? new Date(e.updated_at).toLocaleString() : e?.phase);
  if (dl.children.length) fr.append(dl); else fr.append(el('p', 'Run details appear after the first training run.'));
}

// ---- Test results -----------------------------------------------------------------------------------
function results() {
  const name = $('report-select').value, report = currentReport(), domain = $('domain-select').value, model = $('model-select').value;
  const s = stats(name, report, model, domain), other = stats(name, report, model === 'temporal' ? 'spatial' : 'temporal', domain);
  $('eval-context').textContent = report ? `${report.split === 'external' ? 'Unseen dataset' : 'Held-out test split'}, scored per ${report.unit || 'video'}` : '';
  // Tiles
  $('eval-tiles').replaceChildren();
  const tiles = [['Accuracy', pct(s?.m.accuracy), s ? `${num(s.m.count)} videos` : 'No results yet'],
    ['ROC-AUC', dec(s?.m.roc_auc), s?.ci ? `95% CI ${dec(s.ci[0])} to ${dec(s.ci[1])}` : ''],
    ['F1 score', dec(s?.m.f1), s ? `precision ${pct(s.m.precision, 0)}, recall ${pct(s.m.recall, 0)}` : ''],
    ['False-positive rate', pct(s?.m.false_positive_rate), 'real videos flagged as fake']];
  for (const [label, value, note] of tiles) { const t = el('div', undefined, 'tile'); t.append(el('span', label), el('strong', value), el('small', note)); $('eval-tiles').append(t); }
  // Metric table (both models)
  const lstm = model === 'temporal' ? s : other, cnn = model === 'temporal' ? other : s;
  const row = (label, f) => [label, f(lstm), f(cnn)];
  table('metric-table', ['Metric', 'CNN + LSTM', 'CNN only'], !s ? [] : [
    row('Videos', x => num(x?.m.count)), row('Accuracy', x => pct(x?.m.accuracy)), row('Balanced accuracy', x => pct(x?.m.balanced_accuracy)),
    row('Precision', x => pct(x?.m.precision)), row('Recall (sensitivity)', x => pct(x?.m.recall)), row('Specificity', x => pct(x?.m.specificity)),
    row('F1 score', x => dec(x?.m.f1)), row('Matthews correlation', x => dec(x?.mcc)),
    row('ROC-AUC', x => x ? `${dec(x.m.roc_auc)}${x.ci ? ` (${dec(x.ci[0])}–${dec(x.ci[1])})` : ''}` : '–'),
    row('Average precision', x => dec(x?.curve?.ap)), row('False-positive rate', x => pct(x?.m.false_positive_rate)),
    row('Brier score (lower is better)', x => dec(x?.calib?.brier)), row('Log loss (lower is better)', x => dec(x?.calib?.logloss)),
    row('Calibration error, ECE', x => dec(x?.calib?.ece)), row('Decision threshold', x => dec(x?.m.threshold)),
    row('Answered "uncertain"', x => pct(x?.unsureShare)), row('Accuracy when it answers', x => pct(x?.decidedAccuracy))],
    {numeric: [1, 2]});
  // Confusion matrix
  $('threshold').textContent = s ? `Threshold ${dec(s.m.threshold)}` : '';
  $('confusion').replaceChildren();
  if (s?.m.confusion_matrix) {
    const cm = el('div', undefined, 'cm'), names = ['Real', 'Manipulated'], kinds = [['True negative', 'False positive'], ['False negative', 'True positive']];
    cm.append(el('span', '', 'cm-label'), el('span', 'Predicted real', 'cm-label'), el('span', 'Predicted manipulated', 'cm-label'));
    s.m.confusion_matrix.forEach((r, i) => { cm.append(el('span', `Actually ${names[i].toLowerCase()}`, 'cm-label')); r.forEach((count, j) => { const c = el('div', undefined, `cm-cell${i === j ? '' : ' error'}`); c.append(el('strong', num(count)), el('small', kinds[i][j])); cm.append(c); }); });
    $('confusion').append(cm);
  } else $('confusion').append(el('p', 'Appears after evaluation.', 'empty'));
  // Curves for both models
  const both = ['temporal', 'spatial'].map(k => ({k, s: stats(name, report, k, domain)}));
  C.lineChart($('roc-chart'), {title: 'ROC curve', diagonal: true, x: {min: 0, max: 1, label: 'False-positive rate'}, y: {min: 0, max: 1, label: 'True-positive rate'},
    series: both.map(({k, s: x}) => ({name: modelName(k), key: k === 'temporal' ? 'k-lstm' : 'k-cnn', points: x?.curve?.roc || []})), empty: 'Needs real and manipulated videos.'});
  C.lineChart($('pr-chart'), {title: 'Precision-recall curve', x: {min: 0, max: 1, label: 'Recall'}, y: {min: 0, max: 1, label: 'Precision'},
    series: both.map(({k, s: x}) => ({name: modelName(k), key: k === 'temporal' ? 'k-lstm' : 'k-cnn', points: x?.curve?.pr || []})), empty: 'Needs real and manipulated videos.'});
  $('pr-note').textContent = s?.curve ? `Average precision ${dec(s.curve.ap)} for ${modelName(model)}. ${pct(s.curve.prevalence, 0)} of videos in this group are manipulated, which is what a random guess would score.` : 'Manipulated videos are the positive class.';
  const rules = s ? [{x: s.m.threshold, label: `Threshold ${dec(s.m.threshold, 2)}`}] : [];
  const bands = s?.band ? [{x0: s.band[0], x1: s.band[1]}] : [];
  const extra = s?.band ? [{name: 'Uncertain band', key: 'k-band'}, {name: 'Threshold', key: 'k-thr'}] : [];
  const sweep = s ? C.sweep(s.preds) : [];
  C.lineChart($('sweep-chart'), {title: 'Threshold sweep', x: {min: 0, max: 1, label: 'Threshold'}, y: {min: 0, max: 1, label: 'Score'}, rules, bands, legendExtra: extra,
    series: [['Precision', 'precision', 'k-lstm'], ['Recall', 'recall', 'k-cnn'], ['F1', 'f1', 'k-p3']].map(([n, f, key]) => ({name: n, key, points: sweep.map(r => [r.t, r[f]])}))});
  const bins = C.histogram(s?.preds || [], 20);
  C.binChart($('dist-chart'), {title: 'Score distribution', x: {min: 0, max: 1, label: 'Manipulation score'}, yLabel: 'Videos', bins, rules, bands, legendExtra: extra,
    series: [{name: 'Real', key: 'k-real', values: bins.map(b => b.real)}, {name: 'Manipulated', key: 'k-fake', values: bins.map(b => b.fake)}]});
  C.lineChart($('calib-chart'), {title: 'Reliability diagram', diagonal: true, x: {min: 0, max: 1, label: 'Mean score in bin'}, y: {min: 0, max: 1, label: 'Share manipulated'},
    series: [{name: modelName(model), key: model === 'temporal' ? 'k-lstm' : 'k-cnn', markers: true, points: (s?.calib?.bins || []).map(b => [b.mean, b.frac])}]});
  $('calib-note').textContent = s?.calib ? `ECE ${dec(s.calib.ece)}, Brier ${dec(s.calib.brier)}. Scores are not calibrated probabilities: points off the diagonal show how far a score is from the real share of fakes.` : 'Appears after evaluation.';
  // Paired comparison
  const pr = paired(name, report, domain);
  $('pair').replaceChildren(); $('pair-verdict').textContent = '';
  if (pr) {
    const g = el('div', undefined, 'pair');
    const cell = (n, text, bad) => { const c = el('div', undefined, `cm-cell${bad ? ' error' : ''}`); c.append(el('strong', num(n)), el('small', text)); return c; };
    g.append(el('span', '', 'cm-label'), el('span', 'LSTM right', 'cm-label'), el('span', 'LSTM wrong', 'cm-label'),
      el('span', 'CNN right', 'cm-label'), cell(pr.both, 'both right'), cell(pr.cnn, 'only the CNN right', true),
      el('span', 'CNN wrong', 'cm-label'), cell(pr.lstm, 'only the LSTM right'), cell(pr.neither, 'both wrong', true));
    $('pair').append(g);
    $('pair-verdict').textContent = `On ${num(pr.n)} paired videos, McNemar's exact test gives ${pr.p < .001 ? 'p < 0.001' : `p = ${dec(pr.p)}`}: ${pr.p < .05 ? (pr.lstm > pr.cnn ? 'the LSTM is significantly better' : 'the CNN is significantly better') : 'the difference is not statistically significant'} at the 5% level.`;
  } else $('pair').append(el('p', 'Needs both models evaluated on this group.', 'empty'));
  // All groups for the selected model
  const groups = domainOrder(Object.keys(report?.metrics?.[model] || {}));
  table('group-table', ['Test group', 'Videos', 'ROC-AUC', 'Accuracy', 'Recall', 'False-positive rate', 'F1'], groups.map(d => {
    const m = report.metrics[model][d];
    return [d, num(m.count), barCell(m.roc_auc, dec(m.roc_auc), model === 'temporal' ? 'k-lstm' : 'k-cnn', .5), pct(m.accuracy), pct(m.recall), pct(m.false_positive_rate), dec(m.f1)];
  }), {numeric: [1, 3, 4, 5, 6], emph: i => groups[i] === domain, rowClass: i => isUnseen(report, groups[i]) ? 'unseen' : ''});
  // Most confident mistakes
  const confident = label => (s?.preds || []).filter(p => p.label === label && (p.score >= s.m.threshold) !== (p.label === 1)).sort((a, b) => Math.abs(b.score - s.m.threshold) - Math.abs(a.score - s.m.threshold)).slice(0, 6);
  const wrong = [...confident(1), ...confident(0)];  // six missed fakes and six false alarms
  table('errors-table', ['Video', 'Dataset', 'Actually', 'Score', 'Predicted'], wrong.map(p => [p.video_id, p.dataset, p.label ? 'Manipulated' : 'Real', dec(p.score), p.label ? 'Real (missed fake)' : 'Manipulated (false alarm)']), {numeric: [3]});
  extraResults(domain);
  predictionTable();
  const excluded = (report?.unassessed || []).filter(p => p.dataset === domain || domain === 'All datasets' || (domain.startsWith('FF++') && p.dataset === 'FaceForensics++'));
  const reasons = {};
  for (const p of excluded) { const r = (p.reason || 'Not scored').replace(/:.*/, ''); reasons[r] = (reasons[r] || 0) + 1; }
  $('exclusions').textContent = report ? `${num(s?.m.count)} videos scored. ${excluded.length ? `${num(excluded.length)} in these datasets could not be scored: ${Object.entries(reasons).sort((a, b) => b[1] - a[1]).map(([r, n]) => `${r.toLowerCase()} (${num(n)})`).join(', ')}.` : 'None were excluded.'} ${report.note || ''}` : '';
}

function extraResults(domain) {
  const image = currentReport()?.image_level, m = image?.metrics?.[domain] || image?.metrics?.['All datasets'];
  $('image-tiles').replaceChildren();
  if (m) {
    const group = image.metrics[domain] ? domain : 'All datasets';
    for (const [label, value, note] of [['ROC-AUC', dec(m.site_threshold.roc_auc), m.auc_ci ? `95% CI ${dec(m.auc_ci[0])} to ${dec(m.auc_ci[1])}` : ''],
      ['Accuracy on the site', pct(m.site_threshold.accuracy), `threshold ${dec(image.threshold_site)}, as Try it uses`],
      ['With an image threshold', pct(m.frame_threshold.accuracy), `threshold ${dec(image.threshold_frames)}, chosen on validation crops`],
      ['Face crops', num(m.frames), `from ${num(m.videos)} test videos`]]) {
      const t = el('div', undefined, 'tile'); t.append(el('span', label), el('strong', value), el('small', note)); $('image-tiles').append(t);
    }
    $('image-note').textContent = `${group}. Crops from one video are correlated, so the interval resamples whole videos. Accuracy here is per crop, not per video.`;
  } else { $('image-tiles').append(el('p', 'Saved by evaluations from Run 3 onwards.', 'empty')); $('image-note').textContent = ''; }
  const robust = state.robustness, short = ['Original', 'Q75', 'Q50', 'Q30', 'Q15', '1/2', '1/3', '1/4'];
  const group = robust?.conditions?.[0]?.metrics?.temporal?.[domain] ? domain : 'All datasets';
  const points = model => (robust?.conditions || []).map((c, i) => [i, c.metrics?.[model]?.[group]?.roc_auc]);
  const values = [...points('temporal'), ...points('spatial')].map(p => p[1]).filter(finite);
  C.lineChart($('robust-chart'), {title: 'Robustness to quality loss', empty: 'Saved by runs from Run 3 onwards.',
    x: {min: 0, max: Math.max(1, short.length - 1), label: 'Quality loss (JPEG quality or downscale factor)', ticks: short.map((_, i) => i), format: v => short[v] ?? ''},
    y: {min: values.length ? Math.max(0, Math.floor(Math.min(...values) * 10) / 10) : 0, max: 1, label: 'ROC-AUC'},
    series: [{name: 'CNN + LSTM', key: 'k-lstm', markers: true, points: points('temporal')}, {name: 'CNN only', key: 'k-cnn', markers: true, points: points('spatial')}]});
  $('robust-note').textContent = robust ? `${group}, first ${robust.frames_per_video} face crops per test video, degraded and re-scored at the model's own thresholds.` : 'ROC-AUC after re-compressing or shrinking the test faces.';
}
function predictionTable() {
  const name = $('report-select').value, report = currentReport(), model = $('model-select').value, domain = $('domain-select').value;
  const s = stats(name, report, model, domain);
  const query = $('prediction-search').value.toLowerCase(), filter = $('prediction-filter').value;
  const rows = (s?.preds || []).map(p => {
    const unsure = inBand(p.score, s.band), correct = (p.score >= s.m.threshold) === (p.label === 1);
    return {p, unsure, correct};
  }).filter(r => r.p.video_id.toLowerCase().includes(query) && (filter === 'all' || (filter === 'wrong' && !r.correct) || (filter === 'right' && r.correct) || (filter === 'uncertain' && r.unsure)));
  table('prediction-table', ['Video', 'Dataset', 'Actually', 'Score', 'Site would say', 'Result'], rows.slice(0, shown).map(({p, unsure, correct}) => [
    p.video_id, p.dataset, p.label ? 'Manipulated' : 'Real', dec(p.score),
    unsure ? 'Uncertain' : p.score >= s.m.threshold ? 'Manipulated' : 'Real',
    unsure ? tag('Uncertain', 'warn') : correct ? tag('Correct', 'good') : tag('Wrong', 'bad')]), {numeric: [3]});
  $('more-predictions').hidden = rows.length <= shown;
}

// ---- Training ---------------------------------------------------------------------------------------
function training() {
  const history = state.histories.find(h => h.name === $('history-select').value), epochs = history?.epochs || [];
  const stage = epochs[0]?.stage, best = epochs.reduce((b, e) => (e.validation?.roc_auc ?? -1) > (b?.validation?.roc_auc ?? -1) ? e : b, null);
  const size = {width: 400, height: 300};  // three charts share a row; a narrower canvas keeps the text legible
  const n = Math.max(1, epochs.length), x = {min: 1, max: Math.max(2, n), label: 'Epoch', ticks: epochs.map(e => e.epoch), format: v => String(v)};
  const pts = f => epochs.map(e => [e.epoch, f(e)]);
  const rules = best ? [{x: best.epoch, label: 'Selected'}] : [];
  const lossMax = Math.max(.1, ...epochs.flatMap(e => [e.training_loss, e.validation_loss]).filter(finite));
  C.lineChart($('loss-chart'), {...size, title: 'Loss', x, y: {min: 0, max: +(lossMax * 1.1).toFixed(2), label: 'Loss'}, rules, empty: 'Fills in as epochs finish.',
    series: [{name: 'Training', key: 'k-lstm', markers: true, points: pts(e => e.training_loss)}, {name: 'Validation', key: 'k-cnn', markers: true, points: pts(e => e.validation_loss)}]});
  const aucMin = Math.min(.9, ...epochs.map(e => e.validation?.roc_auc).filter(finite));
  C.lineChart($('auc-chart'), {...size, title: 'Validation ROC-AUC', x, y: {min: Math.max(0, Math.floor(aucMin * 10) / 10), max: 1, label: 'ROC-AUC'}, rules, empty: 'Fills in as epochs finish.',
    series: [{name: 'Validation ROC-AUC', key: 'k-lstm', markers: true, points: pts(e => e.validation?.roc_auc)}]});
  C.lineChart($('prf-chart'), {...size, title: 'Validation precision, recall and F1', x, y: {min: 0, max: 1, label: 'Score'}, rules, empty: 'Fills in as epochs finish.',
    series: [['Precision', 'precision', 'k-lstm'], ['Recall', 'recall', 'k-cnn'], ['F1', 'f1', 'k-p3']].map(([nm, f, key]) => ({name: nm, key, markers: true, points: pts(e => e.validation?.[f])}))});
  $('history-summary').textContent = !epochs.length ? 'No training history saved.' : stage === 'spatial'
    ? `${epochs.length} epochs. Epoch 1 trains only the new classifier head on a frozen ImageNet backbone; from epoch 2 the whole network is fine-tuned. Epoch ${best?.epoch} had the best validation ROC-AUC and was kept.`
    : `${epochs.length} epochs on cached CNN features; only the LSTM and its head train. Epoch ${best?.epoch} had the best validation ROC-AUC and was kept.`;
  table('epoch-table', ['Epoch', 'Samples', 'Train loss', 'Val. loss', 'Train acc.', 'Val. acc.', 'Val. AUC', 'Val. F1'], epochs.map(e => [
    e.epoch, num(e.training_samples), dec(e.training_loss), dec(e.validation_loss), pct(e.training_accuracy), pct(e.validation?.accuracy), dec(e.validation?.roc_auc), dec(e.validation?.f1)]),
    {numeric: [1, 2, 3, 4, 5, 6, 7], emph: i => epochs[i] === best});
  const ab = state.ablation, sd = v => v ? `${dec(v[0])} ± ${dec(v[1])}` : '–';
  table('ablation-table', ['Cell', 'Window', 'Val. ROC-AUC', 'Test ROC-AUC', 'Test F1', 'Unseen method ROC-AUC', ''], (ab?.variants || []).map(v => [
    v.cell.toUpperCase(), `${v.window} frames (${v.seconds} s)`, sd(v.val_auc), sd(v.test_auc_common), sd(v.test_f1_common), sd(v.unseen_auc),
    v.cell === ab.selected.cell && v.window === ab.selected.window ? tag('Best on validation', 'good') : v.cell === ab.deployed.cell && v.window === ab.deployed.window ? tag('Deployed') : '']),
    {numeric: [2, 3, 4, 5]});
  $('ablation-note').textContent = ab ? `Mean ± standard deviation over ${ab.seeds.length} seeds. Chosen on validation only; test scores are on the ${num(ab.common_test_videos)} test videos every window length can score.` : 'Saved by runs from Run 3 onwards.';
  const e = state.experiment || {}, card = $('model-card'); card.replaceChildren();
  const dl = el('dl'); dl.className = 'fact'; const add = (k, v) => { if (v !== undefined && v !== null && v !== '') dl.append(el('dt', k), el('dd', String(v))); };
  const factHolder = el('div', undefined, 'fact'); factHolder.style.padding = '0';
  add('Backbone', 'EfficientNet-B0, ImageNet weights, 224 px face crops');
  add('Temporal model', 'LSTM, 128 hidden units, 16-frame windows at 8 fps, stride 4');
  add('Protocol', e.protocol === 'mixed' ? 'Pooled FF++, Celeb-DF v2 and DFDC' : e.protocol);
  add('Hardware', e.device ? `${e.device === 'cuda' ? 'GPU' : 'CPU'}${e.amp === 'on' ? ', float16 mixed precision' : ''}` : undefined);
  add('Epochs per stage', e.epochs_per_stage); add('Batch size', e.batch_size);
  add('Frames per video', e.max_samples); add('Training crops per video per epoch', e.frames_per_video ?? (e.epochs_per_stage ? 'all' : undefined));
  add('Augmentation', e.augment === undefined ? undefined : e.augment ? 'flip, rescale, blur, colour, JPEG' : 'none');
  add('Self-blended images', e.sbi ? `${Math.round(e.sbi * 100)}% of sampled real crops` : e.protocol ? 'off' : undefined);
  add('Face detector', e.detector === 'blazeface+yunet' ? 'BlazeFace, YuNet where it finds no face' : e.detector ? 'BlazeFace' : undefined);
  add('Sampler', 'balanced across datasets and classes, then videos');
  add('Model selection', 'best validation ROC-AUC');
  factHolder.append(dl); card.append(factHolder);
}

// ---- Data -------------------------------------------------------------------------------------------
function data() {
  const inv = state.inventory;
  $('data-total').textContent = inv ? `${num(inv.selected_videos)} videos from ${Object.keys(inv.datasets || {}).length} datasets` : 'No dataset inventory yet';
  $('prep-summary').textContent = inv ? `${num(state.prepared_videos)} passed face preparation${finite(inv.rejected_videos) ? `; ${num(inv.rejected_videos)} were left out (no usable face, more than one face, or too few frames)` : ''}.` : 'Import datasets to see how they were split.';
  const host = $('split-groups'); host.replaceChildren();
  const entries = inv?.by_dataset ? Object.entries(inv.by_dataset).map(([k, v]) => [...k.split('/'), v]) : Object.entries(inv?.splits || {}).map(([split, v]) => ['All data', split, v]);
  const max = Math.max(1, ...entries.map(([, , v]) => v.real + v.manipulated));
  const datasets = [...new Set(entries.map(([d]) => d))];
  const splitName = {train: 'Training', val: 'Validation', test: 'Test', external: 'External test'};
  for (const dataset of datasets) {
    const group = el('div', undefined, 'split-group'); group.append(el('h3', dataset));
    const rows = el('div', undefined, 'split-rows');
    for (const [, split, v] of entries.filter(([d]) => d === dataset)) {
      const row = el('div', undefined, 'split-row'), stack = el('div', undefined, 'stack');
      const real = el('span', undefined, 'k-real'), fake = el('span', undefined, 'k-fake');
      real.style.width = `${v.real / max * 100}%`; fake.style.width = `${v.manipulated / max * 100}%`;
      real.title = `${num(v.real)} real`; fake.title = `${num(v.manipulated)} manipulated`;
      stack.append(real, fake);
      row.append(el('span', `${splitName[split] || split}: ${num(v.real)} real, ${num(v.manipulated)} fake`), stack, el('span', num(v.real + v.manipulated), 'total'));
      rows.append(row);
    }
    group.append(rows); host.append(group);
  }
  if (!entries.length) host.append(el('p', 'No splits recorded yet.', 'empty'));
  $('protocol').textContent = inv?.protocol || 'Import the datasets to record how they were split.';
  $('protocol-note').textContent = inv?.unseen_method ? `Thresholds are chosen on validation data only. Unseen-method test: ${inv.unseen_method}.` : inv ? 'Related original and manipulated videos stay in the same split. The external set is never used for training or thresholds.' : '';
  $('identity-note').textContent = inv?.identity_limit || '';
  $('data-verification').textContent = inv?.verification || '';
  $('archive-list').replaceChildren();
  for (const a of inv?.archives || []) { const row = el('div'); row.append(el('span', a.name), el('span', finite(a.bytes) ? `${(a.bytes / 1e9).toFixed(2)} GB` : a.type || '', 'muted')); $('archive-list').append(row); }
}

// ---- Try it -----------------------------------------------------------------------------------------
function uploadHint() {
  const frames = state.experiment?.max_samples;
  $('upload-hint').textContent = `JPG, PNG or MP4, up to 200 MB. ${frames ? `The first ~${Math.round(frames / 8)} s of a video is analysed.` : 'The opening seconds of a video are analysed.'}`;
}
function inferenceReady() {
  const online = location.protocol !== 'file:';
  $('analyse').disabled = busy || !online || !state.can_predict || !$('media-file').files.length;
  $('compare').disabled = $('analyse').disabled || !(state.runs || []).some(r => r.model);
  if (!busy && !$('inference-results').dataset.complete) $('inference-status').textContent = !online ? 'Start the dashboard server (python -m frameguard dashboard) to analyse files.' : !state.can_predict ? 'Analysis needs the ML dependencies, the face detector and a trained model.' : 'Your file stays on this computer and is deleted after analysis.';
}
function showVerdict(v, maxFrames) {
  const box = $('verdict'); box.replaceChildren(); box.hidden = !v; if (!v) return;
  box.className = `verdict ${v.label}`;
  box.append(el('strong', {manipulated: 'Likely manipulated', real: 'No manipulation detected', uncertain: 'Uncertain: too close to call', unable_to_assess: 'Unable to assess'}[v.label] || v.label));
  if (finite(v.score)) {
    box.append(el('p', `Score ${dec(v.score)}, threshold ${dec(v.threshold)}. ${v.mode === 'temporal' ? `Average of ${v.units} LSTM windows, scored the same way as the test set.` : `Average of ${v.units} frame score${v.units === 1 ? '' : 's'}; no full 16-frame window.`}`));
    const scale = el('div', undefined, 'score-scale'), track = el('span', undefined, 'track'), cut = el('span', undefined, 'cut'), pin = el('span', undefined, 'pin'), ends = el('div', undefined, 'ends');
    cut.style.left = `${v.threshold * 100}%`; pin.style.left = `${v.score * 100}%`;
    scale.append(track);
    if (v.uncertain_range) { const zone = el('span', undefined, 'zone'); zone.style.left = `${v.uncertain_range[0] * 100}%`; zone.style.width = `${(v.uncertain_range[1] - v.uncertain_range[0]) * 100}%`; scale.append(zone); }
    ends.append(el('span', '0 real'), el('span', '1 manipulated'));
    scale.append(cut, pin, ends); box.append(scale);
  }
  const notes = [];
  if (v.label === 'uncertain') notes.push('On held-out test videos, scores in the shaded range were right only about 70% of the time, so no call is made.');
  if (v.max_faces > 1) notes.push('More than one face appeared; the model was tested on single-face videos only.');
  if (v.mode === 'temporal' && maxFrames) notes.push(`Only the first ${maxFrames} sampled frames (~${Math.round(maxFrames / 8)} s) are scored, as in testing.`);
  if (v.label !== 'unable_to_assess') notes.push('Reliable on deepfakes like those in the training datasets; fakes from other tools are often missed, so "no manipulation detected" is not proof a file is real.');
  if (notes.length) box.append(el('small', notes.join(' ')));
}
function showHeatmaps(maps, video) {
  const box = $('heatmaps'); box.querySelectorAll('img').forEach(img => URL.revokeObjectURL(img.src));
  box.replaceChildren(); box.hidden = !maps.length; if (!maps.length) return;
  const grid = el('div', undefined, 'heatmap-grid');
  for (const m of maps) {
    const figure = el('figure'), img = el('img');
    // A blob: URL, because the page's Content-Security-Policy allows blob: images but not data: ones.
    img.src = URL.createObjectURL(new Blob([Uint8Array.from(atob(m.png), c => c.charCodeAt(0))], {type: 'image/png'})); img.width = img.height = 224; img.alt = `Grad-CAM heatmap for face ${m.track_id + 1}`;
    figure.append(img, el('figcaption', `Face ${m.track_id + 1}${finite(m.timestamp) ? ` at ${m.timestamp.toFixed(1)} s` : ''}: CNN score ${dec(m.spatial_score)}`));
    grid.append(figure);
  }
  box.append(el('h3', 'Where the CNN looked (Grad-CAM)'), grid,
    el('p', `${video ? 'Each map is from the frame where the CNN scored that face highest. ' : ''}Red marks the face regions that raised the CNN's manipulation score most. Each map is scaled to its own peak, so a face with a low score still shows some red. It explains the CNN's ${video ? 'frame score, not the LSTM\'s video verdict' : 'score'}, and is not a map of manipulated pixels.`, 'note'));
}
$('media-file').addEventListener('change', () => {
  if (mediaURL) URL.revokeObjectURL(mediaURL);
  $('media-preview').replaceChildren();
  const file = $('media-file').files[0]; $('file-name').textContent = file?.name || 'No file chosen';
  if (file) {
    mediaURL = URL.createObjectURL(file);
    const preview = document.createElement(file.name.toLowerCase().endsWith('.mp4') ? 'video' : 'img');
    preview.src = mediaURL; if (preview.tagName === 'VIDEO') preview.controls = true; else preview.alt = 'Chosen image';
    $('media-preview').append(preview);
  } else $('media-preview').append(el('span', 'Your file appears here.'));
  selection++; // a response for an earlier selection is discarded when it arrives
  delete $('inference-results').dataset.complete; $('verdict').hidden = $('inference-chart').hidden = true; showHeatmaps([]);
  $('inference-results').replaceChildren(el('p', 'Choose a file and select Analyse to see a result.', 'empty'));
  if (busy) $('inference-status').textContent = 'Finishing the previous file; its result will not be shown.';
  inferenceReady();
  $('compare-results').replaceChildren(el('p', 'Select Compare every run to score this file with each run.', 'empty')); $('compare-truth').textContent = $('compare-note').textContent = '';
});
$('analyse').addEventListener('click', async () => {
  const file = $('media-file').files[0]; if (!file || !state.can_predict || busy) return;
  if (file.size > 200 * 1024 * 1024) { $('inference-status').textContent = 'This file is over 200 MB. Use the command-line predictor for larger videos.'; return; }
  busy = true; inferenceReady(); $('analyse').textContent = 'Analysing'; $('inference-status').textContent = 'Finding and scoring faces. Videos can take a minute.';
  const mine = selection;
  try {
    const query = new URLSearchParams({name: file.name, checkpoint: $('checkpoint-select').value, heatmaps: '1'});
    const response = await fetch(`/api/predict?${query}`, {method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body: file});
    const result = await response.json(); if (mine !== selection) return;
    if (!response.ok) throw new Error(result.error || 'Analysis failed');
    showVerdict(result.verdict, result.max_frames);
    const v = result.verdict, margin = v?.uncertain_range ? logit(v.uncertain_range[1]) - logit(v.threshold) : 0;
    const assess = (score, threshold) => Math.abs(logit(Math.min(1 - 1e-7, Math.max(1e-7, score))) - logit(threshold)) < margin ? 'Uncertain' : score >= threshold ? 'Manipulated' : 'Real';
    const tracks = new Map();
    for (const record of result.records) for (const face of record.faces) {
      const t = tracks.get(face.track_id) || {frames: 0, windows: [], spatial: [], threshold: face.threshold};
      t.frames++;
      if (face.mode === 'temporal') { t.windows.push([record.timestamp, face.score]); t.threshold = face.threshold; } else t.spatial.push(face.score);
      tracks.set(face.track_id, t);
    }
    const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
    table('inference-results', ['Face', 'Frames', 'LSTM windows', 'Mean score', 'Threshold', 'Assessment'], [...tracks].map(([id, t]) => {
      const score = t.windows.length ? mean(t.windows.map(p => p[1])) : mean(t.spatial);
      return [`Face ${id + 1}`, num(t.frames), t.windows.length ? num(t.windows.length) : '–', dec(score), dec(t.threshold), assess(score, t.threshold)];
    }), {numeric: [1, 2, 3, 4]});
    showHeatmaps(result.heatmaps || [], /\.mp4$/i.test(file.name));
    $('inference-results').dataset.complete = 'true';
    $('inference-status').textContent = tracks.size ? `Done. ${tracks.size} face${tracks.size > 1 ? 's' : ''} scored.` : 'No usable face was found, so the file could not be assessed.';
    const timelines = [...tracks].filter(([, t]) => t.windows.length).slice(0, 2);
    $('inference-chart').hidden = !timelines.length;
    if (timelines.length) {
      const xMax = Math.max(1, ...timelines.flatMap(([, t]) => t.windows.map(p => p[0]))), threshold = timelines[0][1].threshold;
      C.lineChart($('inference-chart'), {title: 'Score per LSTM window', x: {min: 0, max: xMax, label: 'Seconds'}, y: {min: 0, max: 1, label: 'Manipulation score'},
        series: [...timelines.map(([id, t], i) => ({name: `Face ${id + 1}`, key: i ? 'k-cnn' : 'k-lstm', markers: t.windows.length < 30, points: t.windows})),
          {name: 'Decision threshold', key: 'k-thr', points: [[0, threshold], [xMax, threshold]]}]});
    }
  } catch (error) { if (mine === selection) $('inference-status').textContent = error.message; }
  finally { busy = false; $('analyse').textContent = 'Analyse'; inferenceReady(); }
});

// ---- Shell: selects, notice, routing, refresh, theme, export ---------------------------------------
// ---- Run comparer: one file scored by every saved run, next to the answer and score in its saved test report ----
const fileStem = name => name.replace(/\.(mp4|png|jpe?g)$/i, '');
const reportStem = key => fileStem(key.slice(key.indexOf('|') + 1).replaceAll('/', '_'));
const callTag = label => el('span', {manipulated: 'Manipulated', real: 'Real', uncertain: 'Too close to call', unable_to_assess: 'No face found'}[label] || label,
  `tag ${{manipulated: 'bad', real: 'good', uncertain: 'warn'}[label] || ''}`);
// The saved test-report entry for a file named after its video ID (e.g. Deepfakes_009_027.mp4 for Deepfakes/009_027).
function reportEntry(run, stem) {
  for (const test of [run.known, run.unseen].filter(Boolean)) {
    const p = test.predictions.find(([, , key]) => reportStem(key) === stem);
    if (p) return {label: p[0], score: p[1], key: p[2], threshold: test.temporal.threshold};
  }
  return null;
}
function knownAnswer(stem) {
  for (const run of state.runs || []) { const p = reportEntry(run, stem); if (p) return {label: p.label, source: p.key.replace('|', ' test video ')}; }
  const fake = /^(Deepfakes|Face2Face|FaceSwap|NeuralTextures|FaceShifter|Celeb-synthesis)_/.test(stem), real = /^(original|Celeb-real|YouTube-real)_/.test(stem);
  return fake || real ? {label: fake ? 1 : 0, source: 'its dataset folder', untested: true} : null;
}
function compareTable(rows, truth, video) {
  table('compare-results', ['Run', 'Trained on', 'Verdict', 'Score against threshold', 'Score', 'Threshold', 'Right?', 'Saved test report'], rows.map(({run, label, v, report}) => {
    const scale = el('div', undefined, 'score-scale mini');
    if (finite(v?.score)) { const track = el('span', undefined, 'track'), cut = el('span', undefined, 'cut'), pin = el('span', undefined, 'pin'); cut.style.left = `${v.threshold * 100}%`; pin.style.left = `${v.score * 100}%`; scale.append(track, cut, pin); }
    const call = v?.label === 'manipulated' ? 1 : v?.label === 'real' ? 0 : null;
    const right = !truth ? '–' : call === null ? el('span', 'No call', 'tag warn') : call === truth.label ? el('span', 'Right', 'tag good') : el('span', 'Wrong', 'tag bad');
    const saved = !video ? '–' : report ? `${dec(report.score)} (${report.score >= report.threshold ? 'manipulated' : 'real'})` : 'Not in its test set';
    const trained = `${runChanges(run.experiment)}${run.experiment?.sbi ? ', self-blended images' : ''}`;
    return [label, trained, v ? callTag(v.label) : 'Scoring…', scale, finite(v?.score) ? dec(v.score) : '–', finite(v?.threshold) ? dec(v.threshold) : '–', right, saved];
  }), {numeric: [4, 5]});
}
$('compare').addEventListener('click', async () => {
  const file = $('media-file').files[0]; if (!file || !state.can_predict || busy) return;
  const labels = runLabels(state.runs), runs = state.runs.map((run, i) => ({run, label: labels[i]})).filter(r => r.run.model);
  const stem = fileStem(file.name), video = /\.mp4$/i.test(file.name), truth = knownAnswer(stem);
  $('compare-truth').textContent = !truth ? 'This file is not one of the saved test videos, so there is no known answer to check against.'
    : `Known answer: ${truth.label ? 'manipulated' : 'real'} (from ${truth.source}).${truth.untested ? ' No run tested on it, so a run may have trained on it.' : ''}`;
  $('compare-note').textContent = video ? 'Saved test report: the score the same run gave this video when it was evaluated. A live score can differ slightly if a face is found in different frames.' : 'Saved test reports score whole videos, so an image has no saved score; a single image is scored by the CNN only.';
  const rows = runs.map(r => ({...r, v: null, report: reportEntry(r.run, stem)}));
  busy = true; inferenceReady(); compareTable(rows, truth, video);
  const mine = selection;
  let message = `Done. ${rows.length} runs compared.`;
  try {
    for (const [i, row] of rows.entries()) {
      $('inference-status').textContent = `Scoring with ${row.label} (${i + 1} of ${rows.length}).${video ? ' Videos can take a minute.' : ''}`;
      const response = await fetch(`/api/predict?${new URLSearchParams({name: file.name, run: row.run.name})}`, {method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body: file});
      const result = await response.json(); if (mine !== selection) return;
      if (!response.ok) throw new Error(`${row.label}: ${result.error || 'Analysis failed'}`);
      row.v = result.verdict; compareTable(rows, truth, video);
    }
  } catch (error) { message = error.message; }
  finally { busy = false; inferenceReady(); if (mine === selection) $('inference-status').textContent = message; }
});

function selectOptions(select, options, empty) {
  const previous = select.value; select.replaceChildren();
  if (!options.length) { select.append(new Option(empty, '')); select.disabled = true; return; }
  select.disabled = false; options.forEach(([value, label]) => select.append(new Option(label, value)));
  if (options.some(([value]) => value === previous)) select.value = previous;
}
function domainOptions() { selectOptions($('domain-select'), domainOrder(Object.keys(currentReport()?.metrics?.temporal || {})).map(d => [d, d]), 'No evaluated group'); }
function notice() {
  const n = $('notice'), e = state.experiment, missing = Object.entries(state.dependencies || {}).filter(([, ok]) => !ok).map(([k]) => k);
  n.removeAttribute('data-tone');
  if (state.warnings?.length) { n.dataset.tone = 'bad'; n.textContent = `Some result files could not be read: ${state.warnings.join('; ')}`; }
  else if (e && e.phase !== 'completed') {
    const phases = {preparing_faces: 'Preparing face crops', training_spatial: 'Training the CNN', caching_features: 'Caching CNN features', training_temporal: 'Training the LSTM', evaluating_internal: 'Evaluating the test set', evaluating_external: 'Evaluating the external set', failed: 'The run stopped with an error'};
    if (e.phase === 'failed') n.dataset.tone = 'bad';
    n.textContent = `${phases[e.phase] || e.phase}. Last update ${new Date(e.updated_at).toLocaleString()}. ${e.error || ''}`;
  } else if (missing.length && state.reports.length) n.textContent = `Saved results are shown. Analysing new files needs: ${missing.join(', ')}.`;
  else if (!state.reports.length) n.textContent = 'No results saved yet. Charts fill in from completed training and evaluation; nothing here is example data.';
  else n.textContent = 'Every number on this page comes from the saved evaluation report. Thresholds were chosen on validation data, never on the test set.';
}
const pages = {summary: 'Summary', progress: 'Progress', results: 'Test results', training: 'Training', data: 'Data', try: 'Try it'};
function route() {
  const page = Object.hasOwn(pages, location.hash.slice(1)) ? location.hash.slice(1) : 'summary';
  document.querySelectorAll('.page').forEach(p => { p.hidden = p.id !== page; });
  document.querySelectorAll('.tabs a').forEach(a => { if (a.dataset.page === page) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  document.title = `${pages[page]}: FrameGuard results`;
}
function render() {
  selectOptions($('report-select'), sortedReports().map(r => [r.name, r.report.split === 'external' ? `${r.name} (unseen dataset)` : r.name]), 'No evaluations yet');
  domainOptions();
  selectOptions($('history-select'), state.histories.map(h => [h.name, h.epochs[0]?.stage === 'temporal' ? 'LSTM (stage B)' : h.epochs[0]?.stage === 'spatial' ? 'CNN (stage A)' : h.name]), 'No training history yet');
  selectOptions($('checkpoint-select'), [...(state.checkpoints || [])].sort((a, b) => (b === 'temporal.pt') - (a === 'temporal.pt')).map(c => [c, c === 'temporal.pt' ? 'CNN + LSTM (temporal.pt, recommended)' : c === 'spatial.pt' ? 'CNN only (spatial.pt)' : c]), 'No trained model');
  notice(); summary(); progress(); results(); training(); data(); uploadHint(); inferenceReady();
}
async function refresh() {
  if (location.protocol === 'file:') { $('connection').textContent = 'Offline snapshot'; $('updated').textContent = 'To update this snapshot, run python -m frameguard dashboard --export'; return; }
  try {
    const response = await fetch('/api/state', {cache: 'no-store'}); if (!response.ok) throw new Error('unavailable');
    const text = await response.text();
    $('connection').textContent = 'Live'; $('connection').dataset.state = 'live';
    $('updated').textContent = `Checked ${new Date().toLocaleTimeString()}, refreshes every 15 s`;
    if (text !== stateText) { stateText = text; state = JSON.parse(text); cache.clear(); render(); }
  } catch { $('connection').textContent = 'Server stopped'; $('connection').dataset.state = 'down'; $('updated').textContent = 'Showing the last loaded results.'; }
}
function download(name, content, type) { const url = URL.createObjectURL(new Blob([content], {type})); const a = el('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); }
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $('theme').textContent = theme === 'dark' ? 'Light' : 'Dark';
  try { localStorage.setItem('frameguard-theme-v2', theme); } catch { /* storage unavailable: theme lasts for this visit */ }
}
let storedTheme = null;
// Dark is the designed default; the key changed with the redesign so an earlier automatic "light" is not reused.
try { storedTheme = localStorage.getItem('frameguard-theme-v2'); } catch { storedTheme = null; }
setTheme(storedTheme || 'dark');
$('theme').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
$('report-select').addEventListener('change', () => { domainOptions(); shown = 50; results(); });
['domain-select', 'model-select'].forEach(id => $(id).addEventListener('change', () => { shown = 50; results(); }));
$('history-select').addEventListener('change', training);
$('prediction-search').addEventListener('input', () => { shown = 50; predictionTable(); });
$('prediction-filter').addEventListener('change', () => { shown = 50; predictionTable(); });
$('more-predictions').addEventListener('click', () => { shown += 50; predictionTable(); });
$('refresh').addEventListener('click', refresh);
$('export').addEventListener('click', () => download('frameguard-results.json', JSON.stringify(state, null, 2), 'application/json'));
document.querySelectorAll('[data-save-chart]').forEach(button => button.addEventListener('click', () => {
  const svg = document.getElementById(button.dataset.saveChart)?.querySelector('svg');
  if (svg) download(`frameguard-${button.dataset.saveChart}.svg`, C.snapshot(svg), 'image/svg+xml');
}));
window.addEventListener('hashchange', route);
// Intro: CSS times it and hides it on its own; this draws the turning head, decodes the caption,
// removes the overlay afterwards, and lets a click or key skip it.
const intro = $('intro');
if (intro) {
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const skip = () => intro.classList.add('skipped');
  intro.addEventListener('animationend', event => { if (event.target === intro) intro.remove(); });
  intro.addEventListener('click', skip);
  document.addEventListener('keydown', event => { if (intro.isConnected && ['Escape', 'Enter', ' '].includes(event.key)) { event.preventDefault(); skip(); } });
  drawHead($('intro-mesh'), window.FRAMEGUARD_FACE, still);
  const caption = $('intro-caption'), text = caption.textContent;
  if (!still) { caption.textContent = ''; setTimeout(() => decode(caption, text, 1100), 1900); }
}

// Hollow wireframe head acted out as a detection: a tracker locks on, a scan sweeps down, the swapped
// inner face and its blend seam show up in magenta behind the scan line, then the verdict and a glitch.
function drawHead(canvas, mesh, still) {
  if (!canvas || !mesh) return;
  const ctx = canvas.getContext('2d'), n = mesh.v.length / 3, proj = new Float32Array(n * 3), levels = 6;
  const swap = new Uint8Array(n); mesh.swap.forEach(i => { swap[i] = 1; });
  const font = getComputedStyle(document.documentElement).getPropertyValue('--mono').trim() || 'monospace';
  const cyan = '45, 226, 255', pink = '255, 42, 109';
  let start;
  const frame = time => {
    if (!canvas.isConnected) return;
    start ??= time;
    const t = still ? 6 : (time - start) / 1000;
    const dpr = Math.min(2, devicePixelRatio || 1), w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
    // One slow turn that keeps the face in view for the whole intro.
    const a = still ? 0.45 : -1 + t * 0.36, b = 0.16, size = Math.min(w * 0.42, h * 0.25), cx = w / 2, cy = h * 0.37;
    const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = mesh.v[i * 3], y = mesh.v[i * 3 + 1], z = mesh.v[i * 3 + 2];
      const x1 = x * ca + z * sa, z1 = -x * sa + z * ca, y2 = y * cb - z1 * sb, z2 = y * sb + z1 * cb, f = 3 / (3 - z2);
      const px = cx + x1 * size * f, py = cy - y2 * size * f;
      proj[i * 3] = px; proj[i * 3 + 1] = py; proj[i * 3 + 2] = z2;
      if (i < mesh.face) { left = Math.min(left, px); right = Math.max(right, px); top = Math.min(top, py); bottom = Math.max(bottom, py); }
    }
    left -= 14; right += 14; top -= 14; bottom += 14;
    const scan = Math.max(0, Math.min(1, (t - 1.2) / 2)), scanY = top + scan * (bottom - top), verdict = t >= 3.3;
    const tick = Math.floor(t * 12), burst = verdict && !still && tick % 9 < 1, dx = burst ? (tick % 2 ? 7 : -7) : 0;
    // Edges by kind (0 back shell, 1 face, 2 swapped face, 3 blend seam) and depth level, one stroke call each.
    const paths = Array.from({length: levels * 4}, () => new Path2D());
    for (let k = 0; k < mesh.e.length; k += 2) {
      const i = mesh.e[k], j = mesh.e[k + 1], d = (proj[i * 3 + 2] + proj[j * 3 + 2]) / 2;
      const level = Math.max(0, Math.min(levels - 1, Math.floor((d + 0.8) / 1.6 * levels)));
      const revealed = (proj[i * 3 + 1] + proj[j * 3 + 1]) / 2 < scanY, inner = swap[i] + swap[j];
      const kind = i >= mesh.face ? 0 : !revealed || !inner ? 1 : inner === 2 ? 2 : 3;
      paths[kind * levels + level].moveTo(proj[i * 3], proj[i * 3 + 1]); paths[kind * levels + level].lineTo(proj[j * 3], proj[j * 3 + 1]);
    }
    ctx.globalCompositeOperation = 'lighter';
    const stroke = (kind, color, gain, width, shift = 0) => {
      ctx.lineWidth = width; ctx.translate(shift, 0);
      for (let level = 0; level < levels; level++) {
        ctx.strokeStyle = `rgba(${color}, ${((0.05 + 0.75 * (level / (levels - 1)) ** 1.5) * gain).toFixed(3)})`; ctx.stroke(paths[kind * levels + level]);
      }
      ctx.translate(-shift, 0);
    };
    stroke(0, cyan, 0.4, 0.8); stroke(1, cyan, 1, 0.8);
    if (burst) { stroke(2, cyan, 0.6, 0.8, -dx); stroke(3, cyan, 0.6, 1.4, -dx); }
    stroke(2, pink, 1, 0.8, dx); stroke(3, pink, verdict ? 2.4 : 1.6, 1.4, dx);
    ctx.fillStyle = 'rgba(160, 240, 255, 0.7)';
    for (let i = 0; i < mesh.face; i += 4) if (proj[i * 3 + 2] > 0.1) ctx.fillRect(proj[i * 3] - 0.9, proj[i * 3 + 1] - 0.9, 1.8, 1.8);
    ctx.globalCompositeOperation = 'source-over';
    if (t >= 0.6) {
      // Tracker: corner brackets that snap in from slightly larger, a scan line, a progress bar and the verdict.
      const grow = Math.max(0, 1 - (t - 0.6) / 0.25) * 18, color = verdict ? pink : cyan;
      const x0 = left - grow, y0 = top - grow, x1 = right + grow, y1 = bottom + grow, arm = Math.min(x1 - x0, y1 - y0) * 0.14;
      ctx.strokeStyle = `rgb(${color})`; ctx.lineWidth = 1.6; ctx.beginPath();
      for (const [x, y, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) { ctx.moveTo(x + sx * arm, y); ctx.lineTo(x, y); ctx.lineTo(x, y + sy * arm); }
      ctx.stroke();
      if (verdict && t < 3.7) { ctx.fillStyle = `rgba(${pink}, ${(0.16 * (1 - (t - 3.3) / 0.4)).toFixed(3)})`; ctx.fillRect(x0, y0, x1 - x0, y1 - y0); }
      if (scan > 0 && scan < 1) {
        const glow = ctx.createLinearGradient(0, scanY - 26, 0, scanY);
        glow.addColorStop(0, `rgba(${cyan}, 0)`); glow.addColorStop(1, `rgba(${cyan}, 0.22)`);
        ctx.fillStyle = glow; ctx.fillRect(x0, scanY - 26, x1 - x0, 26); ctx.fillStyle = `rgb(${cyan})`; ctx.fillRect(x0, scanY, x1 - x0, 1.5);
      }
      ctx.font = `600 12px ${font}`; ctx.textBaseline = 'bottom'; ctx.fillStyle = `rgb(${color})`;
      ctx.textAlign = 'left'; ctx.fillText('FACE_01', x0, y0 - 8);
      ctx.textAlign = 'right'; ctx.fillText(verdict ? 'DEEPFAKE' : scan > 0 ? `SCANNING ${Math.round(scan * 100)}%` : 'TRACKING', x1, y0 - 8);
      ctx.fillStyle = `rgba(${color}, 0.25)`; ctx.fillRect(x0, y1 + 8, x1 - x0, 3); ctx.fillStyle = `rgb(${color})`; ctx.fillRect(x0, y1 + 8, (x1 - x0) * scan, 3);
      if (verdict) { ctx.textBaseline = 'top'; ctx.textAlign = 'left'; ctx.fillText('blend boundary found', x0, y1 + 18); }
    }
    if (!still) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

// "Decrypting" text: settled characters from the left, random glyphs ahead of them.
function decode(el, text, ms) {
  const glyphs = '01<>/[]{}#*+=?', start = performance.now();
  el.classList.add('on');
  const step = now => {
    const shown = Math.floor(Math.min(1, (now - start) / ms) * text.length);
    el.textContent = text.slice(0, shown) + Array.from(text.slice(shown, shown + 8), c => c === ' ' ? ' ' : glyphs[Math.floor(Math.random() * glyphs.length)]).join('');
    if (shown < text.length && el.isConnected) requestAnimationFrame(step); else el.textContent = text;
  };
  requestAnimationFrame(step);
}
stateText = JSON.stringify(state);
route(); render(); refresh();
if (location.protocol !== 'file:') setInterval(refresh, 15000);
