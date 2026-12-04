// Compare two evaluation reports on the test videos both scored: CNN + LSTM ROC-AUC per group, with a paired bootstrap.
// Usage: node scripts/compare_runs.cjs <older mixed-test.json> <newer mixed-test.json>
const fs = require('fs');
const path = require('path');
const C = require(path.join(__dirname, '..', 'dashboard', 'charts.js'));

const [before, after] = process.argv.slice(2, 4).map(p => JSON.parse(fs.readFileSync(p, 'utf8')));
const groups = ['All datasets', 'FaceForensics++', 'Celeb-DF-v2', 'DFDC', 'FF++ FaceShifter (unseen method)'];
const key = p => `${p.dataset}|${p.video_id}`;

for (const group of groups) {
  const older = new Map(before.temporal_predictions.filter(p => p.domains.includes(group)).map(p => [key(p), p]));
  const pairs = after.temporal_predictions.filter(p => p.domains.includes(group) && older.has(key(p))).map(p => [older.get(key(p)), p]);
  const r = C.pairedAucDelta(pairs);
  console.log(`${group}: ${r.count} videos, ROC-AUC ${r.before.toFixed(4)} -> ${r.after.toFixed(4)}, ` +
    `difference ${r.delta.toFixed(4)} (95% interval ${r.ci[0].toFixed(4)} to ${r.ci[1].toFixed(4)})`);
}
