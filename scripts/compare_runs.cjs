// Compare two evaluation reports on the test videos both scored: CNN + LSTM ROC-AUC per group, with a paired bootstrap.
// Usage: node scripts/compare_runs.cjs <older mixed-test.json> <newer mixed-test.json>
const fs = require('fs');
const path = require('path');
const C = require(path.join(__dirname, '..', 'dashboard', 'charts.js'));

const [before, after] = process.argv.slice(2, 4).map(p => JSON.parse(fs.readFileSync(p, 'utf8')));
const groups = ['All datasets', 'FaceForensics++', 'Celeb-DF-v2', 'DFDC', 'FF++ FaceShifter (unseen method)'];
const key = p => `${p.dataset}|${p.video_id}`;
let seed = 11;
const random = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;

for (const group of groups) {
  const older = new Map(before.temporal_predictions.filter(p => p.domains.includes(group)).map(p => [key(p), p]));
  const pairs = after.temporal_predictions.filter(p => p.domains.includes(group) && older.has(key(p))).map(p => [older.get(key(p)), p]);
  const diffs = [];
  for (let r = 0; r < 2000; r++) {
    const sample = Array.from({length: pairs.length}, () => pairs[Math.floor(random() * pairs.length)]);
    const a = C.auc(sample.map(x => x[0])), b = C.auc(sample.map(x => x[1]));
    if (a !== null && b !== null) diffs.push(b - a);
  }
  diffs.sort((x, y) => x - y);
  const a = C.auc(pairs.map(x => x[0])), b = C.auc(pairs.map(x => x[1]));
  const low = diffs[Math.floor(diffs.length * .025)], high = diffs[Math.ceil(diffs.length * .975) - 1];
  console.log(`${group}: ${pairs.length} videos, ROC-AUC ${a.toFixed(4)} -> ${b.toFixed(4)}, ` +
    `difference ${(b - a).toFixed(4)} (95% interval ${low.toFixed(4)} to ${high.toFixed(4)})`);
}
