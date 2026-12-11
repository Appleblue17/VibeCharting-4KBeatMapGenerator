import { existsSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { analyzeEtternaFromText } from '../../.tmp/osumania_map_analyser/ManiaMapAnalyser by Leo_Black/js/ett/index.js';

const root = process.argv[2] || 'exports/eval30';
const out = process.argv[3] || 'exports/eval30/msd.csv';
const rows = [];
function walk(dir) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p);
    else if (name.endsWith('.osu')) rows.push(p);
  }
}
for (const source of ['human', 'ours', 'mapper']) {
  const dir = join(root, source);
  if (existsSync(dir)) walk(dir);
}
const outRows = [];
for (const path of rows) {
  const text = readFileSync(path, 'utf8');
  try {
    const result = await analyzeEtternaFromText(text, { etternaVersion: '0.72.3' });
    const v = result.values;
    outRows.push([relative(root, path), v.Overall, v.Stream, v.Jumpstream, v.Handstream, v.Stamina, v.JackSpeed, v.Chordjack, v.Technical]);
  } catch (err) {
    console.error('FAILED', path, err.message);
  }
}
writeFileSync(out, 'path,Overall,Stream,Jumpstream,Handstream,Stamina,JackSpeed,Chordjack,Technical\n' + outRows.map(r => r.map(x => typeof x === 'number' ? x.toFixed(4) : x).join(',')).join('\n') + '\n');
console.log('wrote', out, 'rows', outRows.length);
