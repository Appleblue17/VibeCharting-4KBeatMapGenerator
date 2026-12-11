import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { analyzeEtternaFromText } from '../../.tmp/osumania_map_analyser/ManiaMapAnalyser by Leo_Black/js/ett/index.js';

const rows = [];
for (const source of ['human', 'ours', 'mapper']) {
  const root = join('exports/blind_v5', source);
  if (!existsSync(root)) continue;
  for (const song of readdirSync(root).sort()) {
    const dir = join(root, song);
    const files = readdirSync(dir).filter((f) => f.endsWith('.osu'));
    for (const file of files) {
      const text = readFileSync(join(dir, file), 'utf8');
      const result = await analyzeEtternaFromText(text, { etternaVersion: '0.72.3' });
      const v = result.values;
      rows.push([source, song, v.Overall, v.Stream, v.Jumpstream, v.Handstream, v.Stamina, v.JackSpeed, v.Chordjack, v.Technical]);
    }
  }
}
const header = 'source,song,Overall,Stream,Jumpstream,Handstream,Stamina,JackSpeed,Chordjack,Technical';
writeFileSync('exports/blind_v5/msd_human_ours.csv', header + '\n' + rows.map((r) => r.map((x) => typeof x === 'number' ? x.toFixed(4) : x).join(',')).join('\n') + '\n');
console.log('rows', rows.length);
