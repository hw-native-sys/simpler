import {readFileSync, writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {placementEngine} from '../assets/ledger.mjs';
import {mountPlacement} from '../assets/view.mjs';

export function report(spec) {
  const css = readFileSync(new URL('../assets/view.css', import.meta.url), 'utf8');
  const engine = placementEngine();
  engine.analyze(spec);
  const data = JSON.stringify(JSON.stringify(spec)).replaceAll('<','\\u003c');
  return `<!doctype html>
<html lang="${spec.lang==='zh'?'zh':'en'}">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${spec.lang==='zh'?'权重摆放':'Weight placement'}</title>
<style>${css}</style>
<main id="placement"></main>
<script type="module">
${placementEngine}
${mountPlacement}
mountPlacement(document.getElementById('placement'), JSON.parse(${data}), placementEngine(), {standalone:true});
</script></html>`;
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const [, , input, output] = process.argv;
  if (!input || !output) throw new Error('Usage: node scripts/report.mjs plan.json output.html');
  writeFileSync(output, report(JSON.parse(readFileSync(input, 'utf8'))), {flag:'wx'});
}
