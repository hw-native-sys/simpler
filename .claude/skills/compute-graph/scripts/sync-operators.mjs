import { readFile, writeFile } from 'node:fs/promises';

const [path, mode] = process.argv.slice(2);
if (!path || process.argv.length > 4 || (mode !== undefined && mode !== '--check')) {
  throw new Error('Usage: node sync-operators.mjs page.html [--check]');
}
const library = await readFile(new URL('../assets/operators.html', import.meta.url), 'utf8');
const page = await readFile(path, 'utf8');
// Count marker starts separately. A paired regex alone can span a missing end.
const markers = [...page.matchAll(/<!--\s*math-ops\b/gi)];
const begin = /^<!-- math-ops:begin ([a-z0-9_-]+(?: +[a-z0-9_-]+)*) -->/;
const end = '<!-- math-ops:end -->';
const first = markers[0]?.index;
const last = markers[1]?.index;
const header = begin.exec(page.slice(first));
if (markers.length !== 2 || !header || !page.startsWith(end, last)) {
  throw new Error('Expected exactly one ordered math-ops begin and end marker');
}
const original = page.slice(first, last + end.length);
const ids = header[1].split(/ +/);
if (new Set(ids).size !== ids.length) throw new Error('Duplicate operator in selection');

const templates = new Map();
for (const [html, id] of library.matchAll(/<template data-op="([\w-]+)" data-title="[^"]+"[^>]*>[\s\S]*?<\/template>/g)) {
  if (templates.has(id)) throw new Error('Duplicate operator: ' + id);
  templates.set(id, html);
}
const blocks = ids.map(id => {
  if (!templates.has(id)) throw new Error('Unknown operator: ' + id);
  return templates.get(id);
});
const updated = [
  '<!-- math-ops:begin ' + ids.join(' ') + ' -->',
  ...blocks,
  '<!-- math-ops:end -->'
].join('\n');
if (original !== updated) {
  if (mode === '--check') throw new Error('Embedded operator graphs are out of date');
  await writeFile(path, page.replace(original, () => updated));
}
console.log(ids.join(', '));
