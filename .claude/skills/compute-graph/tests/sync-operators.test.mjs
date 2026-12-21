import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const script = fileURLToPath(new URL('../scripts/sync-operators.mjs', import.meta.url));
const open = '<!-- math-ops:begin rmsnorm -->';
const close = '<!-- math-ops:end -->';

function report(t, text) {
  const dir = mkdtempSync(join(tmpdir(), 'graph-sync-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, 'report.html');
  writeFileSync(path, text);
  return {
    read: () => readFileSync(path, 'utf8'),
    run(...args) {
      const result = spawnSync(process.execPath, [script, path, ...args], { encoding: 'utf8' });
      if (result.error) throw result.error;
      return result.status;
    }
  };
}

for (const [name, text] of Object.entries({
  absent: '<h2>KEEP</h2>',
  missingEnd: open,
  missingBegin: close,
  reversed: close + open,
  nested: open + '\n<h2>KEEP</h2>\n<!-- math-ops:begin silu -->\n' + close,
  duplicateEnd: open + close + close,
  duplicatePair: open + close + open + close,
  malformed: open + '<!-- math-ops:begin -->' + close,
  unknown: open.replace('rmsnorm', 'unknown') + close,
  duplicateId: open.replace('rmsnorm', 'rmsnorm rmsnorm') + close
})) {
  test(name + ' fails without modifying the report', t => {
    const file = report(t, text);
    for (const args of [[], ['--check']]) {
      assert.equal(file.run(...args), 1);
      assert.equal(file.read(), text);
    }
  });
}

test('sync preserves surrounding content and check detects drift without writing', t => {
  const text = 'before\n' + open.replace('rmsnorm', 'silu rmsnorm') + '\nstale\n' + close + '\nafter';
  const file = report(t, text);
  assert.equal(file.run('--check'), 1);
  assert.equal(file.read(), text);
  assert.equal(file.run(), 0);
  const synced = file.read();
  assert.ok(synced.startsWith('before\n') && synced.endsWith('\nafter'));
  assert.deepEqual([...synced.matchAll(/<template data-op="([^"]+)"/g)].map(m => m[1]), ['silu', 'rmsnorm']);
  assert.equal(file.run('--check'), 0);
  assert.equal(file.run(), 0);
  assert.equal(file.read(), synced);
});
