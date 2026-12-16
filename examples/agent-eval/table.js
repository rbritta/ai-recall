'use strict';
// The README's agent table, from the recordings: replays every target and counts what its answers did.
//
//   node table.js            prints the table
//   node table.js --check    fails when README.md does not show this table (CI runs it)
//
// passes: attempts that passed every check. cites its source: attempts whose `cites ...` checks all
// passed, among the attempts that have one. facts right: attempts whose other checks (the facts, the
// judge's rubric) all passed, among those that have any. searches: `search` calls per attempt.

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const ROWS = [
  ['grounded', 'careful prompt: cite, search again, say when nothing answers'],
  ['bare', 'bare prompt: only what the agent is for'],
  ['no-instructions', 'bare prompt, server without its instructions'],
  ['words-only', 'bare prompt, server with words only'],
];
const README = path.join(__dirname, '..', '..', 'README.md');

function report(target) {
  const out = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'agent-table-')), `${target}.json`);
  const pkg = path.join(__dirname, 'node_modules', 'ai-crashtest');
  const cli = path.join(pkg, JSON.parse(fs.readFileSync(path.join(pkg, 'package.json'), 'utf8')).bin['ai-crashtest']);
  execFileSync(process.execPath, [cli, 'run', 'suite.js', '--target', target, '--strict-lock', '--allow-forbidden', '--no-save', '--out', out], {
    cwd: __dirname,
    stdio: ['ignore', 'ignore', 'pipe'], // its notes go away; a failure throws with them
  });
  return JSON.parse(fs.readFileSync(out, 'utf8'));
}

const share = (rows, ok) => (rows.length ? rows.filter(ok).length / rows.length : NaN);
const pct = (x) => (Number.isNaN(x) ? 'n/a' : `${Math.round(100 * x)}%`);
const isCite = (check) => /^cites /.test(check.label || '');

function row(target, label) {
  const results = report(target).results.filter((r) => r.status !== 'error');
  const checks = (r) => (r.checks || []).filter((c) => !c.forbidden);
  const passes = share(results, (r) => r.status === 'pass');
  const cites = share(results.filter((r) => checks(r).some(isCite)), (r) => checks(r).filter(isCite).every((c) => c.ok));
  const facts = share(results.filter((r) => checks(r).some((c) => !isCite(c))), (r) => checks(r).filter((c) => !isCite(c)).every((c) => c.ok));
  const searches = results.reduce((n, r) => n + ((r.output && r.output.toolCalls) || []).filter((t) => /(^|__)search$/.test(t.name)).length, 0) / results.length;
  return `| ${label} | ${pct(passes)} | ${pct(cites)} | ${pct(facts)} | ${searches.toFixed(1)} |`;
}

function table() {
  return ['| agent | passes | cites its source | facts right | searches per question |', '|---|---|---|---|---|', ...ROWS.map(([t, l]) => row(t, l))].join('\n');
}

const text = table();
if (process.argv.includes('--check')) {
  const readme = fs.readFileSync(README, 'utf8').replace(/\r\n/g, '\n');
  if (!readme.includes(text)) {
    console.error(`README.md is out of date; its agent table should be:\n${text}`);
    process.exit(1);
  }
  console.log('README.md shows the agent table the recordings give');
} else {
  console.log(text);
}
