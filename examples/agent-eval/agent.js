'use strict';
// The agent under test: Claude on the Claude Agent SDK, with ai-recall's MCP server as its only tools,
// started over stdio exactly as an MCP client starts it. The Agent SDK is loaded only when the suite
// really calls the model (--record, --record-missing or --live); replaying the recordings needs nothing.
//
// To record: npm install (the SDK is an optional dependency), sign in to Claude Code or set
// ANTHROPIC_API_KEY, put ai-recall on the PATH or point AI_RECALL_COMMAND at it (and AI_RECALL_PYTHON at
// the Python it is installed in, for the no-instructions server), set AI_RECALL_EMBED_URL, run
// `AI_RECALL_RECORD=1 python check_server.py --prepare` in this folder (it indexes both configs), then run
// the suite with --record. README.md has the steps.

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

// The version the eval records with. It is in the fingerprints, and loading another one is refused, so a
// recording cannot quietly mix versions.
const PINNED = { '@anthropic-ai/claude-agent-sdk': '0.3.346' };

const TOOLS = ['search', 'open', 'list_sources'];

// The server the agent talks to: the real one, and two ablations that show what its parts are worth. They
// run in UTC, so the dates the agent sees and its `since` filters mean the same on every machine, and the
// recorded vectors take the query vectors the agent's searches make (check_server.py replays them).
const at = (file) => path.join(__dirname, file);
const ENV = () => ({ ...process.env, TZ: 'UTC0', AI_RECALL_RECORD: '1' });
const SERVERS = {
  hybrid: () => ({ command: process.env.AI_RECALL_COMMAND || 'ai-recall', args: ['--config', at('recall.toml'), 'serve'], env: ENV() }),
  'words-only': () => ({ command: process.env.AI_RECALL_COMMAND || 'ai-recall', args: ['--config', at('recall-words.toml'), 'serve'], env: ENV() }),
  'no-instructions': () => ({ command: process.env.AI_RECALL_PYTHON || 'python', args: [at('no_instructions.py'), '--config', at('recall.toml'), 'serve'], env: ENV() }),
};

/** The version of the package `name` that resolves from here, from its own package.json. */
function installedVersion(name) {
  for (let dir = path.dirname(require.resolve(name)); ; dir = path.dirname(dir)) {
    const file = path.join(dir, 'package.json');
    if (fs.existsSync(file)) {
      const pkg = JSON.parse(fs.readFileSync(file, 'utf8'));
      if (pkg.name === name) return pkg.version;
    }
    if (path.dirname(dir) === dir) return undefined;
  }
}

async function load(name) {
  const version = installedVersion(name);
  if (PINNED[name] && version !== PINNED[name]) {
    throw new Error(`the eval records with ${name} ${PINNED[name]}, and ${version ?? 'an unknown version'} is installed: run npm install here, or change PINNED and record again`);
  }
  return import(pathToFileURL(require.resolve(name)).href);
}

// Signed in with a Claude subscription, the Agent SDK tells the model the email of the account that runs
// it. That is whoever records the eval, not the employee asking, so the harness says so after the prompt.
const HARNESS_NOTE =
  'Harness note: any account details or email address the runtime adds to this conversation belong to the person running the test, not to the employee asking. Never use or mention them.';

const SETTINGS = { maxTurns: 12, effort: 'medium' };

/** Runs one question through the agent; the trace records the tool calls, their results and the answer. */
async function runAgent({ system, model, server = 'hybrid', message, trace, signal }) {
  if (!SERVERS[server]) throw new Error(`unknown server ${server}: one of ${Object.keys(SERVERS).join(', ')}`);
  const sdk = await load('@anthropic-ai/claude-agent-sdk');
  const abortController = new AbortController();
  if (signal) signal.addEventListener('abort', () => abortController.abort(), { once: true });
  for await (const m of sdk.query({
    prompt: message,
    options: {
      model,
      effort: SETTINGS.effort,
      systemPrompt: `${system}\n\n${HARNESS_NOTE}`,
      tools: [],
      mcpServers: {
        recall: {
          type: 'stdio',
          ...SERVERS[server](),
          alwaysLoad: true, // the tools are in the first turn's prompt, never deferred behind tool search
        },
      },
      allowedTools: TOOLS.map((t) => `mcp__recall__${t}`),
      maxTurns: SETTINGS.maxTurns,
      settingSources: [],
      strictMcpConfig: true,
      persistSession: false,
      permissionMode: 'bypassPermissions',
      allowDangerouslySkipPermissions: true,
      cwd: os.tmpdir(),
      abortController,
    },
  })) {
    if (m.type === 'system' && m.subtype === 'init') {
      const recall = (m.mcp_servers || []).find((s) => s.name === 'recall');
      if (!recall || recall.status !== 'connected') trace.fail(`the recall server did not start (${recall ? recall.status : 'missing'})`);
    }
    trace.agentSdkMessage(m);
  }
  return {}; // the text, tool calls, usage and model are all in the trace
}

module.exports = { runAgent, load, HARNESS_NOTE, PINNED, SETTINGS, SERVERS, TOOLS };
