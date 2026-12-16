"""Does the server still answer the recorded agent the way it did? Replays every tool call in the cassette.

The recorded answers stay valid while the server behaves the same: the same tools and instructions, and
the same results for the calls the agent made. So instead of fingerprinting the server's code (where a
comment would void the recordings), this checks its behavior:

    python check_server.py            # CI: index with the recorded vectors, compare surface and replays
    python check_server.py --prepare  # before recording: index (AI_RECALL_RECORD=1 records the passage
                                      # vectors) and write server-surface.json, which the suite fingerprints,
                                      # so a change to a tool or the instructions voids the recordings

Both index a copy of the documents whose files all have one fixed time (the working tree keeps its own
times, so the demo's next sync does not read everything again), and run in UTC (TZ=UTC0, as agent.js starts the servers),
so a `since` filter means the same on any machine. The vectors come from vectors.npz; recording
fills it (AI_RECALL_RECORD=1 and AI_RECALL_EMBED_URL, see README.md). Dates in the results (when a document
was written, when it was indexed) are left out of the comparison, and scores are compared to 4 decimals.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path

if os.environ.get("TZ") != "UTC0":  # the zone must be set before the first time call: run again with it
    sys.exit(subprocess.run([sys.executable, __file__, *sys.argv[1:]], env={**os.environ, "TZ": "UTC0"}).returncode)

import ai_recall.mcp  # noqa: E402
from ai_recall import Recall, parse_config  # noqa: E402
from ai_recall.mcp import PROTOCOLS, Server  # noqa: E402

HERE = Path(__file__).resolve().parent
HANDBOOK = HERE.parent / "handbook"
CASSETTE = HERE / "cassettes" / "agent-eval.json"
SURFACE = HERE / "server-surface.json"
# the file times every document gets, so a `since` or `until` filter selects the same on every machine
FILE_TIME = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc).timestamp()
# which server each target talks to (agent.js, SERVERS)
SERVERS = {
    "grounded": "hybrid",
    "bare": "hybrid",
    "no-instructions": "no-instructions",
    "words-only": "words-only",
    "grounded-no-instructions": "no-instructions",
    "grounded-words-only": "words-only",
}
CONFIGS = {"hybrid": "recall.toml", "no-instructions": "recall.toml", "words-only": "recall-words.toml"}


def on_copy(config: str, work: Path):
    """The config with its sources read from copies in `work` whose files all have FILE_TIME. The index
    stays where the config puts it, so the servers agent.js starts read what was indexed here."""
    data = tomllib.loads((HERE / config).read_text(encoding="utf-8"))
    for s in data["sources"]:
        src = (HERE / s["path"]).resolve()
        dst = work / s["name"]
        if not dst.exists():
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                dst.mkdir()
                shutil.copy2(src, dst / src.name)
            for f in dst.rglob("*"):
                if f.is_file():
                    os.utime(f, (FILE_TIME, FILE_TIME))
        s["path"] = str(dst if src.is_dir() else dst / src.name)
    return parse_config(data, HERE, HERE / config)


def server(name: str, recall: Recall) -> Server:
    instructions = ai_recall.mcp.INSTRUCTIONS
    ai_recall.mcp.INSTRUCTIONS = "" if name == "no-instructions" else instructions
    s = Server(lambda: recall, out=open(os.devnull, "wb"))
    try:
        init = s.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": PROTOCOLS[0]}})["result"]
    finally:
        ai_recall.mcp.INSTRUCTIONS = instructions
    s.surface = {
        "instructions": init.get("instructions", ""),
        "tools": s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"],
    }
    return s


def calls() -> list[tuple[str, str, dict, str]]:
    """(target, tool, input, recorded output) for every tool call the agent made."""
    data = json.loads(CASSETTE.read_text(encoding="utf-8"))
    out = []
    for entry in data["entries"].values():
        rec = entry["value"].get("output")
        if not isinstance(rec, dict) or "target " not in entry.get("what", ""):
            continue
        target = entry["what"].rsplit("target ", 1)[1].rstrip(")")
        for call in rec.get("toolCalls") or []:
            out.append((target, call["name"].rsplit("__", 1)[-1], call["input"], call["output"]))
    return out


def same(a, b, path="") -> str | None:
    """Where a and b differ, ignoring dates and score noise; None when they do not."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ("time", "last_indexed"):  # when the files were written and indexed: not behavior
                continue
            if k not in a or k not in b:
                return f"{path}.{k}: only in the {'recording' if k in a else 'replay'}"
            d = same(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} items recorded, {len(b)} now"
        for i, (x, y) in enumerate(zip(a, b)):
            d = same(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, float) or isinstance(b, float):
        ok = isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, abs_tol=1e-4)
        return None if ok else f"{path}: {a!r} recorded, {b!r} now"
    return None if a == b else f"{path}: {str(a)[:80]!r} recorded, {str(b)[:80]!r} now"


def replay(s: Server, tool: str, args: dict):
    result = s.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": args}})["result"]
    if "structuredContent" in result:
        return result["structuredContent"]
    return result["content"][0]["text"]


def main(argv: list[str]) -> int:
    recalls: dict[str, Recall] = {}
    with tempfile.TemporaryDirectory() as work:
        try:
            return check(argv, Path(work), recalls)
        finally:
            for r in recalls.values():
                r.close()


def check(argv: list[str], work: Path, recalls: dict) -> int:
    prepare = "--prepare" in argv
    for name, config in CONFIGS.items():
        if config not in recalls:
            r = recalls[config] = Recall(on_copy(config, work), log=lambda m: None)
            rep = r.sync()
            if rep.errors or rep.missing_vectors:
                print(f"{config}: {rep}; {'; '.join(rep.errors)}", file=sys.stderr)
                return 1
    servers = {name: server(name, recalls[config]) for name, config in CONFIGS.items()}
    surface = {name: s.surface for name, s in servers.items()}
    text = json.dumps(surface, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if prepare:
        SURFACE.write_text(text, encoding="utf-8", newline="\n")
        print(f"indexed, and wrote {SURFACE.name}")
        return 0
    if not SURFACE.is_file() or SURFACE.read_text(encoding="utf-8") != text:
        print(f"{SURFACE.name} is not what the server offers now: the tools or instructions changed, so record again", file=sys.stderr)
        return 1
    failures, total = [], 0
    for target, tool, args, recorded in calls():
        total += 1
        try:
            recorded = json.loads(recorded)
        except (TypeError, json.JSONDecodeError):
            pass
        now = replay(servers[SERVERS[target]], tool, args)
        diff = same(recorded, now)
        if diff:
            failures.append(f"{target} {tool}({json.dumps(args, ensure_ascii=False)}){diff}")
    if failures:
        print(f"{len(failures)} of {total} recorded tool calls answer differently now, so record again:", file=sys.stderr)
        for f in failures[:10]:
            print(f"- {f}", file=sys.stderr)
        return 1
    print(f"the server answers all {total} recorded tool calls as it did")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
