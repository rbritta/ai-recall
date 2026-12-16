"""ai-recall: the command line.

ai-recall init                         write a starter recall.toml here
ai-recall sync [--every 300]           bring the index up to date (once, or in a loop)
ai-recall search "query" [-k 8]        search, by words and by meaning
ai-recall open notes:setup.md#L10-L24  read the text behind a ref
ai-recall sources                      what is indexed
ai-recall serve                        the MCP server, over stdio
ai-recall eval questions.jsonl         how well the right passages come back
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import STARTER, ConfigError, load_config
from .engine import NotFound, Recall
from .search import breadcrumb


def _local(when: str, fmt: str) -> str:
    """An ISO time from the API (UTC) in the local time zone, for people reading the terminal."""
    return datetime.fromisoformat(when.replace("Z", "+00:00")).astimezone().strftime(fmt)


def _recall(args) -> Recall:
    return Recall(load_config(args.config))


def cmd_init(args) -> int:
    target = Path(args.dir) / "recall.toml"
    if target.exists() and not args.force:
        print(f"{target} exists; --force to overwrite", file=sys.stderr)
        return 2
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(STARTER, encoding="utf-8")
    print(f"wrote {target}; edit the sources, then: ai-recall sync")
    return 0


def cmd_sync(args) -> int:
    r = _recall(args)
    try:
        while True:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            try:
                rep = r.sync(only=args.source or None, prune=args.prune, embed=not args.no_embed, wait=0 if args.every else 60)
            except (ConfigError, ValueError):
                raise
            except Exception as e:  # with --every, one bad round is reported and the next one runs
                if not args.every:
                    raise
                print(f"{stamp} error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                time.sleep(args.every)
                continue
            if not args.every or rep.added or rep.changed or rep.removed or rep.embedded or rep.errors:
                print(f"{stamp} {rep}", flush=True)
            for note in rep.notes if not args.every or rep.added or rep.changed else ():
                print(f"{stamp} note: {note}", flush=True)
            for e in rep.errors:
                print(f"{stamp} error: {e}", file=sys.stderr, flush=True)
            if not args.every:
                return 1 if rep.errors else 0
            time.sleep(args.every)
    except KeyboardInterrupt:
        return 0
    finally:
        r.close()


def cmd_search(args) -> int:
    r = _recall(args)
    try:
        hits, warnings = r.search(args.query, k=args.k, mode=args.mode, sources=args.source or None, since=args.since, until=args.until)
    finally:
        r.close()
    if args.json:
        print(json.dumps({"results": [h.to_dict(with_text=args.text) for h in hits], "warnings": warnings}, ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("no results")
    for i, h in enumerate(hits, 1):
        where = breadcrumb(h.title, h.heading)
        when = f"  {_local(h.to_dict()['time'], '%Y-%m-%d')}" if h.time else ""
        ranks = ", ".join(f"{k} #{v}" for k, v in h.ranks.items())
        print(f"{i}. {h.ref}  {where}{when}")
        print(f"   {h.snippet}")
        print(f"   ({ranks})")
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


def cmd_open(args) -> int:
    from .mcp import format_open

    r = _recall(args)
    try:
        doc = r.open(args.ref, context=args.context)
    finally:
        r.close()
    print(json.dumps(doc, ensure_ascii=False, indent=2) if args.json else format_open(doc))
    return 0


def cmd_sources(args) -> int:
    r = _recall(args)
    try:
        rows = r.list_sources()
        missing = r.store.count_missing_vectors(r.words_only) if r.embedder.enabled else None
        embedder = r.embedder.id if r.embedder.enabled else "none (search by words only)"
    finally:
        r.close()
    if args.json:
        print(json.dumps({"sources": rows, "embedder": embedder, "missing_vectors": missing}, ensure_ascii=False, indent=2))
        return 0
    for s in rows:
        when = f", last changed {_local(s['last_indexed'], '%Y-%m-%d %H:%M')}" if s["last_indexed"] else ""
        size = f"{'live, searched at query time':>27}" if s["live"] else f"{s['docs']:>7} docs {s['chunks']:>8} passages"
        print(f"{s['name']:<16} {s['kind']:<8} {size}{when}  {s['where']}")
    print(f"embedder: {embedder}" + (f"; {missing} passages without a vector (run sync)" if missing else ""))
    return 0


def cmd_serve(args) -> int:
    from .mcp import Server

    config = load_config(args.config)  # fail now, with the reason on stderr, not on the first call
    Server(lambda: Recall(config)).serve()
    return 0


def cmd_eval(args) -> int:
    from .evaluate import check_gates, load_questions, report_markdown, run_eval, variants

    questions = load_questions(args.questions)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    r = _recall(args)
    try:
        if not r.embedder.enabled:
            dropped = [m for m in modes if m in ("semantic",)]
            modes = [m for m in modes if m not in dropped]
            if dropped:
                print("no embedder: measuring by words only", file=sys.stderr)
        fusions = [f.strip() for f in args.fusion.split(",")] if args.fusion else None
        alphas = [float(a) for a in args.alpha.split(",")] if args.alpha else None
        results = run_eval(r, questions, modes=variants(modes, fusions, alphas), k=args.k)
    finally:
        r.close()
    if args.json:
        print(json.dumps({m: {"metrics": res.metrics(k=args.k), "questions": res.per_question} for m, res in results.items()}, indent=2))
    else:
        print(report_markdown(results, questions, k=args.k))
    failures = check_gates(results, args.gate or [], k=args.k)
    for f in failures:
        print(f"gate failed: {f}", file=sys.stderr)
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-recall", description="One search over everything you keep, by words and by meaning, with sources.")
    p.add_argument("--version", action="version", version=f"ai-recall {__version__}")
    config_help = "the recall.toml to use (default: $AI_RECALL_CONFIG, or the nearest recall.toml)"
    p.add_argument("--config", help=config_help)
    # --config also works after the command (`ai-recall serve --config x`); SUPPRESS keeps one given before it
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, help=config_help)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", parents=[common], help="write a starter recall.toml")
    s.add_argument("--dir", default=".")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("sync", parents=[common], help="bring the index up to date")
    s.add_argument("--source", action="append", help="only this source (repeatable)")
    s.add_argument("--prune", action="store_true", help="also drop sources no longer in the config")
    s.add_argument("--no-embed", action="store_true", help="index words now, vectors later")
    s.add_argument("--every", type=float, metavar="SECONDS", help="keep running, syncing every SECONDS")
    s.set_defaults(fn=cmd_sync)

    s = sub.add_parser("search", parents=[common], help="search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--mode", choices=["hybrid", "keyword", "semantic"], default="hybrid")
    s.add_argument("--source", action="append", help="only this source (repeatable)")
    s.add_argument("--since", help="2026-12-01, 2026-12-01T10:00, 7d, 12h...")
    s.add_argument("--until")
    s.add_argument("--json", action="store_true")
    s.add_argument("--text", action="store_true", help="with --json, include each passage's full text")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("open", parents=[common], help="read the text behind a ref")
    s.add_argument("ref")
    s.add_argument("--context", type=int, default=1)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_open)

    s = sub.add_parser("sources", parents=[common], help="what is indexed")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_sources)

    s = sub.add_parser("serve", parents=[common], help="the MCP server, over stdio")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("eval", parents=[common], help="measure retrieval on a questions file")
    s.add_argument("questions")
    s.add_argument("--modes", default="keyword,semantic,hybrid")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--gate", action="append", metavar="METRIC=VALUE", help="fail below this, e.g. hit@3=0.8 or keyword.mrr=0.5")
    s.add_argument("--fusion", help="measure hybrid with these fusions, e.g. convex,rrf")
    s.add_argument("--alpha", help="measure hybrid with these weights for meaning, e.g. 0.3,0.5,0.7")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_eval)
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (ConfigError, ValueError, NotFound) as e:
        print(f"ai-recall: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
