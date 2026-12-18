"""ai-recall: the command line.

ai-recall init                         write a starter recall.toml here
ai-recall sync [--every 300]           bring the index up to date (once, or in a loop)
ai-recall search "query" [-k 8]        search, by words and by meaning
ai-recall open notes:setup.md#L10-L24  read the text behind a ref
ai-recall teach "query" menu:item-12   the document a query should find first (needs `taught` in the config)
ai-recall sources                      what is indexed
ai-recall serve                        the MCP server, over stdio
ai-recall serve --http 8493            the same searches as JSON over HTTP, for one index or many
ai-recall eval questions.jsonl         how well the right passages come back
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import STARTER, ConfigError, load_config
from .embedders import EmbedderError
from .engine import NotFound, Recall
from .search import FUSIONS, MODES, breadcrumb
from .store import Busy, IndexTooNew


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
    seen = _config_time(r)
    try:
        while True:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if args.every:
                r, seen = _reload(r, seen, stamp)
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
            worth = not args.every or rep.added or rep.changed or rep.removed or rep.embedded or rep.copied or rep.errors
            if args.json:
                if worth:
                    print(json.dumps({"at": stamp, **rep.to_dict()}, ensure_ascii=False), flush=True)
            else:
                if worth:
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


def _config_time(r: Recall):
    try:
        return r.config.path.stat().st_mtime if r.config.path else None
    except OSError:
        return None


def _reload(r: Recall, seen, stamp: str):
    """With --every, a config file that changed is read again before the next round. One that no longer
    loads is reported, and the rounds go on with the one that did."""
    now = _config_time(r)
    if now is None or now == seen:
        return r, seen
    try:
        fresh = Recall(load_config(r.config.path))
    except (ConfigError, ValueError, OSError) as e:
        print(f"{stamp} error: the config changed but cannot be used ({e}); syncing with the one before", file=sys.stderr, flush=True)
        return r, now
    r.close()
    print(f"{stamp} note: the config changed; read it again", file=sys.stderr, flush=True)
    return fresh, now


def cmd_search(args) -> int:
    r = _recall(args)
    try:
        hits, warnings = r.search(
            args.query, k=args.k, mode=args.mode, sources=args.source or None, since=args.since, until=args.until, scope=args.scope
        )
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


def cmd_teach(args) -> int:
    r = _recall(args)
    try:
        line = r.teach(args.query, args.ref, event=args.event, scope=args.scope)
    finally:
        r.close()
    if args.json:
        print(json.dumps(line, ensure_ascii=False, indent=2))
    else:
        now = f"finds {line['winner']} first" if line["winner"] else "decides nothing yet (a tie, or nothing indexed under it)"
        print(f"taught: {line['query']!r} -> {line['ref']} ({line['event']}); it now {now}")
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
        on = r.embedder.enabled
        missing = r.store.count_missing_vectors(r.embedder.id, r.words_only) if on else None
        refused = r.store.count_refused(r.embedder.id) if on else None
        embedder = r.embedder.id if on else "none (search by words only)"
    finally:
        r.close()
    if args.json:
        out = {"sources": rows, "embedder": embedder, "missing_vectors": missing, "refused_vectors": refused}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    for s in rows:
        when = f", last changed {_local(s['last_indexed'], '%Y-%m-%d %H:%M')}" if s["last_indexed"] else ""
        size = f"{'live, searched at query time':>27}" if s["live"] else f"{s['docs']:>7} docs {s['chunks']:>8} passages"
        print(f"{s['name']:<16} {s['kind']:<8} {size}{when}  {s['where']}")
    notes = [
        f"{missing} passages without a vector (run sync)" if missing else "",
        f"{refused} the embedder refused (searched by words only)" if refused else "",
    ]
    print(f"embedder: {embedder}" + "".join(f"; {n}" for n in notes if n))
    return 0


def cmd_serve(args) -> int:
    if args.http:
        from .httpserver import serve_http

        return serve_http(args)
    if args.allow or args.sync or args.every or args.teach:
        raise ValueError("--allow, --sync, --teach and --every go with --http")
    from .mcp import Server

    recall = _recall(args)  # fail now, with the reason on stderr, not after the handshake on every call
    gone = [f"source {n!r}: {m}" for n, s in recall.sources.items() if not s.live and (m := s.missing())]
    if gone:
        recall.close()
        raise ConfigError("; ".join(gone))
    try:
        Server(lambda: recall).serve()
    finally:
        recall.close()
    return 0


def cmd_eval(args) -> int:
    from .evaluate import (
        against_baseline,
        baseline_markdown,
        check_gates,
        configured,
        from_json,
        load_questions,
        missing_targets,
        parse_gate,
        report_markdown,
        run_eval,
        variants,
    )

    questions = load_questions(args.questions)
    modes = _choices(args.modes, MODES, "--modes")
    fusions = _choices(args.fusion, FUSIONS, "--fusion") if args.fusion else None
    try:
        alphas = [float(a) for a in args.alpha.split(",")] if args.alpha else None
    except ValueError:
        raise ValueError(f"--alpha: numbers from 0 to 1, comma separated, e.g. 0.3,0.6; not {args.alpha!r}") from None
    if alphas and not all(0 <= a <= 1 for a in alphas):
        raise ValueError(f"--alpha: numbers from 0 to 1, not {args.alpha!r}")
    try:
        rrf_ks = [int(v) for v in args.rrf_k.split(",")] if args.rrf_k else None
    except ValueError:
        raise ValueError(f"--rrf-k: whole numbers of 1 or more, comma separated, e.g. 2,10,60; not {args.rrf_k!r}") from None
    if rrf_ks and not all(v >= 1 for v in rrf_ks):
        raise ValueError(f"--rrf-k: whole numbers of 1 or more, not {args.rrf_k!r}")
    if rrf_ks and fusions and "rrf" not in fusions:
        raise ValueError("--rrf-k is the constant of rank fusion: add rrf to --fusion")
    for g in args.gate or []:
        parse_gate(g)  # a malformed gate fails before the eval runs, not after it
    if args.max_lost is not None and not args.baseline:
        raise ValueError("--max-lost counts questions lost against a baseline: give --baseline too")
    baseline = None
    if args.baseline:
        try:
            baseline = from_json(json.loads(Path(args.baseline).read_text(encoding="utf-8")))
        except (OSError, ValueError, AttributeError) as e:
            raise ValueError(f"--baseline {args.baseline}: not the --json of an earlier eval ({e})") from None
    r = _recall(args)
    try:
        if not r.embedder.enabled:
            dropped = [m for m in modes if m == "semantic"]
            modes = [m for m in modes if m not in dropped]
            if dropped:
                print("no embedder: semantic is not measured", file=sys.stderr)
            if not modes:
                raise ValueError("nothing left to measure: semantic needs an embedder; add keyword or hybrid to --modes")
        missing = missing_targets(r, questions)
        entries = variants(modes, fusions, alphas, rrf_ks)
        reference = configured(entries, r)
        results = run_eval(r, questions, modes=entries, k=args.k)
    finally:
        r.close()
    cut = 3 if args.k >= 3 else 1
    diff = against_baseline(results, baseline, cut) if baseline else {}
    if baseline and not diff:
        raise ValueError(f"--baseline {args.baseline}: it measured none of the modes run now ({', '.join(baseline) or 'none'})")
    if args.json:
        out = {m: {"metrics": res.metrics(k=args.k), "questions": res.per_question} for m, res in results.items()}
        doc = {"modes": out, "reference": reference, "missing_targets": missing}
        if diff:
            doc["baseline"] = {
                m: {"lost": d["lost"], "gained": d["gained"], "p": d["p"], "mrr_difference": d["mrr"]} for m, d in diff.items()
            }
        print(json.dumps(doc, ensure_ascii=False, indent=2))
    else:
        print(
            report_markdown(results, questions, k=args.k, missing=missing, reference=reference)
            + (baseline_markdown(diff, cut) if diff else "")
        )
    for line in missing:
        print(f"not in the index: {line}", file=sys.stderr)
    failures = check_gates(results, args.gate or [], k=args.k, default=reference)
    if args.max_lost is not None:
        failures += [
            f"{m}: lost {len(d['lost'])} question(s) against the baseline, more than {args.max_lost}"
            for m, d in diff.items()
            if len(d["lost"]) > args.max_lost
        ]
    if missing and (args.gate or args.max_lost is not None):
        failures.append(f"{len(missing)} target(s) are not in the index, so their questions cannot pass")
    for f in failures:
        print(f"gate failed: {f}", file=sys.stderr)
    return 1 if failures else 0


def _choices(value: str, known, flag: str) -> list[str]:
    got = [v.strip() for v in value.split(",") if v.strip()]
    wrong = [v for v in got if v not in known]
    if wrong or not got:
        raise ValueError(f"{flag}: one or more of {', '.join(known)}, comma separated; not {value!r}")
    return got


def _not_negative(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("0 or more")
    return n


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
    s.add_argument(
        "--prune", action="store_true", help="also drop sources no longer in the config, and the documents of a source that found nothing"
    )
    s.add_argument("--no-embed", action="store_true", help="index words now, vectors later")
    s.add_argument("--every", type=float, metavar="SECONDS", help="keep running, syncing every SECONDS (a changed config is read again)")
    s.add_argument("--json", action="store_true", help="the report as one JSON object per round")
    s.set_defaults(fn=cmd_sync)

    s = sub.add_parser("search", parents=[common], help="search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--mode", choices=["hybrid", "keyword", "semantic"], default="hybrid")
    s.add_argument("--source", action="append", help="only this source (repeatable)")
    s.add_argument("--since", help="2026-12-01, 2026-12-01T10:00, 7d, 12h...")
    s.add_argument("--until")
    s.add_argument("--scope", help="whose taught choices come first (a person, a team)")
    s.add_argument("--json", action="store_true")
    s.add_argument("--text", action="store_true", help="with --json, include each passage's full text")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("teach", parents=[common], help="the document a query should find first")
    s.add_argument("query", help="the words as the person searched them")
    s.add_argument("ref", help="the document, as search names it (source:key)")
    s.add_argument(
        "--event",
        choices=["chosen", "corrected", "declared", "undone", "rejected"],
        default="chosen",
        help="what the person did (default: chosen); the README says what each one does",
    )
    s.add_argument("--scope", help="only for this person or team's searches (default: everyone's)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_teach)

    s = sub.add_parser("open", parents=[common], help="read the text behind a ref")
    s.add_argument("ref")
    s.add_argument("--context", type=_not_negative, default=1, help="passages around the one named (default 1)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_open)

    s = sub.add_parser("sources", parents=[common], help="what is indexed")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_sources)

    s = sub.add_parser("serve", parents=[common], help="the MCP server, over stdio; or, with --http, a JSON server")
    s.add_argument("--http", metavar="[HOST:]PORT", help="serve JSON over HTTP instead of MCP over stdio (host 127.0.0.1 unless given)")
    s.add_argument(
        "--allow",
        action="append",
        metavar="PATTERN",
        help="with --http: serve every recall.toml matching this glob, named by each request (repeatable)",
    )
    s.add_argument("--sync", action="store_true", help="with --http: let a request run a sync (POST /sync)")
    s.add_argument("--teach", action="store_true", help="with --http: let a request teach a choice (POST /teach)")
    s.add_argument("--every", type=float, metavar="SECONDS", help="with --http: sync every index it serves every SECONDS")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("eval", parents=[common], help="measure retrieval on a questions file")
    s.add_argument("questions")
    s.add_argument("--modes", default="keyword,semantic,hybrid", help="the modes to measure, comma separated (default: all three)")
    s.add_argument(
        "-k", type=int, default=10, help="how many hits each search returns; a target found lower counts as a miss (default: 10)"
    )
    s.add_argument(
        "--gate",
        action="append",
        metavar="METRIC=VALUE",
        help="fail below this, e.g. hit@3=0.8 (hybrid at the configured settings) or keyword.mrr=0.5; repeat for more",
    )
    s.add_argument("--fusion", help="measure hybrid with these fusions, e.g. convex,rrf")
    s.add_argument("--alpha", help="measure hybrid with these weights for meaning, e.g. 0.3,0.5,0.7")
    s.add_argument("--rrf-k", help="measure rank fusion with these constants, e.g. 2,10,60")
    s.add_argument("--baseline", metavar="FILE", help="the --json of an earlier run: list the questions each mode lost and gained since")
    s.add_argument("--max-lost", type=int, metavar="N", help="with --baseline, fail when a mode lost more than N questions at hit@3")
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
    except (ConfigError, ValueError, NotFound, Busy, IndexTooNew) as e:
        print(f"ai-recall: {e}", file=sys.stderr)
        return 2
    except EmbedderError as e:
        print(f"ai-recall: the embedder failed: {e}", file=sys.stderr)
        return 2
    except sqlite3.DatabaseError as e:
        print(f"ai-recall: the index cannot be read ({e}); delete it and run sync to build it again", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"ai-recall: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
