import io
import json

import numpy as np

from ai_recall.cli import main
from ai_recall.embedders import EmbedderError, OpenAIEmbedder
from ai_recall.evaluate import Question, check_gates, report_markdown, run_eval
from ai_recall.mcp import Server

from .conftest import write


def rpc(server, method, params=None, id_=1):
    return server.handle({"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}})


def test_mcp_handshake_tools_and_calls(recall):
    s = Server(lambda: recall, out=io.BytesIO())
    init = rpc(s, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}})
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert init["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = [t["name"] for t in rpc(s, "tools/list")["result"]["tools"]]
    assert names == ["search", "open", "list_sources"]

    res = rpc(s, "tools/call", {"name": "search", "arguments": {"query": "E4012", "k": 3}})["result"]
    assert "[docs:security.md#L8-L10]" in res["content"][0]["text"]
    assert res["structuredContent"]["results"][0]["ref"] == "docs:security.md#L8-L10"
    assert "text" not in res["structuredContent"]["results"][0]
    # the model reads the structured result in some clients: no path of this machine goes in it
    assert "file:" not in json.dumps(res["structuredContent"])
    assert "uri" not in res["structuredContent"]["results"][0]

    opened = rpc(s, "tools/call", {"name": "open", "arguments": {"ref": "docs:security.md#L8-L10", "context": 0}})["result"]
    assert "Error E4012" in opened["content"][0]["text"]
    assert "uri" not in opened["structuredContent"] and opened["structuredContent"]["ref"].startswith("docs:security.md")

    bad = rpc(s, "tools/call", {"name": "open", "arguments": {"ref": "docs:nope.md"}})["result"]
    assert bad["isError"] and "not in the index" in bad["content"][0]["text"]

    srcs = rpc(s, "tools/call", {"name": "list_sources", "arguments": {}})["result"]
    assert "docs (folder): 4 documents" in srcs["content"][0]["text"]
    assert srcs["structuredContent"]["sources"][0]["name"] == "docs" and "where" not in srcs["structuredContent"]["sources"][0]

    assert rpc(s, "nope")["error"]["code"] == -32601
    assert rpc(s, "tools/call", {"name": "nope"})["error"]["code"] == -32602


def test_mcp_older_protocol_gets_no_structured_content(recall):
    s = Server(lambda: recall, out=io.BytesIO())
    assert rpc(s, "initialize", {"protocolVersion": "2024-11-05"})["result"]["protocolVersion"] == "2024-11-05"
    res = rpc(s, "tools/call", {"name": "search", "arguments": {"query": "E4012"}})["result"]
    assert "structuredContent" not in res
    s2 = Server(lambda: recall, out=io.BytesIO())
    assert rpc(s2, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-11-25"


def test_mcp_serves_lines_over_a_stream(recall):
    out = io.BytesIO()
    s = Server(lambda: recall, out=out)
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "puppy vet"}}},
    ]
    stream = io.BytesIO(b"\n".join(json.dumps(m).encode() for m in lines) + b"\nnot json\n")
    s.serve(stream)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, 2, None]
    assert "pets.md" in replies[1]["result"]["content"][0]["text"]
    assert replies[2]["error"]["code"] == -32700


def test_eval_measures_each_mode_and_gates(recall):
    qs = [
        Question("code", "E4012", relevant=["docs:security.md#L8-L10"], tags=["exact"]),
        Question("para", "how often are passwords renewed", relevant=["docs:security.md#L3-L6"], tags=["paraphrase"]),
        Question("pet", "dog doctor", contains=["veterinarian"], tags=["paraphrase"]),
    ]
    res = run_eval(recall, qs, k=10)
    kw, sem, hyb = (res[m].metrics(k=10) for m in ("keyword", "semantic", "hybrid"))
    assert kw["hit@1"] < 1 and hyb["hit@3"] == 1
    assert res["keyword"].per_question["code"]["rank"] == 1
    assert res["semantic"].per_question["para"]["rank"] == 1
    md = report_markdown(res, qs)
    assert "| hybrid |" in md and "| paraphrase | 2 |" in md
    assert check_gates(res, ["hit@3=1.0"]) == []
    assert check_gates(res, ["keyword.hit@1=1.0"])
    assert "no metric" in check_gates(res, ["hybrid.nope=1"])[0]


def test_openai_compatible_embedder_against_a_stub(stub):
    def answer(path, body):
        return {"data": [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(body["input"])][::-1]}

    s = stub(answer)
    e = OpenAIEmbedder({"url": s.url + "/v1/embeddings", "model": "m", "batch": 2, "query_prefix": "q: "})
    m = e.embed(["a", "bbb", "cc"], query=True)
    assert m.shape == (3, 2)
    assert np.allclose(np.linalg.norm(m, axis=1), 1)
    assert s.requests[0][1]["input"] == ["q: a", "q: bbb"]
    assert m[0][0] < m[1][0], "answers are put back in input order"

    ollama = stub(lambda p, b: {"embeddings": [[1.0, 0.0]] * len(b["input"])})
    assert OpenAIEmbedder({"url": ollama.url, "model": "m"}).embed(["x"]).shape == (1, 2)

    down = OpenAIEmbedder({"url": "http://127.0.0.1:9/none", "model": "m", "timeout": 2})
    try:
        down.embed(["x"])
        raise AssertionError("should fail")
    except EmbedderError:
        pass


def test_cli_init_sync_search_open_sources_eval(tmp_path, capsys):
    write(tmp_path, {"notes/a.md": "# Alpha\n\nThe alpha release ships on Friday.\n"})
    assert main(["init", "--dir", str(tmp_path)]) == 0
    cfg = str(tmp_path / "recall.toml")
    (tmp_path / "recall.toml").write_text((tmp_path / "recall.toml").read_text().replace('path = "."', 'path = "notes"'))
    assert main(["--config", cfg, "sync"]) == 0
    assert "1 added" in capsys.readouterr().out
    assert main(["--config", cfg, "search", "alpha friday"]) == 0
    out = capsys.readouterr().out
    assert "notes:a.md#L1-L3" in out
    assert main(["--config", cfg, "search", "alpha", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["ref"] == "notes:a.md#L1-L3"
    assert main(["--config", cfg, "open", "notes:a.md"]) == 0
    assert "ships on Friday" in capsys.readouterr().out
    assert main(["--config", cfg, "sources"]) == 0
    assert main(["sources", "--config", cfg]) == 0  # after the command too, as in `claude mcp add ... serve --config`
    assert "notes" in capsys.readouterr().out
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"id": "a", "q": "alpha", "relevant": ["notes:a.md"]}) + "\n")
    assert main(["--config", cfg, "eval", str(q), "--gate", "hit@1=1"]) == 0
    assert main(["--config", cfg, "eval", str(q), "--gate", "hit@1=1.1"]) == 1
    assert main(["--config", cfg, "open", "notes:zzz.md"]) == 2
    assert main(["--config", str(tmp_path / "missing.toml"), "sources"]) == 2


def test_recorded_embedder_replays_and_records_only_when_asked(tmp_path, stub, monkeypatch):
    from ai_recall.embedders import RecordedEmbedder

    s = stub(lambda p, b: {"data": [{"index": i, "embedding": [1.0, float(len(t))]} for i, t in enumerate(b["input"])]})
    cfg = {"path": "v.npz", "model": "m", "query_prefix": "q: ", "record_with": {"kind": "openai", "url": s.url, "model": "m"}}
    monkeypatch.delenv("AI_RECALL_RECORD", raising=False)
    try:
        RecordedEmbedder(cfg, tmp_path).embed(["hello"])
        raise AssertionError("a miss must fail without AI_RECALL_RECORD=1")
    except EmbedderError as e:
        assert "AI_RECALL_RECORD=1" in str(e)
    monkeypatch.setenv("AI_RECALL_RECORD", "1")
    made = RecordedEmbedder(cfg, tmp_path).embed(["hello", "hello"], query=True)
    assert s.requests[0][1]["input"] == ["q: hello"], "prefixed once, asked once"
    monkeypatch.delenv("AI_RECALL_RECORD")
    again = RecordedEmbedder(cfg, tmp_path).embed(["hello"], query=True)
    assert np.allclose(again[0], made[0], atol=1e-3) and len(s.requests) == 1


def test_a_sweep_is_compared_with_the_configured_setting(tmp_path, capsys):
    write(tmp_path, {"notes/a.md": "# Alpha\n\nThe alpha release ships on Friday.\n"})
    assert main(["init", "--dir", str(tmp_path)]) == 0
    cfg = str(tmp_path / "recall.toml")
    (tmp_path / "recall.toml").write_text((tmp_path / "recall.toml").read_text().replace('path = "."', 'path = "notes"'))
    assert main(["--config", cfg, "sync"]) == 0
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"id": "a", "q": "alpha", "relevant": ["notes:a.md"]}) + "\n")
    capsys.readouterr()
    assert main(["--config", cfg, "eval", str(q), "--modes", "keyword,hybrid", "--fusion", "zscore,rrf", "--alpha", "0.6,0.8"]) == 0
    out = capsys.readouterr().out
    # the default is z-score at 0.6, the first of four sweep rows; before this, the last row (rrf at 0.8) was the reference
    assert "hybrid (fusion zscore, alpha 0.6) against each" in out
    assert "- hybrid (fusion rrf, alpha 0.8):" in out
