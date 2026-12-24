"""The second stage, with a stand-in for the language model."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from resume_ranker.ingestion import store
from resume_ranker.llm import client, judge, summary
from resume_ranker.llm.client import Model
from resume_ranker.ranking.evidence import level_of

MODEL = Model("Test", "m", "http://test", workers=1)
ACTIVE = {"requirements": 65, "role": 20}


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "CACHE", tmp_path)
    for name in (
        "RANKER_LLM_URL",
        "RANKER_LLM_MODEL",
        "RANKER_LLM_KEY",
        "GROQ_API_KEY",
        "GROQ_MODELS",
        "GEMINI_API_KEY",
        "GEMINI_MODELS",
    ):
        monkeypatch.delenv(name, raising=False)


def evidence(name="GAAP", score=0.4, importance="Must have", passages=None):
    passages = (
        [
            (
                "Prepared statements at [school].\nDrove a forklift.",
                "Prepared statements at Howard University.\nDrove a forklift.",
            )
        ]
        if passages is None
        else passages
    )
    return {
        "requirement": name,
        "importance": importance,
        "score": score,
        "level": level_of(score),
        "section": "experience",
        "quote": "old quote",
        "passages": [] if score >= 0.65 else passages,
    }


def row(n, score, *ev):
    return {
        "doc": {"sha": f"{n:03}", "id": str(n)},
        "score": score,
        "parts": {"requirements": 0.4, "role": 0.5},
        "evidence": list(ev) or [evidence()],
        "missing": [],
        "flags": [],
    }


def answer(monkeypatch, reply):
    calls = []

    def ask(model, system, user, schema):
        calls.append(user)
        return reply(user) if callable(reply) else reply

    monkeypatch.setattr(client, "ask", ask)
    return calls


def test_model_sees_neutral_text_and_people_see_the_original(monkeypatch):
    calls = answer(monkeypatch, {"line": 1, "verdict": "met"})
    assert judge.judge(MODEL, evidence()) == {"verdict": "met", "quote": "Prepared statements at Howard University."}
    assert "Howard" not in calls[0] and "1. Prepared statements at [school]." in calls[0]
    judge.judge(MODEL, evidence())
    assert len(calls) == 1  # the saved answer is used


@pytest.mark.parametrize(
    "reply",
    [
        None,
        {},
        {"line": 9, "verdict": "met"},
        {"line": "1", "verdict": "met"},
        {"line": 1, "verdict": "great"},
        {"line": True, "verdict": "met"},
    ],
)
def test_unusable_answers_change_nothing_and_are_flagged(monkeypatch, reply):
    answer(monkeypatch, reply)
    e = evidence()
    assert judge.judge(MODEL, e) is None
    out = judge.rescore(row(1, 40.0, e), ACTIVE, {"GAAP": None})
    assert out["evidence"][0]["score"] == 0.4 and "no usable answer" in out["flags"][0]


def test_a_claim_without_a_line_does_not_count(monkeypatch):
    answer(monkeypatch, {"line": 0, "verdict": "met"})
    assert judge.judge(MODEL, evidence())["verdict"] == "not_shown"


def test_nothing_to_read_needs_no_model(monkeypatch):
    calls = answer(monkeypatch, None)
    assert judge.judge(MODEL, evidence(passages=[]))["verdict"] == "not_shown" and not calls


def test_new_score_is_the_average_and_only_checked_items_move():
    r = row(1, 0, evidence("A", 0.4), evidence("B", 0.8), evidence("C", 0.2, "Nice to have"))
    out = judge.rescore(r, ACTIVE, {"A": {"verdict": "met", "quote": "x"}, "C": {"verdict": "not_shown", "quote": ""}})
    assert [e["score"] for e in out["evidence"]] == [0.65, 0.8, 0.1] and [e.get("check") for e in out["evidence"]] == [
        "Met",
        None,
        "Not shown",
    ]
    expected = 100 * (65 * (3 * 0.65 + 3 * 0.8 + 0.1) / 7 + 20 * 0.5) / 85
    assert out["score"] == round(expected, 1) and r["evidence"][0]["score"] == 0.4


def test_groups_treat_near_ties_alike():
    far = [row(n, 100 - 3 * n) for n in range(12)]
    top, border = judge.groups(far, 4, 2, 6)
    assert (len(top), len(border)) == (2, 4)
    scores = [90, 80.4, 80, 70, 60, 50.2, 50, 40]  # near ties at both cuts
    top, border = judge.groups([row(n, s) for n, s in enumerate(scores)], 4, 2, 6)
    assert (len(top), len(border)) == (1, 6)
    assert judge.groups(far[:3], 4, 2, 6) == (far[:3], [])  # fewer candidates than places
    flat = [row(n, 50) for n in range(100)]
    top, border = judge.groups(flat, 20, 15, 30)
    assert (len(top), len(border)) == (5, 35)  # bounded even when every score is equal
    assert len(judge.groups(far, 4, 0, 4)[1]) == 4 and judge.groups(far, 4, 4, 4)[1] == []


def test_shortlist_lets_better_evidence_through(monkeypatch):
    answer(monkeypatch, lambda q: {"line": 1, "verdict": "met" if "good" in q else "not_shown"})
    rows = [
        row(
            n,
            90 - 5 * n,
            evidence(passages=[(("good" if n in (0, 5) else "poor") + f" work {n}", "o")]),
            evidence("X", 0.4, "Nice to have"),
        )
        for n in range(10)
    ]
    out = judge.shortlist({"results": rows, "active": ACTIVE}, MODEL, 4, 2, 6)
    assert [r["doc"]["id"] for r in out["results"][:3]] == ["0", "1", "5"] and out["safe"] == 2 and out["chosen"] == 4
    assert (
        out["results"][1]["score"] == 85 and "found no evidence" in out["results"][1]["flags"][0]
    )  # flagged, not moved
    assert out["checked"] == 2 * 1 + 4 * 2  # the top group is asked about must-haves only


def test_unreachable_model_stops_with_a_clear_message():
    gone = Model("Ollama", "m", "http://127.0.0.1:9/v1", workers=1)
    with pytest.raises(client.Unavailable, match="Ollama could not be reached"):
        judge.shortlist({"results": [row(n, 90 - 5 * n) for n in range(10)], "active": ACTIVE}, gone, 4, 2, 6)


@pytest.fixture
def server(monkeypatch):
    """A small chat API. `server.replies` holds (status, headers, text) and the last one repeats."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.seen.append((self.path, self.headers["Authorization"], body))
            replies = self.server.replies
            status, headers, text = replies.pop(0) if len(replies) > 1 else replies[0]
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": text}}]}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.waits = [], []
    server.url = f"http://127.0.0.1:{server.server_port}/v1"
    server.replies = [(200, {}, '{"line": 1, "verdict": "partly"}')]
    monkeypatch.setattr(client.time, "sleep", server.waits.append)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def test_providers_appear_when_they_are_set_up(monkeypatch):
    monkeypatch.setattr(client, "_ollama_models", lambda: [])
    assert client.available() == []
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("GEMINI_API_KEY", "a")
    monkeypatch.setenv("GEMINI_MODELS", "one, two")
    monkeypatch.setenv("RANKER_LLM_URL", "https://llm.example/v1/")
    monkeypatch.setenv("RANKER_LLM_MODEL", "own")
    found = client.available()
    assert [m.label for m in found if m.provider != "Groq"] == [
        "Company: own",
        "Google AI Studio: one",
        "Google AI Studio: two",
    ]
    assert {m.url for m in found} == {"https://llm.example/v1", client.GROQ_URL, client.GOOGLE_URL}
    assert {m.key for m in found if m.provider == "Groq"} == {"g"}


def test_request_and_answer(server):
    model = Model("Groq", "some-model", server.url, "test-value", "low")
    assert judge.judge(model, evidence())["verdict"] == "partly"
    path, auth, body = server.seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer test-value" and body["model"] == "some-model"
    assert body["reasoning_effort"] == "low" and body["response_format"]["json_schema"]["strict"] is True


def test_busy_provider_is_tried_again(server):
    server.replies = [(429, {"retry-after": "7"}, ""), (503, {}, ""), *server.replies]
    assert judge.judge(Model("Groq", "m", server.url), evidence())["verdict"] == "partly"
    assert server.waits == [7, 10]


@pytest.mark.parametrize(
    "reply, calls", [((403, {}, ""), 1), ((429, {"retry-after": "3600"}, ""), 1), ((429, {}, ""), client.ATTEMPTS)]
)
def test_refusals_stop_with_the_status(server, reply, calls):
    server.replies = [reply]
    with pytest.raises(client.Unavailable, match=str(reply[0])):
        judge.judge(Model("Groq", "m", server.url), evidence())
    assert len(server.seen) == calls


def test_summary_uses_the_scored_evidence(server):
    server.replies = [(200, {}, " Meets GAAP. ")]
    scored = row(1, 50.0)
    scored["doc"]["years"] = None
    assert summary.write_summary(Model("Groq", "m", server.url), "Accountant", scored) == "Meets GAAP."
    asked = server.seen[0][2]["messages"][1]["content"]
    assert "Total experience: unknown" in asked and "GAAP (Must have): Partial" in asked
