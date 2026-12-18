"""Audit only reviewed content and distinguish user intent from evidence support."""

import json
from pathlib import Path

import httpx
import pytest

from spatial_bench import relevance
from spatial_ingest.models import Embedded


def write(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def capture(directory):
    directory.mkdir()
    raw, reviewed = [], []
    for gate in (0.25, 0.6):
        prior = None
        for key, (question, kind, text) in enumerate(
            [
                ("Which hall?", "clarification", "Which one?"),
                ("First one, any hydrants with a manufacturer?", "answer", "49 hydrants."),
                ("What is the password?", "abstention", "I cannot access passwords."),
            ]
        ):
            state = {"turns": key + 1}
            request = dict(question=question, persona="visitor", snapshot="frozen", state=prior)
            candidates = [{"label": f"Hall {gate}"}] if key == 0 else []
            raw.append(
                dict(
                    id=key,
                    gate=gate,
                    request=request,
                    turn=dict(state=state, candidates=candidates, hidden="discard me"),
                )
            )
            segment = dict(text=text, citations=[{"label": "49"}], passages=[])
            reviewed.append(dict(id=key, gate=gate, kind=kind, segments=[segment]))
            prior = state
    write(directory / "turns.jsonl", raw)
    write(directory / "reviewed-turns.jsonl", reversed(reviewed))
    return raw, reviewed


def test_relevance_is_offline_and_reference_and_verdict_blind_where_required(tmp_path, monkeypatch):
    folder = tmp_path / "kit"
    capture(folder)
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "suite,gate,id,correct\n"
        + "".join(f"kit,{g},{i},{int(i != 1)}\n" for g in (0.25, 0.6) for i in range(3))
    )
    seen = []

    def handler(request):
        body = json.loads(request.content)
        assert body["temperature"] == 0
        data = json.loads(body["messages"][1]["content"])
        name = body["response_format"]["json_schema"]["name"]
        assert "discard me" not in str(data) and "correct" not in data
        seen.append((name, data))
        if name == "Questions":
            assert data == {"response": "49 hydrants."}
            result = {"questions": ["How many hydrants?", "How many?", "Hydrant count?"]}
        elif name == "Coverage":
            assert data["history"][0]["response"].startswith("Which one?\n1. Hall")
            result = dict(subject=True, predicate=False, complete=False, reason="Missing filter")
        elif name == "Support":
            assert set(data) == {"lines", "evidence"}
            assert data["lines"] == ["49 hydrants."]
            schema = body["response_format"]["json_schema"]["schema"]
            flags = schema["properties"]["supported"]
            assert flags["minItems"] == flags["maxItems"] == 1
            result = {"supported": [True]}
        else:
            assert name == "Follow"
            result = dict(appropriate=True, reason="Valid")
        return httpx.Response(
            200, json=dict(choices=[dict(message=dict(content=json.dumps(result)))])
        )

    def embed(self, texts):
        assert len(texts) == 4
        return [Embedded((1.0, 0.0), "m", "m", 1) for t in texts]

    for suffix in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "EMBEDDING_API_KEY",
        "EMBEDDING_BASE_URL",
        "COMPOSITION_DEPLOYMENT",
        "EMBEDDING_MODEL",
    ):
        monkeypatch.setenv("SPATIAL_" + suffix, "http://example.test/v1")
    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handler), **kw)
    )
    monkeypatch.setattr(relevance.OpenAIEmbeddings, "embed_many", embed)
    out = tmp_path / "out"
    result = relevance.assess([folder], out, None, 2, labels)
    assert sum(name == "Questions" for name, _ in seen) == 1
    assert sum(name == "Coverage" for name, _ in seen) == 2
    assert sum(name == "Support" for name, _ in seen) == 1
    assert result["0.6"]["overall"]["answer"]["human_comparison"]["caught"] == 1
    rows = list(relevance._lines(out / "scores.jsonl"))
    assert len(rows) == 6
    for row in rows:
        if row["kind"] == "answer":
            assert row["flag"] and row["relevance"] == row["faithfulness"] == 1
            assert row["history"][0]["response"].endswith(str(row["gate"]))
        else:
            assert "relevance" not in row and "faithfulness" not in row and not row["flag"]
    seen.clear()
    assert relevance.assess([folder], out, None, 2, labels) == result
    assert not seen


def test_mismatched_review_and_cross_role_history_fail_before_inference(tmp_path):
    folder = tmp_path / "kit"
    raw, reviewed = capture(folder)
    write(folder / "reviewed-turns.jsonl", reviewed[1:])
    with pytest.raises(ValueError, match="mismatched reviews"):
        list(relevance._cases(folder))
    write(folder / "reviewed-turns.jsonl", reviewed)
    raw[0]["request"]["persona"] = "maintenance"
    write(folder / "turns.jsonl", raw)
    with pytest.raises(ValueError, match="history"):
        list(relevance._cases(folder))


def test_routes_and_choices_only_accompany_their_reviewed_kind(tmp_path):
    folder = tmp_path / "kit"
    raw, reviewed = capture(folder)
    path = [{"label": "Lobby", "mode": "walk"}, {"label": "Office", "mode": "lift"}]
    for r in raw:
        r["turn"]["routes"] = [{"passages": path}]
    write(folder / "turns.jsonl", raw)
    clarification, answer, decline, *_ = relevance._cases(folder)
    assert "1. Hall 0.25" in clarification["response"]
    assert "Lobby" not in clarification["response"]
    assert "Lobby (walk) → Office (lift)" in answer["response"]
    assert answer["evidence"][-1] == {"route": path}
    assert "Office" not in decline["response"]
    assert "Office" in decline["history"][-1]["response"]


def test_similarity_is_mean_cosine_and_ranking_gives_half_credit_for_ties(tmp_path):
    assert relevance.similarity([3.0, 0.0], [[2.0, 0.0], [0.0, 5.0], [-1.0, 0.0]]) == 0
    rows = [
        dict(
            suite="kit",
            gate=0.6,
            id=i,
            kind="answer",
            faithfulness=1,
            relevance=v,
            coverage=dict(subject=True, predicate=True, complete=True),
        )
        for i, v in enumerate([0.6, 0.6, 0.2])
    ]
    labels = tmp_path / "labels.csv"
    labels.write_text("suite,gate,id,correct\nkit,0.6,0,1\nkit,0.6,1,0\nkit,0.6,2,0\n")
    answers = relevance.report(rows, relevance._labels(rows, labels))["0.6"]["overall"]["answer"]
    assert answers["relevance_auc"] == 0.75
    assert answers["human_comparison"]["missed"] == 2
    with pytest.raises(ValueError, match="unmatched"):
        relevance._labels(rows[:-1], labels)
