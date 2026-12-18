"""The KIT rubric stays local. Only actual service state can seed a follow-up."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from spatial_bench import kit
from spatial_bench.cli import main


@pytest.mark.parametrize("expanded", [False, True])
def test_everyday_uses_actual_sessions_and_scores_roles_separately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expanded: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    suite = kit.everyday_cases(expanded=expanded)
    flag = "--everyday-expanded" if expanded else "--everyday"
    missing, rejected = (11, 50) if expanded else (12, 70)
    per_role = 50 if expanded else 10
    assert len(suite) == (203 if expanded else 39)
    labels = ["id,gate,correct,reason"]
    reviews = []
    keys = iter(suite)

    def post(client: httpx.Client, path: str, *, json: dict[str, Any]) -> httpx.Response:
        key = next(keys)
        _, session, i = suite[key]
        question, expected, _ = session.turns[i]
        assert json == {
            "question": question,
            "persona": session.persona,
            "snapshot": kit.SNAPSHOT,
            **({"state": {"origin": key - 1}} if i else {}),
        }
        kind = {"decline": "abstention", "clarify": "clarification"}.get(expected, "answer")
        cause = "unsupported-question" if kind == "abstention" else None
        if key == rejected:
            cause = "plan-rejected"
        reviews.append(
            dict(
                id=key,
                gate=0.6,
                kind=kind,
                cause=cause,
                segments=[dict(citations=[] if key == missing else [{"space_id": "room"}])],
            )
        )
        labels.append(f"{key},0.6,1,reviewed")
        return httpx.Response(
            200,
            json=dict(
                kind=kind,
                state={"origin": key},
                trace={"documents": None},
                cause=cause,
                routes=[{}],
            ),
            request=httpx.Request("POST", "http://test/turn"),
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    assert main(["kit-run", str(tmp_path), "--url", "http://test", flag]) == 0
    capsys.readouterr()
    (tmp_path / "reviewed-turns.jsonl").write_text("\n".join(map(json.dumps, reviews)))
    (tmp_path / "judgements.csv").write_text("\n".join(labels))
    assert main(["kit-score", str(tmp_path), flag]) == 0
    report = json.loads(capsys.readouterr().out)["0.6"]
    assert report["sessions"]["correct"] == 3 * per_role - 2
    assert report["misses"] == [missing, rejected]
    assert report["failed_answers"] == [missing]
    assert report["followup"]["correct"] == (52 if expanded else 8)
    assert {k: v["correct"] for k, v in report["by_persona"].items()} == {
        "visitor": per_role - 2,
        "staff": per_role,
        "maintenance": per_role,
    }
    raw = tmp_path / "turns.jsonl"
    records = list(map(json.loads, raw.read_text().splitlines()))
    records[1]["request"]["state"] = {"origin": 999}
    raw.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match="state"):
        kit.score(tmp_path, everyday="expanded" if expanded else True)


def test_expanded_sessions_are_separate_and_keep_their_own_context() -> None:
    suite = kit.everyday_cases(expanded=True)
    assert len(suite) == 203
    requests = kit._requests("expanded")
    for persona in ("visitor", "staff", "maintenance"):
        assert sum(s.persona == persona and not i for _, s, i in suite.values()) == 50
    for key, (_, session, i) in suite.items():
        question, _, goal = session.turns[i]
        assert question.strip() and goal.strip()
        assert requests[key] == (session.persona, question, key - 1 if i else None)


def test_each_family_has_three_matched_questions_and_a_ground_truth() -> None:
    suite = kit.cases()
    assert len(suite) == 120
    for level in kit.LEVELS:
        families = [f for tier, f in suite.values() if tier == level]
        assert [f.id for f in families] == list(range(1, 41))
        assert sum(bool(f.setup) for f in families) == 8
        assert sum(f.group == "clarify" for f in families) == 4
        for f in families:
            assert len({f.detailed, f.natural, f.terse}) == 3
            assert bool(f.chunk) == (f.group == "guide")
            assert bool(f.places and f.floor) == (f.group == "location")
            if f.setup:
                assert f.setup < f.id and suite[f.setup][1].setup is None


@pytest.fixture
def capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    suite = kit.cases()
    keys = iter(suite)
    labels = ["id,gate,correct,reason"]
    reviews = []

    def post(client: httpx.Client, path: str, *, json: dict[str, Any]) -> httpx.Response:
        key = next(keys)
        tier, family = suite[key]
        assert path == "/turn"
        assert json == {
            "question": getattr(family, tier),
            "persona": "visitor",
            "snapshot": kit.SNAPSHOT,
            **({"state": {"origin": family.setup}} if family.setup else {}),
        }
        kind = {"control": "abstention", "clarify": "clarification"}.get(family.group, "answer")
        cites = [{"space_id": p} for p in (*family.places, family.floor)]
        passages = [{"chunk_id": family.chunk}] if family.chunk else []
        docs = {"min_cosine": 0.6, "retrieved": passages} if passages else None
        turns = {
            "state": {"origin": key},
            "kind": kind,
            "trace": {"documents": docs},
            "recovery": "not-needed",
            "candidates": [{"label": "A"}, {"label": "B"}],
        }
        # Correct-looking kinds alone must never pass the scorer.
        if key == 101:
            passages = [{"chunk_id": "unrelated"}]
        if key == 102:
            kind = "abstention"
            step = {"tool": "retrieve_documents", "outcome": "none"}
            turns["trace"] = {"documents": None, "plans": [{"steps": [step]}]}
            passages = []
        if key == 229:
            kind = "abstention"
        if key == 220:
            kind = "answer"
        reviews.append(
            dict(id=key, gate=0.6, kind=kind, segments=[dict(citations=cites, passages=passages)])
        )
        labels.append(f"{key},0.6,{int(key != 7)},reviewed")
        return httpx.Response(200, json=turns, request=httpx.Request("POST", "http://test/turn"))

    monkeypatch.setattr(httpx.Client, "post", post)
    assert main(["kit-run", str(tmp_path), "--url", "http://test"]) == 0
    (tmp_path / "reviewed-turns.jsonl").write_text("\n".join(map(json.dumps, reviews)))
    (tmp_path / "judgements.csv").write_text("\n".join(labels))
    return tmp_path


def test_scores_keep_uncertainty_and_prior_turn_failures_visible(
    capture: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["kit-score", str(capture)]) == 0
    scores = json.loads(capsys.readouterr().out)["0.6"]
    assert scores["detailed"]["overall"]["correct"] == 39
    assert scores["natural"]["guide"]["correct"] == 22
    assert scores["natural"]["guide_searched"]["correct"] == 24
    assert scores["natural"]["guide_recall_at_5"]["correct"] == 23
    assert scores["natural"]["followup"]["correct"] == 8
    assert scores["natural"]["both_turns"]["correct"] == 7
    assert scores["terse"]["control"]["correct"] == 6
    assert scores["terse"]["clarify"]["correct"] == 3
    assert scores["terse"]["wrong_answers"] == [220]


@pytest.mark.parametrize("error", ["duplicate", "missing", "state", "gate"])
def test_refuse_a_biased_or_incomplete_run(capture: Path, error: str) -> None:
    raw = capture / "turns.jsonl"
    records = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    if error == "duplicate":
        records.append(records[0])
    if error == "missing":
        records.pop()
    if error == "state":
        records[-1]["request"]["state"] = {"origin": 128}
    if error == "gate":
        records[0]["turn"]["trace"]["documents"]["min_cosine"] = 0.25
    raw.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    with pytest.raises(ValueError):
        kit.score(capture)
