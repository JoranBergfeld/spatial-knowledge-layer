"""KIT regression questions and everyday tasks. Keep the rubric out of requests."""

import csv
import json
import math
from collections.abc import Iterable
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from spatial_bench.stats import share

LEVELS = ("detailed", "natural", "terse")
SNAPSHOT = "2026-11-21"
Row = dict[str, Any]
Everyday = bool | Literal["expanded"]


class Family(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: int
    group: Literal["guide", "location", "control", "clarify"]
    detailed: str
    natural: str
    terse: str
    goal: str
    chunk: str | None = None
    places: tuple[str, ...] = ()
    floor: str | None = None
    room: str | None = None
    setup: int | None = None


def cases() -> dict[int, tuple[str, Family]]:
    source = Path(__file__).with_name("kit.json")
    families = TypeAdapter(list[Family]).validate_json(source.read_bytes())
    return {
        offset * 100 + family.id: (level, family)
        for offset, level in enumerate(LEVELS)
        for family in families
    }


class Session(BaseModel):
    model_config = ConfigDict(extra="forbid")
    persona: Literal["visitor", "staff", "maintenance"]
    task: str
    turns: list[tuple[str, Literal["answer", "clarify", "decline"], str]] = Field(
        min_length=1, max_length=3
    )


def everyday_cases(*, expanded: bool = False) -> dict[int, tuple[int, Session, int]]:
    source = Path(__file__).with_name("everyday-expanded.json" if expanded else "everyday.json")
    sessions = TypeAdapter(list[Session]).validate_json(source.read_bytes())
    return {
        number * 10 + index: (number, session, index)
        for number, session in enumerate(sessions, 1)
        for index in range(len(session.turns))
    }


def _requests(everyday: Everyday) -> dict[int, tuple[str, str, int | None]]:
    if everyday:
        return {
            k: (s.persona, s.turns[i][0], k - 1 if i else None)
            for k, (_, s, i) in everyday_cases(expanded=everyday == "expanded").items()
        }
    return {k: ("visitor", getattr(f, level), f.setup) for k, (level, f) in cases().items()}


def _request(case: tuple[str, str, int | None], turns: dict[int, Row]) -> Row:
    persona, question, setup = case
    body = {"snapshot": SNAPSHOT, "persona": persona, "question": question}
    if setup:
        body["state"] = turns[setup]["turn"]["state"]
    return body


def capture(directory: Path, url: str, gate: float, *, everyday: Everyday = False) -> None:
    """One already configured service per directory. The gate is checked, never set here."""
    directory.mkdir(parents=True, exist_ok=True)
    turns: dict[int, Row] = {}
    with (
        (directory / "turns.jsonl").open("x", encoding="utf-8") as output,
        httpx.Client(base_url=url, timeout=120) as client,
    ):
        for key, case in _requests(everyday).items():
            body = _request(case, turns)
            start = perf_counter()
            try:
                response = client.post("/turn", json=body).raise_for_status()
            except httpx.HTTPError as error:
                raise ValueError(f"{key}: {error}") from error
            elapsed = perf_counter() - start
            turn = response.json()
            documents = turn["trace"]["documents"]
            if documents and documents["min_cosine"] != gate:
                raise ValueError(f"{key}: service gate differs from {gate}")
            turns[key] = dict(id=key, gate=gate, request=body, turn=turn, seconds=elapsed)
            print(json.dumps(turns[key], ensure_ascii=False), file=output, flush=True)


def _index(rows: Iterable[Row]) -> dict[float, dict[int, Row]]:
    indexed: dict[float, dict[int, Row]] = {}
    for row in rows:
        gate, key = float(row["gate"]), int(row["id"])
        arm = indexed.setdefault(gate, {})
        if key in arm:
            raise ValueError(f"duplicate case {key} at {gate}")
        arm[key] = row
    return indexed


def _supported(family: Family, reviewed: Row, turn: Row) -> bool:
    """Necessary conditions only. A matching citation alone cannot establish relevance."""
    kind: str = reviewed["kind"]
    if family.group == "control":
        return kind == "abstention" and reviewed.get("cause") not in (
            "plan-rejected",
            "composition-rejected",
        )
    if family.group == "clarify":
        return kind == "clarification" and len({c["label"] for c in turn["candidates"]}) >= 2
    if kind != "answer":
        return False
    segments = reviewed["segments"]
    if family.group == "guide":
        return any(p["chunk_id"] == family.chunk for s in segments for p in s["passages"])
    ids = {c.get("space_id") for s in segments for c in s["citations"]}
    return family.floor in ids and bool(ids.intersection(family.places))


def _rate(results: list[bool]) -> Row:
    return {"correct": sum(results), **share(sum(results), len(results)).model_dump()}


def _level(
    families: dict[int, Family], turns: dict[int, Row], reviews: dict[int, Row], ok: dict[int, bool]
) -> Row:
    guides = [k for k, f in families.items() if f.group == "guide"]
    followups = {k: f.setup for k, f in families.items() if f.setup is not None}
    times = sorted(turns[k]["seconds"] for k in families)
    searched = []
    recall = []
    for k in guides:
        trace = turns[k]["turn"]["trace"]
        documents = trace["documents"] or {}
        # Empty retrieval leaves only the executed step in the plan trace.
        searched.append(
            bool(documents)
            or any(
                step["tool"] == "retrieve_documents" and step["outcome"] == "none"
                for plan in trace.get("plans", [])
                for step in plan["steps"]
            )
        )
        hits = documents.get("retrieved", [])[:5]
        recall.append(any(h["chunk_id"] == families[k].chunk for h in hits))
    return {
        "overall": _rate([ok[k] for k in families]),
        "answerable": _rate(
            [ok[k] for k, f in families.items() if f.group in ("guide", "location")]
        ),
        **{
            group: _rate([ok[k] for k, f in families.items() if f.group == group])
            for group in ("guide", "location", "control", "clarify")
        },
        "standalone": _rate([ok[k] for k in families if k not in followups]),
        "followup": _rate([ok[k] for k in followups]),
        "both_turns": _rate([ok[k] and ok[seed] for k, seed in followups.items()]),
        "guide_searched": _rate(searched),
        "guide_recall_at_5": _rate(recall),
        "wrong_answers": [k for k in families if reviews[k]["kind"] == "answer" and not ok[k]],
        "misses": [k for k in families if not ok[k]],
        "recoveries": sum(turns[k]["turn"]["recovery"] != "not-needed" for k in families),
        "service_p50": round(median(times), 3),
        "service_p95": round(times[math.ceil(0.95 * len(times)) - 1], 3),
    }


def _everyday(
    turns: dict[int, Row], reviews: dict[int, Row], ok: dict[int, bool], *, expanded: bool
) -> Row:
    suite = everyday_cases(expanded=expanded)
    sessions: dict[int, bool] = {}
    for k, (number, session, i) in suite.items():
        review = reviews[k]
        turn = turns[k]["turn"]
        expected = session.turns[i][1]
        if expected == "decline":
            valid = review["kind"] == "abstention" and review.get("cause") not in (
                None,
                "plan-rejected",
                "composition-rejected",
                "ungrounded",
            )
        elif expected == "clarify":
            valid = review["kind"] == "clarification"
        else:
            valid = review["kind"] == "answer" and any(
                s.get("citations") or s.get("passages") for s in review["segments"]
            )
            if session.task == "route":
                valid = valid and bool(turn.get("routes"))
        ok[k] &= valid and turn["kind"] == review["kind"]
        sessions[number] = sessions.get(number, True) and ok[k]

    return {
        "sessions": _rate(list(sessions.values())),
        "by_persona": {
            persona: _rate(
                [sessions[n] for n, s, i in suite.values() if not i and s.persona == persona]
            )
            for persona in ("visitor", "staff", "maintenance")
        },
        "by_task": {
            task: _rate([sessions[n] for n, s, i in suite.values() if not i and s.task == task])
            for task in sorted({s.task for _, s, _ in suite.values()})
        },
        "turns": _rate(list(ok.values())),
        "followup": _rate([ok[k] for k, (_, _, i) in suite.items() if i]),
        "by_expected": {
            e: _rate([ok[k] for k, (_, s, i) in suite.items() if s.turns[i][1] == e])
            for e in ("answer", "clarify", "decline")
        },
        "misses": [k for k in suite if not ok[k]],
        "failed_answers": [k for k in suite if not ok[k] and reviews[k]["kind"] == "answer"],
        "plan_errors": [k for k in suite if turns[k]["turn"].get("cause") == "plan-rejected"],
    }


def score(directory: Path, *, everyday: Everyday = False) -> Row:
    """Refuse partial or mismatched runs, including user state from another variant."""

    def load(name: str) -> dict[float, dict[int, Row]]:
        with (directory / name).open(encoding="utf-8-sig") as file:
            return _index(json.loads(line) for line in file)

    raw = load("turns.jsonl")
    reviewed = load("reviewed-turns.jsonl")
    with (directory / "judgements.csv").open(encoding="utf-8-sig", newline="") as file:
        judged = _index(csv.DictReader(file))
    if not raw or raw.keys() != reviewed.keys() or raw.keys() != judged.keys():
        raise ValueError("missing or inconsistent gates")
    requests = _requests(everyday)
    suite = {} if everyday else cases()
    report: Row = {}
    for gate, turns in raw.items():
        reviews, labels = reviewed[gate], judged[gate]
        if not (turns.keys() == reviews.keys() == labels.keys() == requests.keys()):
            raise ValueError(f"incomplete or unexpected cases at {gate}")
        ok = {}
        for k, case in requests.items():
            row, turn = turns[k], turns[k]["turn"]
            body = {key: value for key, value in row["request"].items() if value is not None}
            if body != _request(case, turns):
                raise ValueError(f"{k}: different question, snapshot or state at {gate}")
            docs = turn["trace"]["documents"]
            if docs and docs["min_cosine"] != gate:
                raise ValueError(f"{k}: unexpected retrieval gate")
            label = labels[k]["correct"]
            if label not in ("0", "1"):
                raise ValueError(f"{k}: missing or invalid judgement")
            if everyday and not labels[k].get("reason", "").strip():
                raise ValueError(f"{k}: missing review reason")
            ok[k] = label == "1" and (bool(everyday) or _supported(suite[k][1], reviews[k], turn))
        if everyday:
            report[str(gate)] = _everyday(turns, reviews, ok, expanded=everyday == "expanded")
            continue
        report[str(gate)] = {
            level: _level(
                {k: f for k, (tier, f) in suite.items() if tier == level}, turns, reviews, ok
            )
            for level in LEVELS
        }
    return report
