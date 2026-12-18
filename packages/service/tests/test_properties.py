"""Planner through HTTP, with a restricted map and a scripted intent extractor."""

import json
from typing import Any

import pytest

import fixture
from spatial_core.records import Persona, Value, VisibleSpace
from spatial_service.attributes import space_fields
from spatial_service.intent import compile_intent
from spatial_service.llm import Llm
from spatial_service.plan_check import PlanRejected
from spatial_service.store import MemoryStore
from test_turn import client


def campus() -> MemoryStore:
    tags = {
        "osm:way/1003": {"wheelchair": "yes", "unisex": "yes", "amenity": "toilets"},
        "osm:way/2001": {"wheelchair": "limited", "amenity": "toilets"},
        "osm:way/1002": {"capacity": "220", "room": "lecture"},
        "osm:way/2002": {"capacity": "60", "room": "lecture"},
        "osm:way/1009": {"confidential": "secret", "capacity": "500", "room": "lecture"},
    }
    spaces = []
    for space in fixture.spaces():
        attrs = {k: Value.sourced(v) for k, v in tags.get(space.id, {}).items()}
        levels = {"Audimax": "0;1", "Seminarraum Nord": "1;2"}.get(
            space.label.value if space.label else ""
        )
        spaces.append(
            space.model_copy(
                update={
                    "attributes": attrs,
                    "levels": Value.derived(levels, "levels@1") if levels else space.levels,
                }
            )
        )
    return MemoryStore(fixture.SNAPSHOT, spaces, fixture.visible())


def ask(
    question: str,
    *,
    store: MemoryStore | None = None,
    state: dict[str, Any] | None = None,
    **args: Any,
) -> dict[str, Any]:
    def reply(payload: dict[str, Any]) -> str:
        assert "confidential" not in json.dumps(payload["venue"])
        return json.dumps({"shape": "properties", **args})

    models = fixture.llm(reply, None, [])
    result = client(Llm(models.planning, models.composition), store or campus()).post(
        "/turn", json={"persona": "visitor", "question": question, "state": state}
    )
    assert result.status_code == 200, result.text
    return dict(result.json())


def test_specific_toilet_properties_have_room_citations_and_carry_over() -> None:
    result = ask(
        "Is WC 107 in 50.34 unisex and wheelchair accessible?",
        place=[{"text": "building 50.34"}],
        subjects=[{"text": "room 107"}],
        fields=["unisex", "wheelchair"],
    )
    assert result["kind"] == "answer"
    [line] = result["segments"]
    assert line["text"] == "50.34 room 107 — unisex: yes, wheelchair: yes."
    assert all(c["space_id"] == "osm:way/1003" for c in line["citations"])
    assert [c["attribute"] for c in line["citations"][1:]] == ["unisex", "wheelchair"]
    assert [c["purpose"] for c in result["llm_calls"]] == ["planning"]
    follow = ask(
        "Which amenity is it?",
        state=result["state"],
        subjects=[{"text": "it", "refers": {"to": "earlier-turn"}}],
        fields=["amenity"],
    )
    assert "amenity: toilets" in follow["segments"][0]["text"]


def test_discovery_and_filtering_use_the_personas_own_records() -> None:
    store = campus()
    assert "confidential" not in space_fields(store.venue(fixture.SNAPSHOT, Persona.VISITOR))
    assert "confidential" in space_fields(store.venue(fixture.SNAPSHOT, Persona.MAINTENANCE))
    result = ask(
        "Lecture rooms with capacity over 200?",
        where=[
            {"field": "room", "op": "eq", "value": "lecture"},
            {"field": "capacity", "op": "gt", "value": "200"},
        ],
        fields=["capacity"],
    )
    [line] = result["segments"]
    assert line["text"] == "Audimax — capacity: 220, room: lecture."
    result = ask(
        "Which toilets have wheelchair access in 30.10?",
        place=[{"text": "30.10"}],
        where=[{"field": "amenity", "op": "eq", "value": "toilets"}],
        fields=["wheelchair", "unisex"],
    )
    assert "wheelchair: limited, unisex: not recorded" in result["segments"][0]["text"]


def test_comparison_keeps_both_sources_and_all_levels() -> None:
    result = ask(
        "Compare levels and capacity of Audimax and Seminarraum Nord",
        subjects=[{"text": "Audimax"}, {"text": "Seminarraum Nord"}],
        fields=["levels", "capacity"],
    )
    assert [s["text"] for s in result["segments"]] == [
        "Audimax — levels: 0;1, capacity: 220.",
        "Seminarraum Nord — levels: 1;2, capacity: 60.",
        "Common levels: 1.",
        "Highest listed capacity: Audimax.",
    ]
    assert result["state"]["place"] is None
    assert {c["space_id"] for c in result["segments"][-1]["citations"]} == {
        "osm:way/1002",
        "osm:way/2002",
    }


def test_assets_use_the_same_projection_and_filters() -> None:
    result = ask(
        "Read serial number of lights marked B1-0001",
        store=fixture.store(),
        asset_type={"text": "lights"},
        fields=["serial_number", "service_due"],
        where=[{"field": "serial_number", "op": "eq", "value": "B1-0001"}],
    )
    [line] = result["segments"]
    assert "B1-0001" in line["text"] and "2026-05-20" in line["text"]
    assert line["citations"][-1]["rule"] == "service-due@1"


def test_missing_service_history_is_an_empty_read_but_not_a_searchable_field() -> None:
    assets, types = fixture.visible_assets()
    store = MemoryStore(
        fixture.SNAPSHOT,
        fixture.spaces(),
        fixture.visible(),
        assets=fixture.assets(),
        asset_types=fixture.asset_types(),
        visible_assets=assets,
        visible_asset_types=types,
    )
    args = {"asset_type": {"text": "lights"}, "fields": ["service_event"]}
    turn = ask("When were the lights last serviced?", store=store, **args)
    assert turn["cause"] == "nothing-recorded"
    assert turn["recovery"] == "not-needed"
    search = ask(
        "Which lights have a service date?",
        store=store,
        **args,
        where=[{"field": "service_event", "op": "recorded"}],
    )
    assert search["cause"] == "plan-rejected"


def test_ambiguous_properties_do_not_merge_and_unknown_is_not_no() -> None:
    turn = ask(
        "Wheelchair access in room 107?", subjects=[{"text": "room 107"}], fields=["wheelchair"]
    )
    assert turn["kind"] == "clarification"
    turn = ask("Is Audimax tagged unisex?", subjects=[{"text": "Audimax"}], fields=["unisex"])
    assert turn["cause"] == "nothing-recorded"
    for field in ("confidential", "invented"):
        result = ask("Check this attribute", subjects=[{"text": "Audimax"}], fields=[field])
        assert result["cause"] == "plan-rejected"


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"where": [{"field": "capacity", "op": "gt"}]},
        {"subjects": [{"text": "Audimax"}], "where": [{"field": "capacity", "op": "missing"}]},
        {"subjects": [{"text": "Audimax"}], "asset_type": {"text": "lights"}},
    ],
)
def test_invalid_property_sources_and_operands(extra: dict[str, Any]) -> None:
    with pytest.raises(PlanRejected):
        compile_intent(json.dumps({"shape": "properties", "fields": ["capacity"], **extra}))


def test_single_location_subject_keeps_candidate_reference() -> None:
    subject = {"text": "the second one", "refers": {"to": "candidate", "ordinal": 2}}
    intent = {
        "shape": "place-location",
        "subjects": [subject],
        "fields": ["name", "building", "levels"],
    }
    plan = compile_intent(json.dumps(intent), question="The second suggestion please")
    assert plan == compile_intent(json.dumps({"shape": "place-location", "place": [subject]}))
    for extra in (
        {"fields": ["wheelchair"]},
        {"subjects": [subject, {"text": "Audimax"}]},
        {"where": [{"field": "capacity", "op": "recorded"}]},
        {"place": [{"text": "50.34"}]},
    ):
        with pytest.raises(PlanRejected):
            compile_intent(json.dumps({**intent, **extra}))


def test_duplicate_qualified_records_stay_separate() -> None:
    spaces = fixture.spaces()
    room = next(s for s in spaces if s.id == "osm:way/1003")
    room.attributes.update(amenity=Value.sourced("toilets"), wheelchair=Value.sourced("designated"))
    other = room.model_copy(
        update={
            "id": "alternate",
            "attributes": {"amenity": Value.sourced("toilets"), "unisex": Value.sourced("yes")},
        }
    )
    store = MemoryStore(
        fixture.SNAPSHOT,
        [*spaces, other],
        [*fixture.visible(), VisibleSpace(space_id=other.id, persona=Persona.VISITOR)],
    )
    turn = ask(
        "Is the WC 107 in 50.34 unisex and wheelchair accessible?",
        store=store,
        place=[{"text": "50.34"}],
        subjects=[{"text": "WC 107"}],
        fields=["unisex", "wheelchair"],
    )
    assert turn["state"]["place"] is None
    assert {s["text"].split(" — ")[1] for s in turn["segments"]} == {
        "unisex: yes, wheelchair: not recorded.",
        "unisex: not recorded, wheelchair: designated.",
    }
    for line in turn["segments"]:
        assert len({c["space_id"] for c in line["citations"]}) == 1
    mismatch = ask(
        "Capacity of lift 107 in 50.34?",
        store=store,
        place=[{"text": "50.34"}],
        subjects=[{"text": "lift 107"}],
        fields=["ref"],
    )
    assert mismatch["kind"] == "abstention"


def test_search_cannot_discard_a_required_measurement() -> None:
    turn = ask(
        "Which venue has toilets and a 45 MHz system?",
        fields=["name"],
        where=[{"field": "amenity", "op": "eq", "value": "toilets"}],
    )
    assert turn["cause"] == "unsupported-question"


@pytest.mark.parametrize("shape", ["properties", "place-document"])
def test_both_sources_preserve_the_same_place_and_citations(shape: str) -> None:
    from fastapi.testclient import TestClient

    import papers
    from spatial_service.app import create_app

    question = "Compare the map levels and the access guide for Audimax"
    intent = {
        "shape": shape,
        "subjects": [{"text": "Audimax"}],
        "fields": ["levels"],
        "query": "Audimax access steps",
    }
    models = fixture.llm(lambda _: json.dumps(intent), papers.quoting, [])
    store = campus()
    store.index = papers.store().index
    app = create_app(store, Llm(models.planning, models.composition), documents=papers.documents())
    turn = TestClient(app).post("/turn", json={"persona": "visitor", "question": question}).json()
    assert turn["kind"] == "answer"
    assert [s["tool"] for s in turn["trace"]["plans"][0]["steps"]] == [
        "resolve_place",
        "inspect",
        "retrieve_documents",
    ]
    first, *claims = turn["segments"]
    assert "levels: 0;1" in first["text"]
    assert {c["space_id"] for c in first["citations"]} == {papers.AUDIMAX}
    assert any(c["document_id"] == "page:audimax" for s in claims for c in s["passages"])
    assert turn["state"]["place"] == papers.AUDIMAX


def test_combined_plan_cannot_cross_subjects_or_drop_a_requested_source() -> None:
    intent = {
        "shape": "properties",
        "fields": ["levels"],
        "query": "Access guide",
        "subjects": [{"text": "Audimax"}, {"text": "Seminarraum Nord"}],
    }
    with pytest.raises(PlanRejected):
        compile_intent(json.dumps(intent))
    with pytest.raises(PlanRejected):
        compile_intent(json.dumps({**intent, "query": None}), question="Compare map and guide")


def test_capacity_total_and_fit_are_distinct_operations() -> None:
    places = [{"text": "Audimax"}, {"text": "Seminarraum Nord"}]
    summed = ask(
        "Can both halls take 300 between them?",
        subjects=places,
        calculate={"operation": "total", "people": 300},
    )
    end = summed["segments"][-1]
    assert "Combined capacity: 280. For 300 people, short by 20" in end["text"]
    assert {
        c["space_id"]
        for c in end["citations"]
        if c.get("attribute") == "capacity" and c.get("space_id")
    } == {"osm:way/1002", "osm:way/2002"}
    assert summed["state"]["place"] is None
    fit = ask(
        "Which fits 80 people?", subjects=places, calculate={"operation": "fit", "people": 80}
    )
    assert "Audimax fits with 140 to spare" in fit["segments"][-1]["text"]
    assert fit["state"]["place"] == "osm:way/1002"
    both = ask(
        "Which fits 40 people?", subjects=places, calculate={"operation": "fit", "people": 40}
    )
    assert both["state"]["place"] is None


def test_round_trips_up_and_never_treat_missing_capacity_as_zero() -> None:
    turn = ask(
        "How many loads for 121 people?",
        subjects=[{"text": "Seminarraum Nord"}],
        calculate={"operation": "trips", "people": 121},
    )
    assert "by capacity: 3" in turn["segments"][-1]["text"]
    turn = ask(
        "Combined capacity?",
        subjects=[{"text": "Audimax"}, {"text": "Seminarraum Süd"}],
        calculate={"operation": "total"},
    )
    assert "not recorded" in turn["segments"][-1]["text"]
    assert not any("Combined" in s["text"] for s in turn["segments"])


@pytest.mark.parametrize(
    "question", ["Can we fit?", "Capacity of room 107?", "What about 107.5?", "Find 107 rooms"]
)
def test_model_cannot_supply_a_missing_party_size(question: str) -> None:
    body = {
        "shape": "properties",
        "subjects": [{"text": "Audimax"}],
        "calculate": {"operation": "fit", "people": 107},
    }
    with pytest.raises(PlanRejected):
        compile_intent(json.dumps(body), question=question)


def test_guide_only_can_use_a_subject_or_place() -> None:
    base = {"shape": "place-document", "query": "access"}
    place = [{"text": "Audimax"}]
    expected = compile_intent(json.dumps({**base, "place": place}))
    for shape in ("properties", "place-document"):
        assert compile_intent(json.dumps({**base, "shape": shape, "subjects": place})) == expected


def test_selected_hall_and_headcount_survive_changes_but_never_override_a_new_place() -> None:
    turn = ask(
        "Which hall fits 90 people?",
        relation="individual",
        subjects=[{"text": "Audimax"}, {"text": "Seminarraum Nord"}],
    )
    assert turn["state"]["party"] == {"people": 90}
    for question, group in [
        ("Three people cancelled. Any seats free in the one we chose?", 87),
        ("What if another 5 joined?", 92),
    ]:
        turn = ask(
            question,
            state=turn["state"],
            relation="individual",
            subjects=[{"text": "it", "refers": {"to": "earlier-turn"}}],
        )
        assert turn["state"]["party"] == {"people": group}
        assert f"{220 - group} to spare" in turn["segments"][-1]["text"]
    next_turn = ask(
        "Capacity of Seminarraum Nord?",
        state=turn["state"],
        fields=["capacity"],
        subjects=[{"text": "Seminarraum Nord"}],
    )
    assert "party" not in next_turn["state"]
    assert "60" in next_turn["segments"][0]["text"]
    turn["state"]["place"] = "osm:way/1009"
    hidden = ask(
        "Three cancelled",
        state=turn["state"],
        relation="individual",
        subjects=[{"text": "it", "refers": {"to": "earlier-turn"}}],
    )
    assert hidden["kind"] == "abstention" and "party" not in hidden["state"]


def test_missing_group_size_asks_then_uses_the_reply_without_a_model_call() -> None:
    first = ask(
        "Will my group fit in Seminarraum Nord?",
        relation="individual",
        subjects=[{"text": "Seminarraum Nord"}],
    )
    assert first["kind"] == "clarification" and "people" in first["segments"][0]["text"]
    assert first["state"]["pending"] is None
    result = ask("63", state=first["state"])
    assert not result["llm_calls"]
    assert "short by 3" in result["segments"][-1]["text"]


def test_host_extracts_quantity_and_respects_joint_request() -> None:
    turn = ask(
        "Can we split 289 students across these halls?",
        relation="individual",
        subjects=[{"text": "Audimax"}, {"text": "Seminarraum Nord"}],
    )
    assert "short by 9" in turn["segments"][-1]["text"]
    assert "party" not in turn["state"]


def test_irrelevant_calculation_can_be_removed_without_dropping_constraints() -> None:
    intent = {
        "shape": "properties",
        "fields": ["levels"],
        "subjects": [{"text": "Audimax"}, {"text": "Seminarraum Nord"}],
        "place": [{"text": "building 50.34"}],
        "where": [{"field": "building", "op": "eq", "value": "50.34"}],
        "calculate": {"operation": "fit", "people": 1},
    }
    plan = compile_intent(json.dumps(intent), question="Any common levels?")
    assert plan.steps[-1].model_dump()["calculate"] is None
    assert all(step.model_dump()["within"] == {"step": "s1"} for step in plan.steps[1:3])
    with pytest.raises(PlanRejected):
        compile_intent(
            json.dumps({**intent, "where": [{"field": "building", "op": "eq", "value": "30.10"}]}),
            question="Any common levels?",
        )
    decline = compile_intent(json.dumps({**intent, "shape": "unsupported"}), question="Warranty?")
    assert not decline.steps


@pytest.mark.parametrize(
    "text",
    [
        "Looking for 103, the room?",
        "Compare the floors of two halls",
        "For room 45, how many chairs?",
        "How long is the warranty?",
        "How many extinguishers in 30.95?",
        "Coffee for two people?",
        "Can I book this room for 2 hours?",
        "Is 36.7 MHz for hall 1?",
    ],
)
def test_other_questions_do_not_offer_capacity_arithmetic(text: str) -> None:
    from spatial_service import capacity

    assert not capacity.requested(text)
