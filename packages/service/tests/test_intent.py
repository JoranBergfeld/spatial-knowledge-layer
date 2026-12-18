"""Exercise the production parser. The executor fixtures can also replay old plans."""

import json

import pytest

import fixture
from spatial_core.records import Persona, VisibleSpace
from spatial_service.intent import compile_intent, direct_intent
from spatial_service.llm import Llm
from spatial_service.plan_check import PlanRejected
from spatial_service.store import MemoryStore
from test_turn import client


def test_the_model_can_repair_arguments_but_cannot_supply_a_plan() -> None:
    intent = {"shape": "place-location", "place": [{"text": "50.34"}, {"text": "room 107"}]}
    replies = iter([{**intent, "steps": []}, intent])
    deployments = fixture.llm(lambda _: json.dumps(next(replies)), None, [])
    response = client(Llm(deployments.planning, deployments.composition), replan=True).post(
        "/turn", json={"persona": "visitor", "question": "I need help with room 107 in Informatik."}
    )
    turn = response.json()
    assert turn["kind"] == "answer"
    assert turn["recovery"] == "repaired"
    assert (
        turn["segments"][0]["text"]
        == "50.34 room 107 is in 50.34 level 1, Informatik, Mini Campus."
    )
    assert [call["purpose"] for call in turn["llm_calls"]] == ["planning", "recovery"]
    first, second = turn["trace"]["plans"]
    assert first["verdict"] == "rejected"
    assert second["plan"]["steps"][-1]["within"] == {"step": "s1"}


def test_the_host_binds_the_second_leg_to_the_first() -> None:
    plan = compile_intent(
        json.dumps(
            {
                "shape": "route",
                "step_free": True,
                "alternatives": 2,
                "destinations": [
                    {"text": "nearest lift", "kind": "description"},
                    {"text": "lights", "kind": "asset-type"},
                ],
            }
        )
    )
    steps = plan.model_dump(exclude_none=True)["steps"]
    assert [s["tool"] for s in steps] == [
        "places_matching",
        "route",
        "resolve_asset_type",
        "assets_in_scope",
        "route",
    ]
    assert steps[-1]["after"] == {"step": "s2"}
    assert steps[-1]["destination"] == {"step": "s4"}
    assert steps[-1]["step_free"] and steps[-1]["alternatives"] == 2


def test_one_asset_can_anchor_its_manual_by_reference() -> None:
    plan = compile_intent(
        json.dumps(
            {
                "shape": "asset-document",
                "query": "servicing",
                "asset": {"text": "it", "refers": {"to": "earlier-turn"}},
            }
        )
    )
    assert [s.tool for s in plan.steps] == ["resolve_asset", "retrieve_documents"]


@pytest.mark.parametrize(
    "extra",
    [
        {"persona": "staff"},
        {"steps": []},
        {"query": "ignored"},
        {"by": "floor"},
        {"alternatives": 4},
    ],
)
def test_bad_arguments_are_never_silently_discarded(extra: dict[str, object]) -> None:
    with pytest.raises(PlanRejected):
        compile_intent(json.dumps({"shape": "place-location", "place": [{"text": "A"}], **extra}))


def test_first_turn_literal_has_no_history_and_building_resolves_first() -> None:
    phantom = {"to": "earlier-turn", "ordinal": 2}
    text = json.dumps(
        {
            "shape": "place-location",
            "place": [
                {"text": "room 011", "refers": phantom},
                {"text": "building 30.95", "refers": phantom},
            ],
        }
    )
    plan = compile_intent(text, question="Locate room 011 in building 30.95", fresh=True)
    assert [m.text for m in plan.mentions] == ["building 30.95", "room 011"]
    assert all(m.refers is None for m in plan.mentions)
    assert plan.steps[-1].model_dump()["within"] == {"step": "s1"}
    with pytest.raises(PlanRejected):
        compile_intent(text)


def test_scoped_room_with_duplicate_map_records_gives_only_the_shared_location() -> None:
    spaces = fixture.spaces()
    room = next(s for s in spaces if s.id == "osm:way/1003")
    duplicate = room.model_copy(update={"id": "second-record"})
    visible = [*fixture.visible(), VisibleSpace(space_id=duplicate.id, persona=Persona.VISITOR)]
    store = MemoryStore(fixture.SNAPSHOT, [*spaces, duplicate], visible)
    response = (
        client(fixture.llm(None, None, []), store)
        .post(
            "/turn", json={"persona": "visitor", "question": "Where is room 107 in building 50.34?"}
        )
        .json()
    )
    assert response["kind"] == "answer"
    assert "50.34 level 1" in response["segments"][0]["text"]
    assert response["state"]["place"] is None
    assert response["llm_calls"] == []


@pytest.mark.parametrize(
    ("question", "scope"),
    [
        (
            "Who has the headphones for West Hall according to the guide for building 50.34?",
            "building 50.34",
        ),
        (
            "What does the page for the North Hall in building 50.34 say about lifts?",
            "building 50.34",
        ),
        ("Does the Mini Campus accessibility guide list a frequency for Hertz?", "Mini Campus"),
    ],
)
def test_guide_owns_the_scope_not_the_hall_or_equipment(question: str, scope: str) -> None:
    venue = fixture.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    intent = direct_intent(question, venue)
    assert intent and intent.query == question
    assert [p.text for p in intent.place] == [scope]
    plan = compile_intent(intent.model_dump_json())
    assert [step.tool for step in plan.steps] == ["resolve_place", "retrieve_documents"]


@pytest.mark.parametrize(
    "question",
    [
        "Does the lift manual for building 50.34 mention repairs?",
        "Compare the page for building 50.34 with building 30.10.",
        "Where is the page for building 99.99?",
        "What does the guide for room 108 in building 50.34 say?",
    ],
)
def test_no_guessing_a_wider_scope(question: str) -> None:
    venue = fixture.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    assert direct_intent(question, venue) is None


def test_explicit_building_disambiguates_a_hall_with_the_same_number() -> None:
    from spatial_service.places import Outcome, resolve_place

    spaces = fixture.spaces()
    building = next(s for s in spaces if s.id == "osm:way/100")
    hall = next(s for s in spaces if s.id == "osm:way/1002")
    spaces[spaces.index(hall)] = hall.model_copy(update={"ref": building.ref})
    venue = MemoryStore(fixture.SNAPSHOT, spaces, fixture.visible()).venue(
        fixture.SNAPSHOT, Persona.VISITOR
    )
    assert resolve_place(venue, "50.34").outcome is Outcome.AMBIGUOUS
    assert resolve_place(venue, "building 50.34").ids == (building.id,)
    assert resolve_place(venue, "room 50.34", {building.id}).ids == (hall.id,)


def test_a_duration_never_becomes_an_inventory_count() -> None:
    text = json.dumps(
        {
            "shape": "attribute-filter",
            "place": [{"text": "Mini Campus"}],
            "filters": [{"attribute": "warranty_start_date", "test": "not-recorded"}],
        }
    )
    duration = "How long is the coffee machine warranty at Mini Campus?"
    bad = compile_intent(text, question=duration, fresh=True)
    assert bad.shape == "unsupported" and not bad.steps
    for question in (
        "Coffee machine warranty length?",
        "How many months of cover on a printer?",
        "Lift type?",
        "Headphones there, who?",
    ):
        assert compile_intent(text, question=question).shape == "unsupported"
    # Even without duration vocabulary, an invented missing-value predicate is invalid.
    invented = compile_intent(text, question="What cover comes with the copier?", fresh=True)
    assert invented.shape == "unsupported" and not invented.steps
    valid = compile_intent(
        text, question="Which assets lack a warranty start date at Mini Campus?", fresh=True
    )
    assert valid.shape == "attribute-filter"
    doc = {"shape": "asset-document", "asset_type": {"text": "coffee machine"}, "query": "warranty"}
    assert compile_intent(json.dumps(doc), question=duration).shape == "asset-document"
    route = {"shape": "route", "destinations": [{"text": "Audimax"}]}
    assert compile_intent(json.dumps(route), question="How long to the Audimax?").shape == "route"


def test_a_place_cannot_replace_the_requested_asset_type() -> None:
    plan = {"shape": "asset-containment", "place": [{"text": "Audimax"}]}
    untyped = json.dumps(plan)
    for question in (
        "Which kind of projector is installed in Audimax?",
        "How many fire extinguishers are installed at Audimax?",
    ):
        result = compile_intent(untyped, question=question)
        assert result.shape == "unsupported" and not result.steps
    for question in ("How many assets are in Audimax?", "What equipment is installed in Audimax?"):
        assert compile_intent(untyped, question=question).shape == "asset-containment"
    typed = json.dumps({**plan, "asset_type": {"text": "fire extinguishers"}})
    count = "How many fire extinguishers are installed at Audimax?"
    assert compile_intent(typed, question=count).shape == "asset-containment"


def test_coverage_is_not_a_maintenance_schedule() -> None:
    plan = json.dumps({"shape": "asset-maintenance", "asset_type": {"text": "printer"}})
    for question in (
        "How long is the printer covered?",
        "When does its warranty end?",
        "Is there any coverage left?",
    ):
        result = compile_intent(plan, question=question)
        assert result.shape == "unsupported" and not result.steps
    for question in (
        "How long does the scheduled servicing take?",
        "What inspections are scheduled for printers under warranty?",
    ):
        assert compile_intent(plan, question=question).shape == "asset-maintenance"


def test_visitor_does_not_get_a_staff_policy_for_a_coverage_question() -> None:
    plan = json.dumps({"shape": "asset-maintenance", "asset_type": {"text": "projector"}})
    llm = fixture.llm(lambda _: plan, None, [])
    response = client(Llm(llm.planning, llm.composition)).post(
        "/turn", json={"persona": "visitor", "question": "Is the projector still covered?"}
    )
    turn = response.json()
    assert turn["cause"] == "unsupported-question"
    assert turn["segments"][0]["text"] == "I don't have enough information to answer that."
    assert len(turn["llm_calls"]) == 1
