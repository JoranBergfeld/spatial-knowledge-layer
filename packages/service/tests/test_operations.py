"""Exercise the provider wire format through the production compiler and HTTP path."""

import json

import pytest
from fastapi.testclient import TestClient

import fixture
import route_fixture
from spatial_core.records import Persona, Value
from spatial_service import visitor
from spatial_service.app import create_app
from spatial_service.intent import compile_intent
from spatial_service.llm import Llm
from spatial_service.plan_check import PlanRejected
from test_properties import campus


def ask(question, *replies, state=None, store=None, **app_options):
    seen = []
    scripted = iter(replies)

    def plan(payload):
        seen.append(payload)
        return json.dumps(next(scripted))

    deployments = fixture.llm(plan, None, [])
    app = create_app(
        store or campus(),
        Llm(deployments.planning, deployments.composition),
        **app_options,
    )
    response = TestClient(app).post(
        "/turn", json={"persona": "visitor", "question": question, "state": state}
    )
    assert response.status_code == 200
    return response.json(), seen


def test_route_has_two_scoped_ends_and_no_property_operands():
    route = {
        "shape": "route",
        "origin": ["building 30.10", "room 107"],
        "destinations": [{"text": "room 108", "within": ["building 30.10"]}],
    }
    plan = compile_intent(json.dumps({"request": route}))
    assert [s.tool for s in plan.steps] == ["resolve_place"] * 4 + ["route"]
    assert plan.steps[-1].origin.step == "s2"
    assert plan.steps[-1].destination.step == "s4"
    with pytest.raises(PlanRejected):
        compile_intent(json.dumps({"request": {**route, "subjects": ["room 002"]}}))
    answer, _ = ask(
        "Walk from Foyer to Seminarraum",
        {
            "request": {
                "shape": "route",
                "origin": ["Foyer"],
                "destinations": [{"text": "Seminarraum"}],
            }
        },
        store=route_fixture.store(),
    )
    assert answer["routes"][0]["origin"]["default"] is False
    assert answer["routes"][0]["destination"]["space_id"] == route_fixture.SEMINAR


def test_inventory_uses_selected_ancestor_without_re_resolving_ambiguous_names():
    first, _ = ask("Locate Audimax", {"request": {"shape": "place-location", "place": ["Audimax"]}})
    assert first["state"]["place"] == "osm:way/1002"
    for token, target in [
        ("@selected", "osm:way/1002"),
        ("@building", "osm:way/100"),
        ("@floor", "floor:way/100:0"),
    ]:
        turn, _ = ask(
            "Count the lights in that area",
            {"request": {"shape": "asset-containment", "asset_type": "lights", "place": [token]}},
            state=first["state"],
            store=fixture.store(),
        )
        assert turn["kind"] == "answer"
        assert turn["state"]["place"] == target


def test_record_repair_preserves_subject_and_good_fields():
    request = {
        "request": {
            "shape": "properties",
            "fields": ["capacity", "mapped_levels"],
            "subjects": ["Audimax"],
        }
    }
    answer, calls = ask("Audimax capacity and levels?", request, {"replacements": ["levels"]})
    assert answer["kind"] == "answer"
    assert calls[1]["unknown"] == ["mapped_levels"]
    assert "confidential" not in calls[1]["available"]
    before, after = answer["trace"]["plans"]
    assert before["plan"]["mentions"] == after["plan"]["mentions"]
    assert after["plan"]["steps"][-1]["fields"] == ["capacity", "levels"]
    for bad in [["invented"], ["capacity"], ["levels", "name"]]:
        failed, _ = ask("Audimax capacity and levels?", request, {"replacements": bad})
        assert failed["cause"] == "plan-rejected"
    unavailable, _ = ask("Audimax capacity and levels?", request, {"replacements": []})
    assert unavailable["cause"] == "unsupported-question"


def test_changes_use_the_selected_hall_and_survive_a_failed_turn():
    first, _ = ask(
        "Which hall fits 90 people?",
        {
            "shape": "properties",
            "subjects": ["Audimax", "Seminarraum Nord"],
            "relation": "individual",
        },
    )
    failed, _ = ask(
        "What about its calendar?", {"request": {"shape": "unsupported"}}, state=first["state"]
    )
    assert failed["state"]["party"] == {"people": 90}
    for prompt, n in [
        ("Two just cancelled. How many seats spare in the one you picked?", 88),
        ("And if one more cancels?", 87),
    ]:
        failed, calls = ask(prompt, state=failed["state"])
        assert not calls
        assert failed["state"]["party"] == {"people": n}
        assert failed["state"]["place"] == "osm:way/1002"


def test_clarify_or_decline_missing_data():
    answer, _ = ask(
        "Which is closer to me?", {"request": {"shape": "clarify", "missing": "origin"}}
    )
    assert answer["kind"] == "clarification"
    assert answer["state"]["awaiting"] == "origin"
    reply, calls = ask(
        "Start at Audimax", {"request": {"shape": "unsupported"}}, state=answer["state"]
    )
    assert calls[0]["conversation"]["awaiting"] == "origin"
    assert "awaiting" not in reply["state"]
    for q in ["Who reserved that hall?", "Is the lecture hall free right now?"]:
        answer, calls = ask(q)
        assert not calls and "bookings" in answer["segments"][0]["text"]


def test_numbered_reference_is_separate_from_selected_place():
    first, _ = ask(
        "Locate the room", {"request": {"shape": "place-location", "place": ["room 107"]}}
    )
    pending = first["state"]["pending"]
    answer, _ = ask(
        "Pick that suggestion",
        {"request": {"shape": "place-location", "place": ["@2"]}},
        state=first["state"],
    )
    assert answer["state"]["place"] == pending["candidates"][1]
    stale, _ = ask(
        "Pick that suggestion",
        {"request": {"shape": "place-location", "place": ["@2"]}},
        state=answer["state"],
    )
    assert stale["kind"] == "abstention"


def test_only_a_source_comparison_can_open_a_guide_after_inspection():
    request = {
        "shape": "properties",
        "subjects": ["Audimax", "Seminarraum Nord"],
        "fields": ["levels"],
    }
    plain = compile_intent(json.dumps({"request": request}), question="Compare these floors")
    assert [s.tool for s in plain.steps] == ["resolve_place", "resolve_place", "inspect"]
    with pytest.raises(PlanRejected):
        compile_intent(
            json.dumps({"request": {**request, "query": "floor"}}), question="Compare these floors"
        )
    question = "Compare the map and guide for Audimax"
    with pytest.raises(PlanRejected):
        compile_intent(json.dumps({"request": request}), question=question)
    combined = compile_intent(
        json.dumps({"request": {**request, "subjects": ["Audimax"]}}), question=question
    )
    assert [s.tool for s in combined.steps] == ["resolve_place", "inspect", "retrieve_documents"]
    assert combined.steps[-1].query == question


def test_recovery_cannot_drop_the_second_subject():
    first = {"shape": "properties", "subjects": ["Audimax", "Seminarraum Nord"], "fields": []}
    second = {"shape": "properties", "subjects": ["Audimax"], "fields": ["levels"]}
    answer, _ = ask(
        "Compare all their floors",
        {"request": first},
        {"request": second},
        targeted_recovery_only=False,
    )
    assert answer["cause"] == "plan-rejected"
    assert answer["trace"]["plans"][-1]["rejection"] == ["repair changed subjects"]


@pytest.mark.parametrize("field", ["floor", "level", "floor_numbers", "level_numbers"])
def test_levels_can_be_repaired_without_a_second_model_call(field):
    result, calls = ask(
        "What floor is this on?",
        {"request": {"shape": "properties", "subjects": ["Audimax"], "fields": [field]}},
    )
    assert len(calls) == 1 and result["kind"] == "answer"
    assert result["trace"]["plans"][-1]["plan"]["steps"][-1]["fields"] == ["levels"]


@pytest.mark.parametrize("field", ["floors", "storeys"])
def test_room_storeys_are_levels_and_building_storeys_are_a_count(field):
    request = {"shape": "properties", "fields": ["ref", field]}
    result, calls = ask(
        "Which floors is room 107 on?",
        {"request": {**request, "place": ["50.34"], "subjects": ["room 107"]}},
    )
    assert len(calls) == 1 and result["kind"] == "answer"
    assert result["trace"]["plans"][-1]["plan"]["steps"][-1]["fields"] == ["ref", "levels"]
    assert "levels: not recorded" in result["segments"][0]["text"]
    _, calls = ask(
        "How many storeys does the building have?",
        {"request": {**request, "subjects": ["building 50.34"]}},
        {"replacements": []},
    )
    assert calls[1]["unknown"] == [field]


def test_targeted_recovery_skips_general_replan_and_retains_field_repair():
    request = {"shape": "properties", "subjects": ["Audimax"]}
    rejected, calls = ask("Which levels?", {"request": request})
    assert rejected["cause"] == "plan-rejected"
    assert len(calls) == len(rejected["trace"]["plans"]) == 1
    for field, replies in [("floor", []), ("mapped_levels", [{"replacements": ["levels"]}])]:
        turn, calls = ask("Which levels?", {"request": {**request, "fields": [field]}}, *replies)
        assert turn["kind"] == "answer"
        assert turn["recovery"] == "repaired"
        assert len(calls) == 1 + len(replies)


@pytest.mark.parametrize("targeted", [True, False])
def test_group_change_accepts_only_the_same_visible_place(targeted):
    base = {"shape": "properties", "relation": "individual", "fields": ["capacity"]}
    first, _ = ask(
        "Which hall fits 90 people?", {**base, "subjects": ["Audimax", "Seminarraum Nord"]}
    )
    question = "If two of our original group cancel, how many spare seats in that hall?"
    for subjects in [
        ["Audimax"],
        ["Seminarraum Nord"],
        ["room 107"],
        ["Serverraum"],
        ["Audimax", "Seminarraum Nord"],
        ["??"],
    ]:
        replies = [{**base, "subjects": subjects}]
        if not targeted and subjects != ["Audimax"]:
            replies.append({**base, "subjects": ["@selected"]})
        turn, calls = ask(question, *replies, state=first["state"], targeted_recovery_only=targeted)
        assert len(calls) == len(replies)
        if subjects == ["Audimax"]:
            assert turn["state"]["party"] == {"people": 88}
            assert "132 to spare" in turn["segments"][-1]["text"]
            assert turn["recovery"] == "not-needed"
        else:
            assert turn["cause"] == "plan-rejected"


def test_explicit_fit_keeps_the_chosen_hall_even_when_listing_capacities():
    selected, _ = ask(
        "For 90 attendees, which hall fits us? List both capacities",
        {
            "shape": "properties",
            "subjects": ["Audimax", "Seminarraum Nord"],
            "fields": ["capacity"],
            "relation": "listed",
        },
    )
    assert selected["state"]["party"] == {"people": 90}
    assert selected["state"]["place"] == "osm:way/1002"
    missing, calls = ask("Will our whole group fit in Seminarraum Nord?")
    assert missing["kind"] == "clarification" and not calls
    assert missing["state"]["party"] == {"people": None}


def test_timetable_fragment_needs_a_building_before_anything_else():
    result, calls = ask("My timetable says room 107")
    assert result["kind"] == "clarification" and not calls
    assert len(result["state"]["pending"]["candidates"]) == 2


def test_booking_as_background_does_not_preempt_a_room_lookup():
    result, _ = ask(
        "My booking says Audimax. What is the seating capacity?",
        {"request": {"shape": "properties", "subjects": ["Audimax"], "fields": ["capacity"]}},
    )
    assert result["kind"] == "answer"
    assert "220" in result["segments"][0]["text"]


def test_visible_room_label_before_a_location_request():
    result, calls = ask("Audimax, whereabouts?")
    assert result["state"]["place"] == "osm:way/1002" and not calls


@pytest.mark.parametrize(
    "prompt",
    [
        "Is the elevator working right now?",
        "Free rn?",
        "Book three seats for me",
        "Please turn the heating down",
        "What's the current temperature?",
    ],
)
def test_static_records_cannot_verify_live_information_or_actions(prompt):
    result, calls = ask(prompt)
    assert not calls and result["cause"] == "unsupported-question"
    assert "can't" in result["segments"][0]["text"] or "don't" in result["segments"][0]["text"]


def test_requested_fields_and_comparison_subjects_are_required():
    lookup = {"request": {"shape": "properties", "subjects": ["Audimax"], "fields": ["capacity"]}}
    answer, _ = ask("Audimax capacity and levels?", lookup)
    assert "levels: 0;1" in answer["segments"][0]["text"]
    answer, _ = ask("Compare Audimax and Seminarraum Nord levels", lookup)
    assert answer["kind"] == "abstention"


def test_revised_party_keeps_the_resolved_room():
    initial, _ = ask(
        "Could Audimax hold 219 people?",
        {"shape": "properties", "subjects": ["Audimax"], "relation": "individual"},
    )
    for followup in ("Two more just showed up, still okay?", "+2 more now, still ok?"):
        result, calls = ask(followup, state=initial["state"])
        assert not calls
        assert result["state"]["party"] == {"people": 221}
        assert "short by 1" in result["segments"][-1]["text"]


def test_visible_type_specifications_are_cited_once():
    store = fixture.store()
    store._types[fixture.LIGHT_B1] = store._types[fixture.LIGHT_B1].model_copy(
        update={"model": Value.sourced("L-214")}
    )
    result, calls = ask(
        "Which model is listed for Light Fixture B1?",
        {
            "request": {
                "shape": "asset-properties",
                "asset_type": "Light Fixture B1",
                "fields": ["model"],
            }
        },
        store=store,
    )
    assert "model" in calls[0]["venue"]["attributes"]
    [line] = result["segments"]
    assert "Generated type model: L-214" in line["text"]
    [citation] = [c for c in line["citations"] if c.get("attribute") == "model"]
    assert citation["type_id"] == fixture.LIGHT_B1 and not citation.get("asset_id")


def test_recorded_count_needs_the_filter_and_interval_needs_a_job():
    base = {"asset_type": "lights", "place": ["Audimax"]}
    plan = compile_intent(
        json.dumps({"request": {**base, "shape": "asset-containment"}}),
        question="How many lights have a serial number recorded?",
    )
    assert plan.shape == "attribute-filter"
    assert plan.steps[-1].filters[0].attribute == "serial_number"
    plan = compile_intent(
        json.dumps({"request": {**base, "shape": "asset-properties", "fields": ["service_event"]}}),
        question="What is the maintenance interval for the lights?",
    )
    assert plan.shape == "asset-maintenance"
    assert plan.steps[-1].tool == "maintenance_tasks"


def test_route_must_cover_explicit_buildings_even_with_matching_room_numbers():
    venue = campus().venue(fixture.SNAPSHOT, Persona.VISITOR)
    endpoints = {"osm:way/1002", "osm:way/1003"}
    assert visitor.route_covers_buildings("Room 107 in building 50.34", venue, endpoints)
    assert not visitor.route_covers_buildings("Room 107 in building 30.10", venue, endpoints)


def test_scoped_room_and_prior_building_are_revalidated():
    result, _ = ask(
        "What floor is 107 in 50.34 on?",
        {"request": {"shape": "place-location", "place": ["Mini Campus", "50.34", "room 107"]}},
    )
    assert result["state"]["place"] == "osm:way/1003"
    changed, calls = ask("Oops, meant 108. Which floor?", state=result["state"])
    assert not calls and changed["kind"] == "abstention"
