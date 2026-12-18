"""Visitor questions without a scripted planner or a particular campus directory."""

from fastapi.testclient import TestClient

import fixture
import papers
from spatial_core.records import Persona, VisibleSpace
from spatial_core.search import IndexRef
from spatial_service import visitor
from spatial_service.app import create_app
from spatial_service.conversation import ConversationState
from spatial_service.intent import direct_intent
from spatial_service.store import MemoryStore
from test_turn import ask


def halls(*extra: tuple[str, str]) -> MemoryStore:
    spaces = fixture.spaces()
    floor = next(s for s in spaces if s.id == "floor:way/100:0")
    visible = fixture.visible()
    for key, name in (("a", "Lovelace Hörsaal"), ("b", "East Hs"), *extra):
        spaces.append(fixture._space(key, "room", floor, name=name))
        visible.append(VisibleSpace(space_id=key, persona=Persona.VISITOR))
    return MemoryStore(
        fixture.SNAPSHOT, spaces, visible, index=IndexRef(papers.INDEX, papers.EMBEDDING)
    )


def test_hall_aliases_and_a_missing_subject() -> None:
    store = halls()
    app = create_app(store, fixture.llm(None, None, []), documents=papers.documents())
    client = TestClient(app)
    for question, key in (("Lovelace Hall location?", "a"), ("Where is East lecture hall?", "b")):
        turn = client.post("/turn", json={"persona": "visitor", "question": question}).json()
        assert turn["state"]["place"] == key
        assert turn["llm_calls"] == []
    question = "Headphones for my hall, where?"
    turn = client.post("/turn", json={"persona": "visitor", "question": question}).json()
    assert turn["kind"] == "clarification"
    assert "Which lecture hall" in turn["segments"][0]["text"]
    assert {c["space_id"] for c in turn["candidates"]} == {"a", "b"}
    assert turn["llm_calls"] == []
    state = ConversationState.model_validate(turn["state"])
    venue = store.venue(fixture.SNAPSHOT, Persona.VISITOR)
    resolved = direct_intent("Audimax", venue, state, papers.documents())
    assert resolved and resolved.query == f"Audimax\n{question}"


def test_a_named_correction_overrides_the_old_subject_and_hidden_pages_stay_hidden() -> None:
    venue = papers.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    docs = papers.documents()
    assert "Serverraum" not in {title for title, _ in docs.guide_catalogue(venue)}
    setup = ask("visitor", "Where is Informatik?", fixture.where("Informatik"))
    state = ConversationState.model_validate(setup["state"])
    intent = direct_intent("Sorry, Audimax lift hours instead?", venue, state, docs)
    assert intent and intent.place[0].text == "Audimax" and not intent.place[0].refers
    assert direct_intent("Audimax lift manual?", venue, state, docs) is None
    assert direct_intent("Route to the Audimax lift", venue, state, docs) is None


def test_shared_words_cannot_choose_between_guides_or_select_a_hidden_scope() -> None:
    venue = papers.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    titles = [
        ("50.34 West Hall", "osm:way/100"),
        ("30.10 West Hall", "osm:way/200"),
        ("50.34 Hörsaal 37", "osm:way/100"),
        ("Hidden Hs", "osm:way/1009"),
    ]
    assert visitor.page("West Hall lift?", venue, titles) is None
    assert visitor.page("Hidden lift?", venue, titles) is None
    assert visitor.page("My hall has 37 steps?", venue, titles) is None
    assert visitor.page("Hall 37 ramp?", venue, titles) == ("50.34 Hörsaal 37", "building 50.34")


def test_short_answers_follow_the_actual_order_and_building_of_the_choices() -> None:
    first = ask("visitor", "Where is room 107?", fixture.where("107"))
    choices = first["candidates"]
    for reply, expected in (
        ("The last one.", choices[-1]),
        ("The one in 30.10, please.", choices[0]),
    ):
        turn = ask("visitor", reply, None, state=first["state"])
        assert turn["state"]["place"] == expected["space_id"]
        assert turn["llm_calls"] == []


def test_spoken_digits_and_implicit_room_preserve_building_and_candidate_order() -> None:
    for question in ("Room number, 107. Where is it?", "Where is room one oh seven?"):
        first = ask("visitor", question, None)
        assert first["kind"] == "clarification"
        reply = ask(
            "visitor", "That second option in 50.34, where is 107?", None, state=first["state"]
        )
        assert reply["state"]["place"] == "osm:way/1003"
        assert reply["trace"]["references"][0]["ordinal"] == 2
    for question in (
        "How do I find 107 inside block 50.34?",
        "Where in 50.34 is the room marked 107?",
    ):
        assert ask("visitor", question, None)["state"]["place"] == "osm:way/1003"


def test_grounded_choice_cannot_change_the_selected_place() -> None:
    from spatial_service.intent import GuideOption, select

    venue = papers.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    option = direct_intent(
        "Can I roll straight into the Audimax?", venue, documents=papers.documents()
    )
    assert isinstance(option, GuideOption)
    assert select(option, '{"action":"guide","place":"Serverraum"}') is None
    assert select(option, '{"action":"other"}') is None
    chosen = select(option, '{"action":"guide"}')
    assert chosen and chosen.place[0].text == "Audimax"
    assert visitor.guide_topic("Where is the ramp for a manual wheelchair?")
    assert not visitor.guide_topic("Where is the manual for this lift?")


def test_classification_falls_back_with_the_same_call_budget() -> None:
    for plan, expected in ((fixture.where("Audimax"), "answer"), ("invalid", "abstention")):
        replies = iter(['{"action":"other"}', plan])
        turn = papers.ask(
            "visitor", "Which floor is the Audimax on?", lambda _, answers=replies: next(answers)
        )
        assert turn["kind"] == expected
        assert [c["purpose"] for c in turn["llm_calls"]] == ["planning", "planning"]
        assert not turn["trace"]["documents"]


def test_new_location_clears_the_guide_and_credentials_never_request_inventory() -> None:
    first = ask("visitor", "Where is Informatik?", fixture.where("Informatik"))
    prior = {**first["state"], "guide": "Lovelace Hall"}
    next_place = ask("visitor", "Where is room 107 in building 50.34?", None, state=prior)
    assert next_place["state"]["place"] == "osm:way/1003"
    assert "guide" not in next_place["state"]
    turn = ask("visitor", "The network password there?", None, state=prior)
    assert turn["cause"] == "unsupported-question"
    assert not turn["llm_calls"]


def test_dimensions_in_asset_names_do_not_bind_to_a_room() -> None:
    venue = papers.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    for question in (
        "Where are the ball valves 50 mm in 50.34 level 1?",
        "Where is the 107 inch screen in 50.34?",
    ):
        assert direct_intent(question, venue) is None


def test_facility_words_alone_do_not_decide_between_guides_and_operations() -> None:
    from spatial_service.intent import GuideOption, Intent, select
    from spatial_service.plan import QuestionShape

    venue = papers.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    docs = papers.documents()
    access = direct_intent("Are there stairs at the Audimax door?", venue, documents=docs)
    assert isinstance(access, Intent) and access.shape == QuestionShape.PLACE_DOCUMENT
    for question in (
        "Is the Audimax elevator in service on Saturdays?",
        "When was the Audimax hearing loop installed?",
        "How many kHz should I set my Audimax receiver to?",
        "When was the Audimax lift last serviced?",
        "How many microphones are installed in the Audimax?",
    ):
        option = direct_intent(question, venue, documents=docs)
        assert isinstance(option, GuideOption)
        assert select(option, '{"action":"other"}') is None
        guide = select(option, '{"action":"guide"}')
        assert guide and guide.shape == QuestionShape.PLACE_DOCUMENT
        assert guide.place[0].text == "Audimax"
    for question in (
        "Where is the nearest staircase to Audimax?",
        "List the Audimax microphone inventory",
        "Show the repair manual for the Audimax lift",
        "How many lights are installed in the Audimax?",
        "Who serviced the Audimax doors?",
    ):
        assert direct_intent(question, venue, documents=docs) is None


def test_installed_facility_type_cannot_turn_into_inventory() -> None:
    from spatial_service.intent import Intent, compile_intent
    from spatial_service.plan import QuestionShape

    venue = papers.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    docs = papers.documents()
    inventory = Intent(shape=QuestionShape.ASSET_CONTAINMENT).model_dump_json()
    for question in (
        "What sort of hearing loop is installed in the Audimax?",
        "Which type of ramp was installed at Audimax?",
        "What kind of lift is installed in Audimax?",
    ):
        decision = direct_intent(question, venue, documents=docs)
        assert isinstance(decision, Intent) and decision.shape == QuestionShape.PLACE_DOCUMENT
        assert compile_intent(inventory, question=question).shape == QuestionShape.UNSUPPORTED
    for question in (
        "How many of each type of lift are installed in the Audimax?",
        "Which type of lights are installed by the Audimax ramp?",
        "When was the Audimax lift installed?",
    ):
        assert not visitor.guide_topic(question)


def test_destination_only_requests_use_the_map_without_a_route_origin() -> None:
    venue = halls(("suffix", "Hall A")).venue(fixture.SNAPSHOT, Persona.VISITOR)
    assert visitor.location("Where is a seminar in East lecture theatre?", venue) == ["East Hs"]
    assert visitor.location("How can we get to lecture theater A?", venue) == ["Hall A"]
    assert visitor.location("Where is a lecture hall?", venue) == []
    assert visitor.location("Where is the A theatre?", venue) == ["Hall A"]
    assert visitor.location("Need directions to rm. 107 from here", venue) == ["room 107"]
    assert visitor.location("From the invitation I got rm 107. Where is it?", venue) == ["room 107"]
    assert visitor.location("50.34, rm 007, where is that?", venue) == [
        "building 50.34",
        "room 007",
    ]
    for question in (
        "How do I get to room 107 from the cafe?",
        "Directions from room 107 to East Hall",
        "Route to the lift in East Hall",
        "Walking distance between East Hall and room 107?",
    ):
        assert direct_intent(question, venue, documents=papers.documents()) is None


def test_a_barrier_question_is_distinct_from_navigation_and_inventory() -> None:
    from spatial_service.intent import Intent
    from spatial_service.plan import QuestionShape

    venue = halls().venue(fixture.SNAPSHOT, Persona.VISITOR)
    docs = papers.documents()
    for question in (
        "Does the route into the Audimax pose barriers for wheelchair users?",
        "Which Audimax door can I roll through?",
        "Audimax earphones available?",
    ):
        decision = direct_intent(question, venue, documents=docs)
        assert isinstance(decision, Intent) and decision.shape == QuestionShape.PLACE_DOCUMENT
        assert decision.place[0].text == "Audimax"
    for question in ("Show a wheelchair route to Audimax", "Audimax headset inventory"):
        assert direct_intent(question, venue, documents=docs) is None
    for question in ("Where can I borrow headsets for the lecture?", "Earphones for the talk?"):
        decision = direct_intent(question, venue, documents=docs)
        assert isinstance(decision, Intent) and decision.place[0].text == "lecture hall"
    numbered = [("50.34 Hörsaal 45", "osm:way/100")]
    assert visitor.page("45 lecture theater entrance?", venue, numbered)
    assert not visitor.page("45 steps into my lecture theatre?", venue, numbered)


def test_failed_guide_setup_can_rebind_only_a_recent_unique_visible_page() -> None:
    from spatial_service.intent import Intent

    venue = papers.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    docs = papers.documents()
    setup = papers.ask("visitor", "Is the Audimax gallery accessible?", None, papers.saying())
    assert setup["cause"] == "ungrounded"
    prior = ConversationState.model_validate(setup["state"])
    assert prior.place is None and prior.guide is None
    answer = papers.ask("visitor", "What about the entrance?", None, state=setup["state"])
    assert answer["kind"] == "answer"
    assert answer["state"]["place"] == papers.AUDIMAX
    assert [c["purpose"] for c in answer["llm_calls"]] == ["composition"]
    reply = direct_intent("And the headset pickup?", venue, prior, docs)
    assert isinstance(reply, Intent) and reply.place[0].text == "Audimax"
    assert reply.query == "Audimax\nAnd the headset pickup?"
    for previous in ("Serverraum lift?", "Audimax warranty?", "What time is it?"):
        state = prior.model_copy(update={"questions": [previous]})
        assert direct_intent("And the headset pickup?", venue, state, docs) is None
    assert direct_intent("Entrance to room 107?", venue, prior, docs) is None


def test_conversational_selections_bind_only_one_offered_position() -> None:
    first = ask("visitor", "Where is room 107?", None)
    for question in (
        "I meant the second place you offered. Where is it?",
        "I'll go with that final choice, please.",
        "Option two thanks",
    ):
        turn = ask("visitor", question, None, state=first["state"])
        assert turn["state"]["place"] == first["candidates"][1]["space_id"]
        assert turn["llm_calls"] == []
    state = ConversationState.model_validate(first["state"])
    venue = fixture.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    for question in (
        "Not the first choice",
        "First one or second one?",
        "The second floor",
        "The last one in building 30.10",
        "Second place in room 301",
    ):
        assert visitor.candidate(question, venue, state) is None


def test_full_guide_name_can_disambiguate_only_strictly_weaker_matches() -> None:
    venue = fixture.store().venue(fixture.SNAPSHOT, Persona.VISITOR)
    titles = [
        ("50.34 North Engineering HS", "osm:way/100"),
        ("30.10 South Engineering HS", "osm:way/200"),
        ("30.10 North Biology HS", "osm:way/200"),
    ]
    match = visitor.page("Phone for North Engineering lecture hall?", venue, titles)
    assert match == ("50.34 North Engineering HS", "building 50.34")
    assert visitor.page("Engineering Hall", venue, titles) is None
    assert visitor.page("North Engineering and South Engineering halls", venue, titles) is None
    assert (
        visitor.page(
            "North Engineering", venue, [*titles, ("30.10 Engineering North HS", "osm:way/200")]
        )
        is None
    )


def test_guide_heading_must_keep_the_building_and_exclude_field_values() -> None:
    from spatial_core.search import guide_alias

    title = "11.20 Bibliothek"
    assert guide_alias(title, "11.20 Library") == "11.20 Library"
    assert guide_alias(title, "11.21 Library") == title
    assert guide_alias(title, "11.20 Contact: 12345") == title
    assert guide_alias(title, "Telephone: 12345") == title
