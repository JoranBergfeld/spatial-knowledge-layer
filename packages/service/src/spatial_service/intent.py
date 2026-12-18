"""The model extracts arguments. Only the host chooses tools, order and references."""

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator

from spatial_service import capacity, maintenance, visitor
from spatial_service.conversation import ConversationState, Party
from spatial_service.places import (
    BUILDING,
    Outcome,
    Venue,
    hall_words,
    label,
    normalise,
    resolve_place,
    tier,
)
from spatial_service.plan import (
    ALTERNATIVES_CAP,
    DECLINED,
    FILTER_CAP,
    MENTION_CAP,
    ROUTE_STEP_CAP,
    STEP_CAP,
    CapacityCalculation,
    Filter,
    FilterTest,
    FollowUpTarget,
    Plan,
    Predicate,
    QuestionShape,
    Refers,
)
from spatial_service.plan_check import PlanRejected, parse_plan
from spatial_service.recovery import TriggerKind
from spatial_service.requests import CapacityIntent as CapacityIntent
from spatial_service.requests import CombinedIntent, FieldRepair
from spatial_service.requests import LookupIntent as LookupIntent
from spatial_service.retrieval import Documents, Retriever, anchors_of_place


class Name(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=MENTION_CAP)
    refers: Refers | None = None

    @field_validator("refers", mode="before")
    @classmethod
    def _literal_name(cls, value: Any, info: ValidationInfo) -> Any:
        # A first-turn literal cannot point into absent history. Do this before
        # validating Refers, since the model can even invent an invalid ordinal.
        question = (info.context or {}).get("fresh_question")
        name = normalise(info.data.get("text", ""))
        if name in {"there", "it", "that", "that one", "the second one", "here"}:
            return value
        if question and name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", normalise(question)):
            return None
        return value


class Destination(Name):
    kind: Literal["place", "description", "asset-type", "asset"] = "place"
    within: list[Name] = Field(default=[], max_length=STEP_CAP)


class Intent(BaseModel):
    """Host representation after translating one operation."""

    calculate: CapacityCalculation | None = None
    model_config = ConfigDict(extra="forbid")
    shape: QuestionShape
    subjects: list[Name] = Field(default=[], max_length=STEP_CAP)
    fields: list[str] = Field(default=[], max_length=10)
    where: list[Predicate] = Field(default=[], max_length=FILTER_CAP)
    place: list[Name] = Field(default=[], max_length=STEP_CAP)
    asset_type: Name | None = None
    asset: Name | None = None
    filters: list[Filter] = Field(default=[], max_length=FILTER_CAP)
    by: str | None = None
    query: str | None = None
    destinations: list[Destination] = Field(default=[], max_length=ROUTE_STEP_CAP)
    step_free: bool = False
    alternatives: int = Field(default=1, ge=1, le=ALTERNATIVES_CAP)


class _Capacity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: Literal["properties", "unsupported"]
    subjects: list[Name] = Field(default=[], max_length=STEP_CAP)
    place: list[Name] = Field(default=[], max_length=STEP_CAP)
    fields: list[str] = Field(default=[], max_length=10)
    relation: Literal["listed", "combined", "individual", "loads"]


_BUILDING = re.compile(r"\bbuilding\s+(\d[\w.-]*\w|\d)\b", re.I)
_GUIDE = re.compile(
    r"\b(?:page|guide)\s+for\s+(?:the\s+)?(?:[\w -]+?\bhall\s+in\s+)?building\s+", re.I
)


class GuideOption(BaseModel):
    """The host binds one visible subject. The model may only accept or decline it."""

    title: str
    available_topics: list[str]
    intent: Intent


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["guide", "other", "unsupported"]


def select(option: GuideOption, text: str) -> Intent | None:
    try:
        decision = Decision.model_validate_json(text)
    except ValidationError:
        return None
    if decision.action == "guide":
        return option.intent
    if decision.action == "unsupported":
        return Intent(shape=QuestionShape.UNSUPPORTED)
    return None


def direct_intent(
    question: str,
    venue: Venue,
    state: ConversationState | None = None,
    documents: Documents | None = None,
) -> Intent | GuideOption | None:
    """Ground explicit references first. Return an option when the speech act is unclear."""
    if len(question) > 200:
        return None
    if state and state.place and not state.pending:
        corrected = re.fullmatch(
            r"(?:(?:oops|wait|actually|sorry)[, ]+)?(?:i (?:meant|mean)|meant|it['’]?s|"
            r"make that) (?:room )?(-?\d[\w.-]*?)(?: in (?:that|the same) building)"
            r"?(?:[,. ]+(?:which|what) (?:floor|level)(?: is (?:it|that|that one) on)?)?",
            normalise(question),
        )
        if (
            corrected
            and state.since.get("place") == state.turns
            and tier(venue.spaces[state.place]) == "room"
            and state.questions
            and (
                visitor.is_location(state.questions[-1])
                or re.search(r"\b(?:floor|level)\b", state.questions[-1], re.I)
            )
        ):
            return Intent(
                shape=QuestionShape.PLACE_LOCATION,
                place=[
                    Name(text="building", refers=Refers(to=FollowUpTarget.BUILDING)),
                    Name(text="room " + corrected[1]),
                ],
            )
        if (
            state.questions
            and state.since.get("place") == state.turns
            and (size := capacity.followup_size(question))
            and "capacity" in venue.spaces[state.place].attributes
        ):
            return Intent(
                shape=QuestionShape.PROPERTIES,
                subjects=[Name(text="there", refers=Refers(to=FollowUpTarget.EARLIER_TURN))],
                fields=["capacity"],
                calculate=CapacityCalculation(operation="fit", people=size),
            )
        if (
            state.asset_types
            and len(state.asset_types) == 1
            and state.since.get("asset_types") == state.turns
            and state.since.get("place") == state.turns
            and not state.constraints
            and re.fullmatch(
                r"(?:what about |and |wait,? |actually,? )?(?:the |just )?"
                r"(?:total(?: count)? )?(?:for |in |across )?(?:the )?(?:whole|entire) "
                r"(?:building|bldg)(?: (?:instead|count for those|instead, same item))?",
                normalise(question),
            )
        ):
            return Intent(
                shape=QuestionShape.ASSET_CONTAINMENT,
                place=[Name(text="building", refers=Refers(to=FollowUpTarget.BUILDING))],
                asset_type=Name(text="same type", refers=Refers(to=FollowUpTarget.EARLIER_TURN)),
            )
    if visitor.has_credentials(question):
        return Intent(shape=QuestionShape.UNSUPPORTED)
    if (
        state
        and state.place
        and state.party
        and not state.pending
        and (
            size := (
                capacity.reply(question)
                if state.party.people is None
                else capacity.selected_change(question, state.party.people)
            )
        )
    ):
        return Intent(
            shape=QuestionShape.PROPERTIES,
            subjects=[Name(text="there", refers=Refers(to=FollowUpTarget.EARLIER_TURN))],
            fields=["capacity"],
            calculate=CapacityCalculation(operation="fit", people=size),
        )
    if (
        capacity.needs_headcount(question)
        and not visitor.mixed_sources(question)
        and not (state and state.pending)
    ):
        # A named, unique venue is enough to bind a headcount clarification.
        names = [
            m["label"]
            for m in visitor.property_matches(question, venue)
            if re.search(rf"(?<!\w){re.escape(m['label'])}(?!\w)", question, re.I)
        ]
        if len(names) == 1 and not re.search(
            r"\b(?:or|and|versus|vs|either|both)\b", question, re.I
        ):
            name = names[0]
            return Intent(
                shape=QuestionShape.PROPERTIES, subjects=[Name(text=name)], fields=["capacity"]
            )
    if state and state.awaiting:
        return None
    if capacity.requested(question) or (
        state and state.party and capacity.revised_size(question, state.party.people)
    ):
        return None
    if state and state.pending and state.questions:
        # Repeated clarifications must resume the original question.
        offered_at = state.pending.turn or state.turns
        offset = state.turns - offered_at + 1
        previous = (
            state.questions[-offset] if 1 <= offset <= len(state.questions) else state.questions[-1]
        )
        if visitor.property_question(previous):
            return None
        if (
            visitor.guide_topic(previous)
            and state.pending.mention == "lecture hall"
            and isinstance(documents, Retriever)
            and len(question.split()) <= 5
            and not visitor.guide_topic(question)
        ):
            selected = visitor.page(question, venue, documents.guide_catalogue(venue))
            if selected:
                title, scope = selected
                return Intent(
                    shape=QuestionShape.PLACE_DOCUMENT,
                    place=[Name(text=scope)],
                    query=f"{title}\n{previous}"[:200],
                )
        if (
            visitor.is_location(previous)
            or visitor.guide_topic(previous)
            or state.pending.mention.startswith("room ")
        ):
            ordinal = visitor.candidate(question, venue, state)
            if ordinal:
                choice = Name(
                    text=question, refers=Refers(to=FollowUpTarget.CANDIDATE, ordinal=ordinal)
                )
                if visitor.guide_topic(previous):
                    return Intent(
                        shape=QuestionShape.PLACE_DOCUMENT, place=[choice], query=previous[:200]
                    )
                return Intent(shape=QuestionShape.PLACE_LOCATION, place=[choice])
    if visitor.mixed_sources(question) or visitor.property_question(question):
        # A hall guide cannot establish the attributes of a particular room.
        return None
    if names := visitor.location(question, venue):
        return Intent(shape=QuestionShape.PLACE_LOCATION, place=[Name(text=n) for n in names])
    # The guide is about the building. A hall or facility is a search term.
    if re.search(r"\b(?:manual(?! (?:wheel)?chair)|handbook|guides|pages)\b", question, re.I):
        return None
    buildings = list(_BUILDING.finditer(question))
    guide = _GUIDE.search(question)
    if guide and len(buildings) == 1 and guide.end() == buildings[0].start(1):
        scope = buildings[0].group()
        found = resolve_place(venue, scope)
        if found.outcome != Outcome.RESOLVED or tier(venue.spaces[found.ids[0]]) != BUILDING:
            return None
    elif (
        not buildings
        and venue.root
        and (root := label(venue.root))
        and re.search(rf"\b{re.escape(root)}\s+accessibility (?:guide|page)\b", question, re.I)
    ):
        scope = root
    elif (
        isinstance(documents, Retriever) and len(buildings) <= 1 and not visitor.unrelated(question)
    ):
        return _guide_option(question, venue, state, documents)
    else:
        return None
    return Intent(shape=QuestionShape.PLACE_DOCUMENT, place=[Name(text=scope)], query=question)


def _guide_option(
    question: str, venue: Venue, state: ConversationState | None, documents: Retriever
) -> Intent | GuideOption | None:
    titles = documents.guide_catalogue(venue)
    if not titles:
        return None
    explicit = visitor.page(question, venue, titles)
    if not explicit:
        translated = documents.guide_catalogue(venue, translated=True)
        if match := visitor.page(question, venue, translated):
            explicit, titles = match, translated
    building = _BUILDING.search(question)
    known_topic = visitor.guide_topic(question)
    omitted = "hall" not in hall_words(question) or bool(
        re.search(r"\b(?:this|that|same) (?:lecture )?hall\b", question, re.I)
    )
    scoped = building or re.search(r"\b(?:room|raum|rm)\b|\d+\.\d+", question, re.I)
    # An abstention may have left no resolved place. Recover only the immediately
    # preceding explicit subject, using the current persona's visible catalogue.
    if (
        not explicit
        and omitted
        and not scoped
        and state
        and state.questions
        and not state.pending
        and state.since.get("place") != state.turns
        and visitor.guide_topic(state.questions[-1])
        and visitor.facility(question)
    ):
        explicit = visitor.page(state.questions[-1], venue, titles)
    if explicit:
        title, scope = explicit
        if building and normalise(building.group()) != normalise(scope):
            return None
        place = Name(text=scope)
    elif scoped:
        return None
    elif (
        state
        and state.place
        and not state.pending
        and state.questions
        and (state.since.get("place") == state.turns or re.search(r"\bthere\b", question, re.I))
        and omitted
    ):
        # The client-held title may narrow the question only inside a revalidated scope.
        anchors = anchors_of_place(venue, state.place).space_ids
        visible = {name for name, key in titles if key in anchors}
        subject = label(venue.spaces[state.place])
        if not subject or not visible:
            return None
        title = state.guide if state.guide and state.guide in visible else subject
        place = Name(text="there", refers=Refers(to=FollowUpTarget.EARLIER_TURN))
        known_topic = known_topic and bool(
            state.guide in visible
            or re.search(
                r"\b(?:there|that (?:same )?(?:hall|building)|same (?:hall|place))\b",
                question,
                re.I,
            )
        )
    elif "hall" in hall_words(question) or (
        known_topic and re.search(r"\b(?:lecture|talk|presentation)\b", question, re.I)
    ):
        if resolve_place(venue, "lecture hall").outcome != Outcome.AMBIGUOUS:
            return None
        place = Name(text="lecture hall")
        title = ""
    else:
        return None
    query = f"{title}\n{question}" if title and len(title) + 1 + len(question) <= 200 else question
    intent = Intent(shape=QuestionShape.PLACE_DOCUMENT, place=[place], query=query)
    if known_topic:
        return intent
    topics = {topic for (name, _), labels in titles.items() if name == title for topic in labels}
    return GuideOption(
        title=title or "unspecified lecture hall",
        available_topics=sorted(topics)[:12],
        intent=intent,
    )


def repair_fields(
    text: str, operation: dict[str, Any], unknown: list[str], available: list[str]
) -> str:
    """Replace only invalid column names. A repair cannot edit scope or filters."""
    try:
        replacements = FieldRepair.model_validate_json(text).replacements
    except ValidationError as error:
        raise PlanRejected(TriggerKind.PLAN_INVALID, ["invalid property repair"]) from error
    if not replacements:
        return json.dumps({"request": {"shape": "unsupported"}})
    if len(replacements) != len(unknown) or not set(replacements) <= set(available):
        raise PlanRejected(
            TriggerKind.PLAN_INVALID, ["use a visible equivalent for each missing property"]
        )
    change = dict(zip(unknown, replacements, strict=True))
    fields = [change.get(field, field) for field in operation["fields"]]
    if len(set(fields)) != len(set(operation["fields"])):
        raise PlanRejected(TriggerKind.PLAN_INVALID, ["repair would merge distinct fields"])
    return json.dumps({"request": {**operation, "fields": fields}})


def _operand(value: str) -> dict[str, Any]:
    """Only explicit reference tokens can address earlier state."""
    if not value.startswith("@"):
        return {"text": value}
    if value in ("@selected", "@building", "@floor"):
        target = "earlier-turn" if value == "@selected" else value[1:]
        return {"text": value, "refers": {"to": target}}
    if re.fullmatch(r"@[1-9][0-9]*", value):
        return {"text": value, "refers": {"to": "candidate", "ordinal": int(value[1:])}}
    raise PlanRejected(
        TriggerKind.PLAN_INVALID, ["unknown reference, use a visible name or offered choice"]
    )


def _operands(data: dict[str, Any]) -> dict[str, Any]:
    shape = data["shape"]
    if shape in ("asset-properties", "find-places"):
        data["shape"] = "properties"
    if shape == "clarify":
        # No tools or data access. The caller renders the validated missing slot.
        return {"shape": "unsupported"}
    if shape == "asset-properties" and not (data.get("asset_type") or data.get("asset")):
        raise PlanRejected(TriggerKind.PLAN_INVALID, ["select equipment by type or prior asset"])
    if shape == "route":
        data["place"] = data.pop("origin")
        for stop in data["destinations"]:
            stop.update(_operand(stop["text"]))
            stop["within"] = [_operand(n) for n in stop["within"]]
    for key in ("place", "subjects"):
        if key in data:
            data[key] = [_operand(n) for n in data[key]]
    for key in ("asset_type", "asset"):
        if key in data:
            data[key] = _operand(data[key])
    return data


def _parse(text: str, question: str, fresh: bool, party: Party | None) -> Intent:
    context = {"fresh_question": question if fresh else None}
    raw = json.loads(text)
    if not isinstance(raw, dict):
        return Intent.model_validate(raw, context=context)
    if "request" in raw:
        mixed = visitor.mixed_sources(question)
        schema = CombinedIntent if mixed else LookupIntent
        operation = schema.model_validate(raw).request
        raw = _operands(operation.model_dump(mode="json", exclude_none=True))
        if mixed and raw["shape"] == "properties":
            raw["query"] = question[:MENTION_CAP]
    elif "relation" in raw and not any(
        isinstance(n, dict)
        for k in ("place", "subjects")
        if isinstance(raw.get(k), list)
        for n in raw[k]
    ):
        raw = _operands(CapacityIntent.model_validate(raw).model_dump(exclude_none=True))
    if isinstance(raw.get("shape"), str) and raw["shape"] in DECLINED:
        # A refusal runs no steps. Irrelevant references cannot grant it authority.
        if raw.keys() <= (Intent.model_fields.keys() | {"relation"}):
            return Intent(shape=raw["shape"])
    if "relation" in raw:
        request = _Capacity.model_validate(raw, context=context)
        people = capacity.group_size(question)
        if party and (updated := capacity.revised_size(question, party.people)):
            if not _selected(request.subjects) or request.place:
                raise PlanRejected(
                    TriggerKind.PLAN_INVALID, ["use the selected place for a group change"]
                )
            people = updated
        elif not capacity.requested(question):
            raise PlanRejected(TriggerKind.PLAN_INVALID, ["unexpected capacity request"])
        relation = request.relation
        if people and re.search(r"\b(?:trips|loads)\b", question, re.I):
            relation = "loads"
        elif people and re.search(r"\b(?:split|combined|between them)\b", question, re.I):
            relation = "combined"
        elif (
            relation == "listed"
            and people
            and re.search(r"\b(?:fits?|hold|accommodate|space for|big enough)\b", question, re.I)
        ):
            relation = "individual"
        calc = None
        if relation == "combined":
            calc = CapacityCalculation(operation="total", people=people)
        elif relation in ("individual", "loads") and people:
            calc = CapacityCalculation(
                operation="fit" if relation == "individual" else "trips", people=people
            )
        return Intent(
            shape=QuestionShape.PROPERTIES,
            subjects=request.subjects,
            place=request.place,
            fields=list(dict.fromkeys([*request.fields, "capacity"])),
            calculate=calc,
        )
    # A spurious optional calculation must not destroy an independent lookup.
    # Keep every subject, predicate, scope and requested field for normal validation.
    if (
        question
        and not capacity.requested(question)
        and not (party and capacity.revised_size(question, party.people))
        and (
            (
                raw.get("shape") == "properties"
                and isinstance(raw.get("fields"), list)
                and raw["fields"]
                and "capacity" not in raw["fields"]
            )
            or raw.get("shape") in ("place-location", "place-document")
        )
    ):
        raw.pop("calculate", None)
    return Intent.model_validate(raw, context=context)


def _selected(subjects: list[Name]) -> bool:
    return len(subjects) == 1 and subjects[0].refers == Refers(to=FollowUpTarget.EARLIER_TURN)


def _complete(intent: Intent, question: str) -> Intent:
    """Complete explicit requirements without guessing subjects or dropping constraints."""
    shape = intent.shape
    if not question or shape in DECLINED:
        return intent
    if (intent.asset_type or intent.asset) and not intent.filters and not intent.by:
        if (
            shape
            in (
                QuestionShape.ASSET_DOCUMENT,
                QuestionShape.ASSET_CONTAINMENT,
                QuestionShape.PROPERTIES,
            )
            and set(intent.fields) <= {"service_event", "service_due"}
            and maintenance.asks_interval(question)
            and not re.search(r"\b(?:manual|handbook|document|manufacturer)\b", question, re.I)
        ):
            return intent.model_copy(
                update={"shape": QuestionShape.ASSET_MAINTENANCE, "query": None, "fields": []}
            )
        if shape in (QuestionShape.ASSET_CONTAINMENT, QuestionShape.PROPERTIES):
            # A count of *all* assets cannot establish that any particular value is on file.
            if (
                intent.asset_type
                and not intent.asset
                and re.search(r"\b(?:any|how many|count)\b", question, re.I)
                and re.search(r"\b(?:manufacturer|model|serial number)\b", question, re.I)
                and re.search(r"\b(?:recorded|listed|on file)\b", question, re.I)
            ):
                if shape != QuestionShape.ASSET_CONTAINMENT or re.search(
                    r"\b(?:no|not|missing|without|unrecorded)\b", question, re.I
                ):
                    return Intent(shape=QuestionShape.UNSUPPORTED)
                keys = re.findall(r"\b(?:manufacturer|model|serial number)\b", question.lower())
                if len(keys) == 1:
                    predicate = Filter(
                        attribute=keys[0].replace(" ", "_"), test=FilterTest.RECORDED
                    )
                    return intent.model_copy(
                        update={"shape": QuestionShape.ATTRIBUTE_FILTER, "filters": [predicate]}
                    )
                return Intent(shape=QuestionShape.UNSUPPORTED)
    if shape != QuestionShape.PROPERTIES or intent.where or intent.query:
        return intent
    if len(intent.subjects) == 1 and re.search(
        r"\b(?:versus|vs|between them|compare .+ (?:to|with|and))\b", question, re.I
    ):
        return Intent(shape=QuestionShape.UNSUPPORTED)
    return intent


def compile_intent(
    text: str, *, question: str = "", fresh: bool = False, party: Party | None = None
) -> Plan:
    try:
        intent = _parse(text, question, fresh, party)
    except json.JSONDecodeError as error:
        raise PlanRejected(TriggerKind.PLAN_INVALID, ["invalid intent JSON"]) from error
    except ValidationError as error:
        raise PlanRejected(
            TriggerKind.PLAN_INVALID,
            [f"{'.'.join(map(str, e['loc'])) or 'intent'}: {e['msg']}" for e in error.errors()],
        ) from error
    intent = _complete(intent, question)
    shape = intent.shape
    # Compile compatible requests from their arguments, regardless of which
    # source the planner put first. Never infer a new subject from a guide.
    if shape in (QuestionShape.PLACE_DOCUMENT, QuestionShape.PROPERTIES):
        if intent.query and not intent.fields and not intent.calculate:
            shape = QuestionShape.PLACE_DOCUMENT
            if len(intent.subjects) == 1 and not intent.where:
                names = intent.place
                if not names or names[-1] != intent.subjects[0]:
                    names = [*names, *intent.subjects]
                intent = intent.model_copy(update={"place": names, "subjects": []})
        elif intent.fields or intent.calculate:
            shape = QuestionShape.PROPERTIES
            if len(intent.subjects) == 1 and intent.place[-1:] == intent.subjects:
                intent = intent.model_copy(update={"place": intent.place[:-1]})
            if intent.calculate and "capacity" not in intent.fields:
                intent = intent.model_copy(update={"fields": [*intent.fields, "capacity"]})
    if (
        visitor.mixed_sources(question)
        and shape in (QuestionShape.PLACE_DOCUMENT, QuestionShape.PROPERTIES)
        and not (intent.query and intent.fields)
    ):
        raise PlanRejected(
            TriggerKind.PLAN_INVALID,
            ["supply both map fields and a guide query for the same place"],
        )
    # A single location target may be spelt as a subject. Preserve its reference
    # (including a pending ordinal). Never collapse comparisons or property tests.
    if (
        shape == QuestionShape.PLACE_LOCATION
        and not intent.place
        and len(intent.subjects) == 1
        and not intent.where
        and set(intent.fields) <= {"name", "building", "levels"}
        and not visitor.property_question(question)
    ):
        intent = intent.model_copy(update={"place": intent.subjects, "subjects": [], "fields": []})
    mentions: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    constraints: list[dict[str, str]] = []

    def require(ok: bool, reason: str) -> None:
        if not ok:
            raise PlanRejected(TriggerKind.PLAN_INVALID, [reason])

    def add(tool: str, **args: Any) -> dict[str, str]:
        key = f"s{len(steps) + 1}"
        steps.append({"id": key, "tool": tool, **args})
        return {"step": key}

    def resolve(name: Name, kind: str, **args: Any) -> dict[str, str]:
        key = f"m{len(mentions) + 1}"
        mentions.append(
            {
                "id": key,
                "text": name.text,
                "kind": "place" if kind == "description" else kind,
                "refers": name.refers.model_dump(mode="json") if name.refers else None,
            }
        )
        tool = "places_matching" if kind == "description" else "resolve_" + kind.replace("-", "_")
        return add(tool, mention=key, **args)

    def places(names: list[Name]) -> dict[str, str] | None:
        # "Room 011 in building 30.95" is often extracted in speech order.
        if len(names) == 2 and not any(n.refers for n in names):
            child, parent_name = (normalise(n.text) for n in names)
            if re.fullmatch(r"(?:room\s+)?\d[\w-]*", child) and (
                _BUILDING.fullmatch(parent_name)
                or child.startswith("room ")
                and re.fullmatch(r"\d+\.\d+", parent_name)
            ):
                names = names[::-1]
        parent = None
        for name in names:
            if parent:
                constraints.append(
                    {
                        "kind": "within",
                        "mention": f"m{len(mentions) + 1}",
                        "container": mentions[-1]["id"],
                    }
                )
            parent = resolve(name, "place", within=parent)
        return parent

    # A coverage period is not a service schedule. Reject the misroute before
    # either looking up jobs or attributing a missing answer to staff clearance.
    if (
        shape == QuestionShape.ASSET_MAINTENANCE
        and re.search(r"\b(?:warrant(?:y|ies)|guarantee|covered|coverage)\b", question, re.I)
        and not re.search(
            r"\b(?:maintenance|servicing|inspections?|scheduled jobs?)\b", question, re.I
        )
    ):
        shape = QuestionShape.UNSUPPORTED

    # Missing records can only answer a request about missing data. Don't let
    # a fabricated filter substitute for a fact the inventory doesn't contain.
    missing = any(f.test == FilterTest.NOT_RECORDED for f in intent.filters)
    if shape in (
        QuestionShape.ASSET_CONTAINMENT,
        QuestionShape.ASSET_AGGREGATION,
        QuestionShape.ATTRIBUTE_FILTER,
    ) and (
        visitor.incompatible_inventory(
            question, untyped=intent.asset_type is None and intent.asset is None
        )
        or (
            fresh
            and missing
            and not re.search(
                r"\b(?:missing|no|not|never|lack\w*|without|absent|unknown|blank|empty|"
                r"unrecorded|"
                r"haven't|hasn't|don't|doesn't|unavailable|unset)\b",
                question,
                re.I,
            )
        )
    ):
        shape = QuestionShape.UNSUPPORTED
    if visitor.property_question(question) and re.search(
        r"\b(?:room|wc|toilet|loo|lift|elevator)\s+-?\d", question, re.I
    ):
        require(
            shape not in (QuestionShape.PLACE_DOCUMENT, QuestionShape.PLACE_LOCATION),
            "a specific room property needs properties with the room as subject",
        )
    if intent.calculate and shape not in DECLINED:
        require(shape == QuestionShape.PROPERTIES, "calculation requires place properties")
        people = intent.calculate.people
        require(
            people is None
            or capacity.group_size(question) == people
            or (
                party is not None
                and _selected(intent.subjects)
                and not intent.place
                and (
                    capacity.reply(question)
                    if party.people is None
                    else capacity.revised_size(question, party.people)
                )
                == people
            ),
            "use only a group size stated in the question",
        )
    if shape not in DECLINED and shape != QuestionShape.PROPERTIES:
        require(
            not (intent.fields or intent.subjects or intent.where),
            "property arguments require properties",
        )
    if shape in DECLINED:
        return Plan(shape=shape, mentions=[], steps=[])
    document = shape in (QuestionShape.ASSET_DOCUMENT, QuestionShape.PLACE_DOCUMENT)
    if shape != QuestionShape.PROPERTIES:
        require(document == bool(intent.query), "only document questions need a query")
    require(
        (shape == QuestionShape.ASSET_AGGREGATION) == bool(intent.by), "only aggregation needs by"
    )
    route = shape == QuestionShape.ROUTE
    require(route == bool(intent.destinations), "only routes need destinations")
    require(
        route or not intent.step_free and intent.alternatives == 1, "route options need a route"
    )
    # Listing places by an amenity alone cannot answer a request that
    # also constrains a measurement absent from the predicates.
    if shape == QuestionShape.PROPERTIES and intent.where:
        measures = re.findall(
            r"\b(\d+(?:[.,]\d+)?)\s*(?:[kmg]?hz|cm|mm|metres?|meters?|kg)\b", question, re.I
        )
        if any(
            not any(value in re.findall(r"\d+(?:[.,]\d+)?", p.value or "") for p in intent.where)
            for value in measures
        ):
            return Plan(shape=QuestionShape.UNSUPPORTED, mentions=[], steps=[])

    if shape == QuestionShape.PROPERTIES and intent.subjects and len(intent.place) == 1:
        outer = intent.place[0]
        if not outer.refers:
            # A repeated building constraint is already enforced by resolve_place(within).
            scope_name = normalise(outer.text).removeprefix("building ")
            intent = intent.model_copy(
                update={
                    "where": [
                        p
                        for p in intent.where
                        if not (
                            p.field == "building"
                            and p.op == "eq"
                            and p.value
                            and normalise(p.value).removeprefix("building ") == scope_name
                        )
                    ]
                }
            )
        if not outer.refers and re.fullmatch(r"\d+\.\d+", outer.text):
            intent = intent.model_copy(update={"place": [Name(text=f"building {outer.text}")]})
    scope = places(intent.place)
    kind = resolve(intent.asset_type, "asset-type") if intent.asset_type else None
    one = resolve(intent.asset, "asset") if intent.asset else None
    filters = [item.model_dump(mode="json") for item in intent.filters]
    require(
        not filters
        or shape
        in (
            QuestionShape.ATTRIBUTE_FILTER,
            QuestionShape.ASSET_AGGREGATION,
            QuestionShape.ASSET_DOCUMENT,
            QuestionShape.PROXIMITY,
        ),
        "unexpected filters",
    )

    if shape == QuestionShape.PROPERTIES:
        require(bool(intent.fields), "specify which properties to read")
        require(not (one and (scope or kind)), "an earlier asset already has a scope and type")
        require(not ((kind or one) and intent.subjects), "choose assets or spaces")
        selected = add("assets_in_scope", scope=scope, types=kind) if kind else one
        targets = [resolve(name, "place", within=scope) for name in intent.subjects]
        if scope and not targets and not selected and not intent.where:
            targets = [scope]
        inspected = add(
            "inspect",
            calculate=intent.calculate.model_dump() if intent.calculate else None,
            subjects=targets,
            scope=None if targets or selected else scope,
            assets=selected,
            fields=intent.fields,
            where=[p.model_dump() for p in intent.where],
        )
        if intent.query:
            shape = QuestionShape.PLACE_DOCUMENT
            add("retrieve_documents", anchors=inspected, query=intent.query)
    elif route:
        previous = None
        for dest in intent.destinations:
            within = places(dest.within)
            if dest.kind == "asset-type":
                target = add("assets_in_scope", scope=within, types=resolve(dest, "asset-type"))
            elif dest.kind == "place":
                target = resolve(dest, "place", within=within)
            else:
                require(within is None, "only named places and asset types can be scoped")
                target = resolve(dest, dest.kind)
            previous = add(
                "route",
                origin=scope if not previous else None,
                after=previous,
                destination=target,
                step_free=intent.step_free,
                alternatives=intent.alternatives,
            )
    elif shape in (QuestionShape.PLACE_LOCATION, QuestionShape.PLACE_DOCUMENT):
        require(bool(scope) and not kind and not one, "a place question needs just a place")
        if document:
            add("retrieve_documents", anchors=scope, query=intent.query)
    elif shape == QuestionShape.ASSET_LOCATION:
        require(
            bool(one) and not scope and not kind, "asset location needs a single asset reference"
        )
    else:
        near = shape == QuestionShape.PROXIMITY
        if one and not near:
            require(
                not scope
                and not kind
                and not filters
                and shape in (QuestionShape.ASSET_DOCUMENT, QuestionShape.ASSET_MAINTENANCE),
                "a single asset reference cannot be combined with a scope, type or filter",
            )
            found = one
        else:
            require(not near or not (one and scope), "choose one proximity origin")
            found = add(
                "assets_in_scope", scope=None if near else scope, types=kind, filters=filters
            )
        if shape == QuestionShape.ASSET_AGGREGATION:
            add("aggregate", assets=found, by=intent.by)
        elif document:
            add("retrieve_documents", anchors=found, query=intent.query)
        elif near:
            add("nearest", assets=found, to=one or scope)
        elif shape == QuestionShape.ASSET_MAINTENANCE:
            add("maintenance_tasks", assets=found)

    return parse_plan(
        json.dumps(
            {"shape": shape, "mentions": mentions, "constraints": constraints, "steps": steps}
        )
    )
