"""The turn: a persona, a snapshot, prior state and a question in; a turn with its trace out.

    plan        the planning model reads the question and the collapsed tree
                (tree.py) and extracts intent. The host builds and validates the plan before any
                tool runs
    execute     the steps run in order with the venue the host bound: what this
                persona can see in this snapshot. No model call between them.
    recover     correct unknown projected fields once. With general replanning
                enabled, other eligible triggers can also get one revised plan.
                A second trigger ends the turn.
    compose     the host renders structured facts. A model writes only passage claims.

So a turn makes at most three model calls, however many steps run: CALL_CAP, which
the host enforces rather than trusts.

Every turn is one of four kinds. An answer. A clarification for an ambiguous
place or asset, or a missing group size. An abstention, with its cause. Or
unavailable, when a model could not be reached, which answers nothing at all.

A later turn can lean on an earlier one. The prior state comes in with the request,
is cut to what the persona can see before anything reads it, and the new state goes
back out (conversation.py). The trace shows each follow-up reference, what it
resolved to and from which turn.

A route that cannot be found is one abstention, whatever stopped it: clearance,
the crossing rule or a gap in the mapping. Told apart, they would say where the
restricted corridors are.

Nothing the persona cannot see reaches a model: the planner gets the question,
the collapsed tree of visible spaces, the earlier questions and the names of what
the state still holds once it is cut down. For document questions, the composer
receives only the question and the retrieved passages. The host checks each
claim's provenance separately before returning the answer.
Each segment goes out with the full text of the passages it cites, for the
entailment check, which is not done here. A query embedding is a paid call but
not a model call of the turn, so it is reported in a list of its own.

The pieces live apart: the models in turn_models.py, what the models are told
in instructions.py, the trace's parts in traces.py, and the turn being built with
the ways it ends early in outcomes.py.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from spatial_service import (
    attribute_answers,
    attributes,
    capacity,
    compose,
    maintenance,
    outcomes,
    route_answer,
    traces,
    visitor,
)
from spatial_service.assets import ScopeResult
from spatial_service.conversation import (
    ASSET_CARRY_CAP,
    ConversationState,
    Missing,
    Party,
    offered,
    told,
)
from spatial_service.executor import Execution, StepResult, execute
from spatial_service.facts import Answer
from spatial_service.grounding import (
    CompositionRejected,
    Draft,
    FieldSelection,
    Segment,
    ground,
    guide_fields,
    selected_draft,
)
from spatial_service.instructions import (
    CAPACITY_INSTRUCTIONS,
    COMBINED_INSTRUCTIONS,
    DOCUMENT_INSTRUCTIONS,
    FIELD_INSTRUCTIONS,
    GUIDE_DECISION,
    PLANNING_INSTRUCTIONS,
    RECOVERY_INSTRUCTIONS,
)
from spatial_service.intent import (
    CapacityIntent,
    Decision,
    GuideOption,
    Intent,
    LookupIntent,
    compile_intent,
    direct_intent,
    repair_fields,
    select,
)
from spatial_service.llm import Llm, LlmUnavailable, Purpose
from spatial_service.outcomes import OpenTurn
from spatial_service.places import Outcome, Venue, check_arguments, label, resolve_place
from spatial_service.plan import Inspect, Plan, QuestionShape
from spatial_service.plan_check import PlanRejected
from spatial_service.recovery import RecoveryOutcome, Trigger, TriggerKind, diff
from spatial_service.render import render
from spatial_service.requests import CombinedIntent, FieldRepair, ScopedLookupIntent
from spatial_service.retrieval import (
    Documents,
    DroppedSegment,
    EmbeddingCall,
    RetrievalUnavailable,
)
from spatial_service.retrieval import trace as documents_trace
from spatial_service.store import Store
from spatial_service.tree import NODE_CAP, Collapsed, collapse
from spatial_service.turn_models import (
    CALL_CAP,
    SNAPSHOT_DROPPED,
    UNPARSED_CAP,
    AbstentionCause,
    PlanVersion,
    Trace,
    TreeMeasure,
    Turn,
    TurnKind,
    TurnRefused,
    TurnRequest,
    Verdict,
)

# What app.py, metrics.py and the tests have always taken from here.
__all__ = [
    "CALL_CAP",
    "AbstentionCause",
    "Turn",
    "TurnKind",
    "TurnRefused",
    "TurnRequest",
    "TurnService",
]


class TurnService:
    def __init__(
        self,
        store: Store,
        llm: Llm,
        node_cap: int = NODE_CAP,
        *,
        documents: Documents | None = None,
        targeted_recovery_only: bool = True,
    ) -> None:
        self.store = store
        self.llm = llm
        self.node_cap = node_cap
        # Document retrieval, bound here and not by any plan. None retrieves nothing.
        self.documents = documents
        self.targeted_recovery_only = targeted_recovery_only

    async def take(self, request: TurnRequest) -> Turn:
        snapshot = await asyncio.to_thread(self._snapshot, request)
        venue = await asyncio.to_thread(self.store.venue, snapshot, request.persona)
        state = outcomes.own_state(request, snapshot, venue)
        shown = collapse(venue, self.node_cap)
        measure = TreeMeasure(
            depth=shown.depth,
            full_depth=shown.full_depth,
            nodes=shown.nodes,
            full_nodes=shown.full_nodes,
            node_cap=shown.node_cap,
        )
        trace = Trace(snapshot=snapshot, persona=request.persona, tree=measure)
        turn = OpenTurn(state, trace, [], question=request.question)
        if reason := visitor.limitation(request.question):
            turn.note(shape=QuestionShape.UNSUPPORTED)
            return turn.abstain(
                AbstentionCause.UNSUPPORTED_QUESTION,
                explanation=reason,
            )
        if not venue.service_events and visitor.needs_service_history(request.question):
            turn.note(shape=QuestionShape.PROPERTIES)
            return turn.abstain(
                AbstentionCause.NOTHING_RECORDED,
                explanation="I can't verify that date because I have no service history.",
            )
        try:
            direct = await asyncio.to_thread(
                direct_intent, request.question, venue, state, self.documents
            )
            if isinstance(direct, GuideOption):
                decision = await turn.call(
                    self.llm,
                    Purpose.PLANNING,
                    instructions=GUIDE_DECISION,
                    payload={
                        "question": request.question,
                        "subject": direct.title,
                        "available_topics": direct.available_topics,
                    },
                    response_format=Decision,
                )
                direct = select(direct, decision)
            first = await self._attempt(turn, request.question, venue, shown, None, direct)
            if first.trigger is None:
                subject = direct.query if direct and direct.query else request.question
                return await self._settle(turn, subject, venue, first)
            if first.trigger.kind is TriggerKind.EMPTY_RETRIEVAL or len(turn.calls) >= CALL_CAP - 1:
                return outcomes.give_up(turn, venue, first.trigger)
            repair = _field_repair(first, venue)
            if self.targeted_recovery_only and repair is None:
                return outcomes.give_up(turn, venue, first.trigger)
            # Unrepaired until the second plan runs, so a failed recovery call counts.
            turn.recovery = RecoveryOutcome.UNREPAIRED
            second = await self._attempt(turn, request.question, venue, shown, first, repair=repair)
            if second.trigger is None:
                # A second plan with nothing to run is the model giving up, not a repair.
                if second.execution is not None:
                    turn.recovery = RecoveryOutcome.REPAIRED
                return await self._settle(turn, request.question, venue, second)
        except (LlmUnavailable, RetrievalUnavailable) as error:
            return turn.unavailable(error)
        return outcomes.give_up(turn, venue, second.trigger)

    async def _attempt(
        self,
        turn: OpenTurn,
        question: str,
        venue: Venue,
        shown: Collapsed,
        previous: _Attempt | None,
        direct: Intent | None = None,
        repair: tuple[dict[str, Any], list[str], list[str]] | None = None,
    ) -> _Attempt:
        """One plan from the model, checked and, when it may, run."""
        payload: dict[str, Any] = {
            "question": question,
            "venue": {
                "tiers": list(shown.tiers),
                "tree": shown.tree,
            },
        }
        party = turn.state.party if not turn.state.pending else None
        mixed = visitor.mixed_sources(question)
        sizing = not mixed and (
            capacity.requested(question)
            or bool(party and capacity.revised_size(question, party.people))
        )
        if direct is None:
            payload["venue"]["space_fields"] = attributes.space_fields(venue)
            if not sizing and not mixed:
                payload["venue"]["attributes"] = attributes.asset_fields(venue)
                if venue.asset_types:
                    payload["venue"]["asset_types"] = sorted(
                        {t.name.value for t in venue.asset_types.values()}
                    )[:40]
            if sizing or visitor.property_question(question) or mixed:
                payload["venue"]["matches"] = visitor.property_matches(question, venue)
        conversation = told(turn.state, venue)
        filters = attribute_answers.in_force(turn.state, venue)
        if filters:
            conversation["filters"] = filters
        if turn.state.route is not None:
            conversation["last_route"] = outcomes.told_last_route(turn.state.route, venue)
        if conversation:
            payload["conversation"] = conversation
        if turn.state.pending is not None:
            payload["pending"] = {
                "mention": turn.state.pending.mention,
                "kind": turn.state.pending.kind.value,
                "candidates": offered(venue, turn.state.pending),
            }
        if previous is not None:
            assert previous.trigger is not None
            payload["previous"] = {
                "plan": previous.intent or previous.written,
                "trigger": previous.trigger.model_dump(mode="json", exclude_none=True),
            }
        fresh = not conversation and turn.state.pending is None
        number = 1 if previous is None else 2
        trigger: Trigger | None
        text = ""
        try:
            if direct:
                text = direct.model_dump_json(exclude_none=True)
            elif repair:
                operation, unknown, available = repair
                if "levels" in available and _level_alias(operation, unknown):
                    text = '{"replacements":["levels"]}'
                else:
                    text = await turn.call(
                        self.llm,
                        Purpose.RECOVERY,
                        instructions=(
                            "Give one equivalent visible field per unknown field in order. "
                            "Return an empty list if any field lacks an exact equivalent."
                        ),
                        payload={"question": question, "unknown": unknown, "available": available},
                        response_format=FieldRepair,
                    )
                text = repair_fields(text, operation, unknown, available)
            else:
                prompt = PLANNING_INSTRUCTIONS if previous is None else RECOVERY_INSTRUCTIONS
                schema: type[BaseModel] = (
                    LookupIntent
                    if turn.state.assets
                    or (turn.state.pending and turn.state.pending.kind.value == "asset")
                    else ScopedLookupIntent
                )
                if mixed:
                    prompt, schema = COMBINED_INSTRUCTIONS, CombinedIntent
                elif sizing:
                    prompt, schema = CAPACITY_INSTRUCTIONS, CapacityIntent
                text = await turn.call(
                    self.llm,
                    Purpose.PLANNING if previous is None else Purpose.RECOVERY,
                    instructions=prompt,
                    payload=payload,
                    response_format=schema,
                )
            if not direct and not repair and text:
                text = _bind_scope(text, venue, question, turn.state)
            if party and turn.state.place and capacity.revised_size(question, party.people):
                text = _bind_selected(text, venue, turn.state.place)
            plan = (
                compile_intent(text, question=question, party=party)
                if direct
                else self.llm.parse(text, question=question, fresh=fresh, party=party)
            )
            if previous and plan.steps:
                _keep_constraints(previous, text)
            if previous is not None and previous.plan == plan:
                assert previous.trigger is not None
                # Tool argument validation is deterministic for this bound venue.
                # Preserve the original diagnosis without executing the same plan again.
                raise PlanRejected(
                    previous.trigger.kind, ["unchanged plan", *previous.trigger.reasons]
                )
        except PlanRejected as rejected:
            written: Any = _json_object(text)
            if written is None:
                written = text[:UNPARSED_CAP]
            trigger = Trigger(kind=rejected.trigger, reasons=rejected.reasons)
            version = PlanVersion(
                version=number,
                plan=written if isinstance(written, dict) else None,
                unparsed=written if isinstance(written, str) else None,
                verdict=Verdict.REJECTED,
                rejection=rejected.reasons,
                trigger=trigger,
            )
            attempt = _Attempt(written, None, None, trigger)
        else:
            written = plan.model_dump(mode="json", exclude_none=True)
            execution = None
            if outcomes.declined(plan.shape, venue.persona) is None:
                # Off the loop: a retrieval step waits on the index.
                execution = await asyncio.to_thread(
                    execute, plan, venue, turn.state, self.documents
                )
                turn.embeddings.extend(
                    EmbeddingCall(
                        deployment=r.retrieval.embedding.deployment,
                        input_tokens=r.retrieval.embedding.input_tokens,
                    )
                    for r in execution.results
                    if r.retrieval is not None and r.retrieval.embedding is not None
                )
            trigger = execution.trigger if execution is not None else None
            version = PlanVersion(
                version=number,
                plan=written,
                verdict=Verdict.ACCEPTED,
                steps=traces.steps(execution) if execution is not None else [],
                trigger=trigger,
            )
            attempt = _Attempt(written, plan, execution, trigger, _json_object(text))
        if previous is not None:
            version = version.model_copy(update={"changes": diff(previous.written, written)})
        turn.add_version(version)
        return attempt

    async def _settle(self, turn: OpenTurn, question: str, venue: Venue, attempt: _Attempt) -> Turn:
        """The turn a plan that raised no trigger ends in."""
        assert attempt.plan is not None
        shape = attempt.plan.shape
        turn.note(shape=shape)
        if attempt.execution is None:
            request = (attempt.intent or {}).get("request")
            if isinstance(request, dict) and request.get("shape") == "clarify":
                return _ask_for(turn, request["missing"])
            cause = outcomes.declined(shape, venue.persona)
            assert cause is not None
            return turn.abstain(cause)

        execution = attempt.execution
        turn.note(
            resolved=traces.resolved(execution, venue),
            resolved_types=traces.resolved_types(execution, venue),
            references=traces.references(execution, venue),
        )
        turn.note(route=route_answer.trace(venue, execution))
        last = execution.last
        if last.referred is not None and last.outcome is not Outcome.RESOLVED:
            return outcomes.not_referred(turn, venue, last)
        if last.outcome is Outcome.NONE:
            return turn.abstain(outcomes.NOTHING_FOUND[last.tool])
        # Multiple map records can give precisely the same location. Only
        # answer the shared location, never carry one record as "there".
        shared = (
            last.outcome is Outcome.AMBIGUOUS
            and shape is QuestionShape.PLACE_LOCATION
            and last.step == attempt.plan.steps[-1].id
            and last.matched == len(last.ids) > 1
            and len({(venue.spaces[k].parent_id, label(venue.spaces[k])) for k in last.ids}) == 1
        )
        if last.outcome is Outcome.AMBIGUOUS and not shared:
            assert last.text is not None
            return outcomes.clarify(turn, venue, last.text, last.ids)
        if last.retrieval is not None:
            inspection = next((s for s in attempt.plan.steps if isinstance(s, Inspect)), None)
            return await self._settle_documents(turn, question, venue, last, inspection)

        found: ScopeResult | None = None
        if shape is QuestionShape.PROPERTIES:
            step = attempt.plan.steps[-1]
            assert isinstance(step, Inspect)
            answer = compose.properties(venue, step, last.ids)
            if not answer.payload["recorded"] and not step.where:
                if step.assets and step.fields == ["service_event"]:
                    return turn.abstain(
                        AbstentionCause.NOTHING_RECORDED,
                        explanation="I can't find a recorded service date for that equipment.",
                    )
                return turn.abstain(AbstentionCause.NOTHING_RECORDED)
            if step.assets:
                state = turn.next(
                    assets=list(last.ids) if len(last.ids) <= ASSET_CARRY_CAP else [],
                    asset_types=sorted({venue.assets[i].type_id for i in last.ids}),
                )
            else:
                selected = last.ids[0] if len(last.ids) == 1 else answer.payload["selected"]
                if (
                    selected
                    and not step.calculate
                    and attempt.intent
                    and (
                        attempt.intent.get("relation") == "individual"
                        or (capacity.needs_headcount(question) and step.fields == ["capacity"])
                    )
                    and "capacity" in venue.spaces[selected].attributes
                ):
                    return turn.finish(
                        TurnKind.CLARIFICATION,
                        [Segment(text="How many people need a place?", citations=[])],
                        state=turn.next(place=selected, party=Party()),
                    )
                party = None
                if (
                    selected
                    and step.calculate
                    and step.calculate.operation == "fit"
                    and answer.payload["comparisons"]
                ):
                    party = Party(people=step.calculate.people)
                state = turn.next(place=selected, party=party)
        elif shape is QuestionShape.PLACE_LOCATION:
            subject = venue.spaces[last.ids[0]]
            answer = compose.location(venue, question, subject)
            state = turn.next(place=None if shared else subject.id)
        elif shape is QuestionShape.ASSET_LOCATION:
            asset = venue.assets[last.ids[0]]
            answer = compose.asset_location(venue, question, asset)
            turn.note(
                asset_types=[traces.type_trace(venue.asset_types[asset.type_id])],
                assets=traces.one_asset_trace(venue, asset),
            )
            state = turn.next(place=asset.space_id, assets=[asset.id])
        elif shape is QuestionShape.ROUTE:
            runs = [r.routed for r in execution.by_tool("route") if r.routed is not None]
            routes = route_answer.routes_of(venue, execution)
            if routes and all(
                r.metres == 0 and r.origin.space_id == r.destination.space_id for r in routes
            ):
                return turn.abstain(AbstentionCause.NO_ROUTE)
            if not visitor.route_covers_buildings(
                question, venue, {end.space_id for r in routes for end in (r.origin, r.destination)}
            ):
                return turn.abstain(
                    AbstentionCause.NO_ROUTE,
                    explanation="I can't verify a route in the building you specified.",
                )
            answer = compose.route(venue, question, runs)
            turn.routes = routes
            # Where the last route ended, and the route itself as the last route.
            state = turn.next(place=last.ids[0], route=outcomes.last_route(turn, turn.routes[-1]))
        elif shape is QuestionShape.PROXIMITY:
            assert last.near is not None and last.found is not None
            answer = compose.proximity(venue, question, last.near)
            turn.routes = route_answer.routes_of(venue, execution)
            near = [venue.assets[i] for i in last.near.asset_ids]
            types = [venue.asset_types[i] for i in sorted({asset.type_id for asset in near})]
            turn.note(asset_types=[traces.type_trace(kind) for kind in types])
            state = turn.next(
                place=near[0].space_id,
                asset_types=[kind.id for kind in types],
                assets=[asset.id for asset in near][:ASSET_CARRY_CAP],
            )
        elif shape is QuestionShape.ASSET_MAINTENANCE:
            found, jobs = last.found, last.jobs
            assert found is not None and jobs is not None
            answer = compose.maintenance(venue, question, found, jobs)
            turn.maintenance = maintenance.out(venue, last.step, jobs)
            turn.note(
                maintenance=maintenance.trace(last.step, jobs),
                asset_types=[traces.type_trace(venue.asset_types[i]) for i in jobs.types],
                assets=traces.assets_trace(venue, last, answer),
            )
            state = turn.next(**outcomes.carried(venue, last, found))
        else:
            found = last.found
            assert found is not None
            if last.aggregation is not None:
                answer = compose.aggregation(venue, question, found, last.aggregation)
            else:
                answer = compose.containment(venue, question, found)
            answer = attribute_answers.annotate(venue, answer, found)
            types = [venue.asset_types[i] for i in found.types or ()]
            turn.note(
                asset_types=[traces.type_trace(kind) for kind in types],
                assets=traces.assets_trace(venue, last, answer),
            )
            state = turn.next(
                **outcomes.carried(venue, last, found),
                constraints=attribute_answers.carried(found, turn.number),
            )
        places = [fact.space for fact in answer.facts if fact.space is not None]
        turn.note(
            provenance=[traces.provenance(s) for s in places],
            authored_defaults=traces.defaults(places),
        )

        if found is not None:
            if found.installed == 0:
                return outcomes.nothing_installed(turn, venue, found, state)
            jobs = last.jobs
            if jobs is not None and jobs.types and jobs.without == jobs.types:
                return outcomes.no_planned_maintenance(turn, venue, jobs.without, state)
            unfilled = attribute_answers.gap(found)
            if unfilled is not None:
                return outcomes.attribute_gap(turn, venue, found, unfilled, state)

        composed = await self._compose(turn, answer)
        if composed is None:
            return turn.abstain(AbstentionCause.COMPOSITION_REJECTED)
        # No passages, so nothing was dropped.
        segments, _ = composed
        return turn.finish(TurnKind.ANSWER, segments, state=state)

    async def _compose(
        self, turn: OpenTurn, answer: Answer
    ) -> tuple[list[Segment], list[DroppedSegment]] | None:
        lines = render(answer)
        trusted = len(lines)
        if answer.passages:
            fields = guide_fields(answer.passages)
            payload = {"question": answer.payload["question"]}
            if fields:
                # The direct guide planner prefixes the verified title. Nearby halls
                # often have the same field labels but different contact details.
                title, sep, _ = answer.payload["question"].partition("\n")
                if sep and any(heading == title for heading, _ in fields.values()):
                    fields = {k: v for k, v in fields.items() if v[0] == title}
                entries: dict[str, dict[str, str]] = {}
                for key, (title, line) in fields.items():
                    entries.setdefault(title, {})[key] = line
                payload["entries"] = entries
            else:
                payload["passages"] = answer.payload["passages"]
            text = await turn.call(
                self.llm,
                Purpose.COMPOSITION,
                instructions=FIELD_INSTRUCTIONS if fields else DOCUMENT_INSTRUCTIONS,
                payload=payload,
                response_format=FieldSelection if fields else Draft,
            )
            try:
                draft = selected_draft(text, fields) if fields else Draft.model_validate_json(text)
            except ValueError:
                turn.note(composition_rejection=["invalid document draft"])
                return None
            # A model cannot inject another fact sentence into the trusted introduction.
            lines.extend(draft.segments)
        try:
            return ground(
                Draft(segments=lines),
                answer.facts,
                answer.required,
                answer.together,
                answer.passages,
                trusted=trusted,
            )
        except CompositionRejected as rejected:
            turn.note(composition_rejection=rejected.reasons)
            return None

    async def _settle_documents(
        self,
        turn: OpenTurn,
        question: str,
        venue: Venue,
        last: StepResult,
        inspection: Inspect | None,
    ) -> Turn:
        """An answer over two lists: the facts as before, and the passages retrieved."""
        retrieved = last.retrieval
        assert retrieved is not None
        found = last.found
        if found is not None:
            answer = compose.asset_documents(venue, question, found, retrieved)
            answer = attribute_answers.annotate(venue, answer, found)
            # The types the anchored assets are of, whether or not the question named any.
            types = [venue.asset_types[i] for i in retrieved.anchors.asset_type_ids]
            types.sort(key=lambda kind: kind.id)
            turn.note(
                asset_types=[traces.type_trace(kind) for kind in types],
                assets=traces.assets_trace(venue, last, answer),
            )
            state = turn.next(**outcomes.carried(venue, last, found))
        else:
            assert retrieved.anchors.scope is not None
            subject = venue.spaces[retrieved.anchors.scope]
            answer = compose.place_documents(venue, question, subject, retrieved, inspection)
            if inspection and not answer.payload["recorded"]:
                return turn.abstain(AbstentionCause.NOTHING_RECORDED)
            state = turn.next(place=subject.id)
        places = [fact.space for fact in answer.facts if fact.space is not None]
        turn.note(
            documents=documents_trace(last.step, retrieved),
            provenance=[traces.provenance(s) for s in places],
            authored_defaults=traces.defaults(places),
        )

        composed = await self._compose(turn, answer)
        if composed is None:
            return turn.abstain(AbstentionCause.COMPOSITION_REJECTED)
        segments, dropped = composed
        turn.note(dropped_segments=dropped)
        # A document answer with no document segment left is not one.
        if not any(segment.passages for segment in segments):
            return turn.abstain(AbstentionCause.UNGROUNDED)
        if found is None:
            titles = {p.title for segment in segments for p in segment.passages}
            if len(titles) == 1:
                title = titles.pop()
                if len(title) <= 200:
                    state = state.model_copy(update={"guide": title})
        return turn.finish(TurnKind.ANSWER, segments, state=state)

    def _snapshot(self, request: TurnRequest) -> str:
        current, previous = self.store.served()
        held = request.state.snapshot if request.state else None
        if request.snapshot and held and request.snapshot != held:
            raise TurnRefused(409, f"the conversation is held on {held}, not {request.snapshot}")
        snapshot = request.snapshot or held or current
        if snapshot is None:
            raise TurnRefused(503, "no snapshot is current")
        if snapshot not in (current, previous):
            # Retired, or never there at all. Told apart nowhere.
            raise TurnRefused(
                409, f"{snapshot} is not served; start a new conversation", SNAPSHOT_DROPPED
            )
        if request.state and request.state.persona is not request.persona:
            raise TurnRefused(409, "a conversation keeps the persona it began with")
        return snapshot


@dataclass(frozen=True)
class _Attempt:
    # The plan as written: a checked plan's dump, else the model's JSON or its text.
    written: Any
    plan: Plan | None
    execution: Execution | None
    trigger: Trigger | None
    intent: dict[str, Any] | None = None


def _complete_fields(operation: dict[str, Any], question: str, venue: Venue) -> None:
    """Add omitted, visible columns to an inspection. Unknown names still go to repair."""
    shape = operation["shape"]
    if shape == "properties":
        names = {
            "capacity": r"capacit(?:y|ies)",
            "levels": "levels?",
            "wheelchair": "wheelchair",
            "unisex": "unisex",
        }
        visible = attributes.space_fields(venue)
    elif shape == "asset-properties":
        names = {"manufacturer": "manufacturer|brand", "model": "model"}
        visible = attributes.asset_fields(venue)
    else:
        return
    fields = operation["fields"]
    if set(fields) <= set(visible):
        for key, pattern in names.items():
            if (
                len(fields) < 10
                and key in visible
                and key not in fields
                and re.search(rf"\b(?:{pattern})\b", question, re.I)
            ):
                fields.append(key)


def _bind_scope(text: str, venue: Venue, question: str, state: ConversationState) -> str:
    """A repeated site root is redundant. Type a numeric building before resolving children."""
    raw = _json_object(text)
    operation = raw.get("request") if raw else None
    if not isinstance(operation, dict):
        return text
    try:
        LookupIntent.model_validate(raw)
    except ValidationError:
        return text
    # Resolve relative containers through the retained ID rather than an ambiguous label.
    if (
        state.place
        and not state.pending
        and operation.get("place")
        and not re.search(r"\d+\.\d+", question)
    ):
        for tier in ("floor", "building"):
            if re.search(rf"\b(?:that|same|this) {tier}\b", question, re.I):
                selected = venue.spaces[state.place]
                enclosing = next(
                    (x for x in [selected, *venue.ancestors(selected)] if x.tier.value == tier),
                    None,
                )
                if enclosing:
                    ancestors = {label(x) for x in [enclosing, *venue.ancestors(enclosing)]}
                    path = operation["place"]
                    if all(n in ancestors for n in path) and label(enclosing) in path:
                        operation["place"] = ["@" + tier]
    _complete_fields(operation, question, venue)
    root = label(venue.root) if venue.root else None

    def scope(path: Any, has_child: bool = False) -> None:
        if not isinstance(path, list) or not path or not all(isinstance(n, str) for n in path):
            return
        if len(path) > 1 and root and path[0] == root:
            path.pop(0)
        if (len(path) > 1 or has_child) and re.fullmatch(r"\d+\.\d+", path[0]):
            if resolve_place(venue, "building " + path[0]).ids:
                path[0] = "building " + path[0]

    scope(operation.get("place"), bool(operation.get("subjects") or operation.get("asset_type")))
    scope(operation.get("origin"))
    destinations = operation.get("destinations")
    if isinstance(destinations, list):
        for destination in destinations:
            if isinstance(destination, dict):
                scope(destination.get("within"), True)
    return json.dumps(raw)


def _bind_selected(text: str, venue: Venue, selected: str) -> str:
    """Canonicalize a named group-change subject before validation on either attempt."""
    try:
        request = CapacityIntent.model_validate_json(text)
    except ValidationError:
        return text
    if request.shape != "properties" or request.place or len(request.subjects) != 1:
        return text
    name = request.subjects[0]
    if name.startswith("@") or check_arguments(name):
        return text
    place = resolve_place(venue, name)
    if place.outcome is Outcome.RESOLVED and place.ids == (selected,):
        return request.model_copy(update={"subjects": ["@selected"]}).model_dump_json()
    return text


def _keep_constraints(previous: _Attempt, text: str) -> None:
    """A second extraction cannot turn a scoped comparison into a partial answer."""
    old = previous.intent or previous.written
    new = _json_object(text)
    if not isinstance(old, dict) or not new:
        return
    if "request" not in old and "relation" not in old:
        return
    old = old.get("request", old)
    new = new.get("request", new)
    if not isinstance(old, dict) or not isinstance(new, dict):
        return
    for key in (
        "subjects",
        "place",
        "asset",
        "asset_type",
        "filters",
        "where",
        "origin",
        "destinations",
        "step_free",
    ):
        if old.get(key) and old[key] != new.get(key):
            raise PlanRejected(TriggerKind.PLAN_INVALID, [f"repair changed {key}"])


def _level_alias(operation: dict[str, Any], unknown: list[str]) -> bool:
    if operation["shape"] != "properties" or len(unknown) != 1:
        return False
    if unknown[0] in {"floor", "level", "floor_numbers", "level_numbers"}:
        return True
    # A room occupies levels. A building's storey count is a different field.
    subjects = operation.get("subjects", [])
    return (
        unknown[0] in {"floors", "storeys"}
        and bool(subjects)
        and all(subject.casefold().startswith("room ") for subject in subjects)
    )


def _field_repair(
    previous: _Attempt, venue: Venue
) -> tuple[dict[str, Any], list[str], list[str]] | None:
    if not previous.trigger or previous.trigger.kind != TriggerKind.MALFORMED_ARGUMENTS:
        return None
    operation = (previous.intent or {}).get("request")
    if not isinstance(operation, dict) or operation.get("shape") not in (
        "properties",
        "asset-properties",
        "find-places",
    ):
        return None
    available = (
        sorted(
            {
                *attributes.asset_fields(venue),
                attributes.SERVICE_DUE,
                attributes.SERVICE_EVENT,
            }
        )
        if operation["shape"] == "asset-properties"
        else attributes.space_fields(venue)
    )
    unknown = sorted(set(operation["fields"]).difference(available))
    if not unknown or {f"unknown property {name!r}" for name in unknown} != set(
        previous.trigger.reasons
    ):
        return None
    if any(p["field"] in unknown for p in operation.get("where", [])):
        return None
    return operation, unknown, available


def _ask_for(turn: OpenTurn, missing: Missing) -> Turn:
    prompts = {
        "group-size": "How many people need a place?",
        "origin": "Where are you starting from?",
        "arrival-time": "What time do you plan to arrive?",
    }
    return turn.finish(
        TurnKind.CLARIFICATION,
        [Segment(text=prompts[missing], citations=[])],
        state=turn.next(awaiting=missing),
    )


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
