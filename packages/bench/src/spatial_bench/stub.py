"""A scripted model: the planner and the composer a turn gets when no real one is called.

The planner emits question slots as intent. The composer quotes passage excerpts.
The compiler, tools, filters, templates and grounding checks run as in the service.

Both clients keep everything they were sent. That record is what the input leak
check reads.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from agent_framework import BaseChatClient, ChatResponse, Message, UsageDetails

from spatial_bench.questions import Question
from spatial_service.llm import Deployment, Llm

PLANNER = "scripted-planner"
COMPOSER = "scripted-composer"

Reply = Callable[[dict[str, Any]], str]


def plan_for(question: Question) -> dict[str, Any]:
    """Script the extracted slots. The production compiler builds the plan."""
    slots = question.slots
    result: dict[str, Any] = {"shape": question.shape}
    if slots.place:
        if question.shape == "route":
            result["destinations"] = [{"text": slots.place}]
        else:
            result["place"] = [{"text": slots.place}]
    if slots.asset_type:
        result["asset_type"] = {"text": slots.asset_type}
    if slots.filter:
        result["filters"] = [slots.filter.model_dump(mode="json")]
    return {**result, "by": slots.by, "query": slots.query}


def planner(questions: Sequence[Question]) -> Reply:
    """A planner that knows these questions by their words. Asked twice, it says the same twice."""
    plans = {question.question: json.dumps(plan_for(question)) for question in questions}
    declined = json.dumps({"shape": "unsupported"})

    def reply(payload: dict[str, Any]) -> str:
        return plans.get(payload["question"], declined)

    return reply


def compose(payload: dict[str, Any]) -> str:
    """Cite the first field of each entry, or a literal excerpt of each passage."""
    if "entries" in payload:
        return json.dumps({"fields": [next(iter(row)) for row in payload["entries"].values()]})
    return json.dumps(
        {
            "segments": [
                {"text": '"' + p["text"][:450].split('"')[0] + '"', "cites": [p["ref"]]}
                for p in payload["passages"]
            ]
        }
    )


class ScriptedClient(BaseChatClient):
    """A chat client that answers from a function of the payload and keeps every input."""

    def __init__(self, reply: Reply, inputs: list[str], usage: tuple[int, int] = (0, 0)) -> None:
        super().__init__()
        self.reply = reply
        self.inputs = inputs
        # Input and output tokens it reports per call. Zero, unless a test of spend says otherwise.
        self.usage = usage

    async def _inner_get_response(  # type: ignore[override]
        self, *, messages: Sequence[Message], stream: bool, options: dict[str, Any], **_: Any
    ) -> ChatResponse:
        self.inputs.append(str(options.get("instructions", "")))
        self.inputs.extend(message.text for message in messages)
        answer = self.reply(json.loads(messages[-1].text))
        return ChatResponse(
            messages=[Message(role="assistant", contents=[answer])],
            usage_details=UsageDetails(
                input_token_count=self.usage[0],
                output_token_count=self.usage[1],
                total_token_count=sum(self.usage),
            ),
        )


def scripted_llm(
    questions: Sequence[Question],
    inputs: list[str],
    *,
    usage: tuple[int, int] = (0, 0),
    composer: Reply = compose,
) -> Llm:
    """The scripted planner and composer as the service's two deployments.

    Everything either is sent, instructions included, is appended to ``inputs``.
    ``usage`` is the input and output tokens each call reports.
    """
    return Llm(
        planning=Deployment(PLANNER, ScriptedClient(planner(questions), inputs, usage)),
        composition=Deployment(COMPOSER, ScriptedClient(composer, inputs, usage)),
    )
