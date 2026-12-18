"""Check sampling and structured output on the wire without a live provider."""

import asyncio
import json

import httpx2
import pytest

from spatial_service.app import Settings, chat_llm
from spatial_service.grounding import FieldSelection
from spatial_service.intent import CapacityIntent, LookupIntent
from spatial_service.llm import Purpose


@pytest.mark.parametrize("local", [True, False])
def test_sampling_options_reach_the_chat_server(
    monkeypatch: pytest.MonkeyPatch, local: bool
) -> None:
    requests = []

    async def respond(self: httpx2.AsyncHTTPTransport, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        requests.append(body)
        content = '{"fields":[]}' if body["model"] == "writer" else '{"shape":"unsupported"}'
        return httpx2.Response(
            200,
            json={
                "id": "test",
                "model": body["model"],
                "created": 1,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", respond)
    llm = chat_llm(
        Settings(
            database_url="unused",
            endpoint="https://azure.invalid",
            api_key="test",
            api_version="2024-10-21",
            planning_deployment="planner",
            composition_deployment="writer",
            timeout_seconds=2,
            llm_base_url="https://local.invalid/v1" if local else None,
            llm_api_key="test",
        )
    )

    async def run() -> None:
        for purpose in Purpose:
            schema = {
                Purpose.PLANNING: LookupIntent,
                Purpose.RECOVERY: CapacityIntent,
                Purpose.COMPOSITION: FieldSelection,
            }[purpose]
            await llm.call(
                purpose, instructions="select", payload={"question": "?"}, response_format=schema
            )

    asyncio.run(run())
    assert len(requests) == len(Purpose)
    for body in requests:
        assert body["response_format"]["type"] == "json_schema"
        schema = body["response_format"]["json_schema"]["schema"]
        assert "calculate" not in schema["properties"]
        if "relation" in schema["properties"]:
            assert "people" not in schema["properties"]
            assert "asset_type" not in schema["properties"]
        if local:
            assert body["temperature"] == 0
        else:
            assert "temperature" not in body
    assert (
        sum(
            "relation" in r["response_format"]["json_schema"]["schema"]["properties"]
            for r in requests
        )
        == 1
    )
