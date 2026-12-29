"""Embedding clients against a scripted transport."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import httpx
import pytest

import fixture
import papers
from spatial_core.records import Persona
from spatial_core.search import Filter, IndexRef
from spatial_service.retrieval import Anchors, Embedded, RetrievalUnavailable, Retriever, trace
from spatial_service.search import (
    AzureEmbedder,
    OpenAIEmbedder,
    RoutedEmbedder,
    embedder_from_env,
)

FILTER = Filter(
    clearance_classes=(Persona.VISITOR, Persona.STAFF),
    asset_type_ids=frozenset({"seed:type:b", "seed:type:a"}),
    asset_ids=frozenset({"osm:asset:node/1"}),
)


def serving(answer: dict[str, Any], seen: list[httpx.Request], status: int = 200) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=answer)

    return httpx.MockTransport(handle)


def test_a_query_is_embedded_by_the_deployment_named() -> None:
    seen: list[httpx.Request] = []
    answer = {"data": [{"embedding": [0.5, 0.25]}], "usage": {"prompt_tokens": 3}}
    embedder = AzureEmbedder(
        endpoint="https://openai.example",
        api_key="k",
        api_version="2024-10-21",
        transport=serving(answer, seen),
    )

    embedded = embedder.embed("text-embedding-3-small", "lamp")

    [request] = seen
    assert request.url.path == "/openai/deployments/text-embedding-3-small/embeddings"
    assert request.url.params["api-version"] == "2024-10-21"
    assert request.headers["api-key"] == "k"
    assert json.loads(request.content) == {"input": ["lamp"]}
    assert (embedded.vector, embedded.deployment, embedded.input_tokens) == (
        (0.5, 0.25),
        "text-embedding-3-small",
        3,
    )


def test_a_query_is_embedded_on_a_v1_server_by_model_name() -> None:
    seen: list[httpx.Request] = []
    answer = {"data": [{"embedding": [0.6, 0.8]}], "usage": {"prompt_tokens": 4}}
    embedder = OpenAIEmbedder(
        base_url="http://spark.example:8103/v1/", api_key="k", transport=serving(answer, seen)
    )

    embedded = embedder.embed("google/embeddinggemma-2", "task: search result | query: lamp")

    [request] = seen
    assert request.url.path == "/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer k"
    assert json.loads(request.content) == {
        "model": "google/embeddinggemma-2",
        "input": ["task: search result | query: lamp"],
    }
    assert (embedded.vector, embedded.deployment, embedded.input_tokens) == (
        (0.6, 0.8),
        "google/embeddinggemma-2",
        4,
    )


@pytest.mark.parametrize("status", [503, 200])
def test_failed_or_unreadable_embeddings_are_unavailable(status: int) -> None:
    transport = serving({"data": []}, [], status=status)
    for embedder in (
        AzureEmbedder(
            endpoint="https://azure.example", api_key="k", api_version="v", transport=transport
        ),
        OpenAIEmbedder(base_url="https://example.org/v1", api_key="k", transport=transport),
    ):
        with pytest.raises(RetrievalUnavailable, match="embedding on model failed"):
            embedder.embed("model", "lamp")


def test_only_the_v1_model_goes_to_the_v1_server_so_an_older_snapshot_still_embeds_on_azure() -> (
    None
):
    env = {
        "SPATIAL_EMBEDDING_BASE_URL": "http://spark.example:8103/v1",
        "SPATIAL_EMBEDDING_API_KEY": "k",
        "SPATIAL_EMBEDDING_MODEL": "google/embeddinggemma-2",
    }
    azure = papers.Embedder()
    v1 = papers.Embedder()
    routed = RoutedEmbedder({"google/embeddinggemma-2": v1}, azure)

    routed.embed("google/embeddinggemma-2", "lamp")
    routed.embed("text-embedding-3-small", "lamp")

    assert v1.asked == [("google/embeddinggemma-2", "lamp")]
    assert azure.asked == [("text-embedding-3-small", "lamp")]
    azure_only = embedder_from_env({}, endpoint="https://o.example", api_key="k", api_version="v")
    assert isinstance(azure_only, AzureEmbedder)
    both = embedder_from_env(env, endpoint="https://o.example", api_key="k", api_version="v")
    assert isinstance(both, RoutedEmbedder)
    with pytest.raises(ValueError, match="SPATIAL_EMBEDDING_MODEL"):
        embedder_from_env(
            {k: v for k, v in env.items() if k != "SPATIAL_EMBEDDING_MODEL"},
            endpoint="https://o.example",
            api_key="k",
            api_version="v",
        )


class Longer(papers.Embedder):
    """A model whose native vector is twice the index's: the index holds a Matryoshka cut."""

    def embed(self, deployment: str, text: str) -> Embedded:
        full = super().embed(deployment, text)
        return replace(full, vector=tuple(2 * x for x in full.vector) + (9.0,) * papers.DIMENSIONS)


def test_the_query_gets_the_snapshots_prompt_and_is_cut_to_the_index_size() -> None:
    store = papers.store()
    store.index = IndexRef(
        papers.INDEX, papers.EMBEDDING, query_prompt="task: q | ", dimensions=papers.DIMENSIONS
    )
    venue = store.venue(fixture.SNAPSHOT, Persona.VISITOR)
    embedder = Longer()
    index = papers.Recording(papers.index())
    anchors = Anchors(by="places", scope=None, space_ids=frozenset(venue.spaces))

    Retriever(index, embedder).retrieve(venue, anchors, "lamp")

    assert embedder.asked == [(papers.EMBEDDING, "task: q | lamp")]
    [query] = index.queries
    assert query.text == "lamp"
    assert query.vector is not None
    assert query.vector == pytest.approx(papers.vector("task: q | lamp"))


@pytest.mark.parametrize(
    ("model", "dimensions", "prefix", "override", "expected"),
    [
        ("google/embeddinggemma-2", 512, True, None, 0.60),
        ("google/embeddinggemma-2", 512, True, 0.0, 0.0),
        ("google/embeddinggemma-2", 512, True, 0.25, 0.25),
        ("google/embeddinggemma-2", 512, False, None, 0.25),
        ("google/embeddinggemma-2", 768, True, None, 0.25),
        ("other-model", 512, True, None, 0.25),
    ],
)
def test_the_vector_cutoff_follows_the_snapshot_unless_overridden(
    model: str, dimensions: int, prefix: bool, override: float | None, expected: float
) -> None:
    store = papers.store()
    store.index = IndexRef(papers.INDEX, model, dimensions=dimensions, summary_prefix=prefix)
    venue = store.venue(fixture.SNAPSHOT, Persona.VISITOR)
    index = papers.Recording(papers.index())
    retriever = Retriever(index, papers.Embedder(), min_cosine=override)
    anchors = Anchors(by="places", scope=None, space_ids=frozenset(venue.spaces))

    result = retriever.retrieve(venue, anchors, "lamp")

    [query] = index.queries
    assert query.min_cosine == trace("s2", result).min_cosine == expected
