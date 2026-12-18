"""Postgres hybrid search and query embedding clients."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from spatial_core.records import Chunk
from spatial_core.search import (
    GUIDE_LABEL,
    RRF_K,
    SEARCH_DIR_ENV,
    Filter,
    GuideEntry,
    Hit,
    LocalIndex,
    Query,
    SearchQueries,
    guide_alias,
)
from spatial_core.stores import SEARCH_SCHEMA
from spatial_service.retrieval import Embedded, Embedder, RetrievalUnavailable

# The same names build reads (spatial_ingest.models), for the same server.
EMBEDDING_BASE_URL_ENV = "SPATIAL_EMBEDDING_BASE_URL"
EMBEDDING_API_KEY_ENV = "SPATIAL_EMBEDDING_API_KEY"
EMBEDDING_MODEL_ENV = "SPATIAL_EMBEDDING_MODEL"
# How many neighbours the vector half hands to the fusion.
_NEIGHBOURS = 50
# How many keyword matches go to the fusion, at most.
_KEYWORD_RECALL = 1000


def where(chosen: Filter) -> tuple[sql.Composable, dict[str, Any]]:
    """A Filter as a WHERE clause over search.<index> and its parameters. As Filter.matches."""
    clauses: list[sql.Composable] = [
        sql.SQL("role = ANY(%(roles)s)"),
        sql.SQL("clearance_class = ANY(%(classes)s)"),
        # An empty array overlaps nothing, as an empty set intersects nothing.
        sql.SQL(
            "(space_ids && %(spaces)s::text[] OR asset_type_ids && %(types)s::text[]"
            " OR asset_ids && %(assets)s::text[])"
        ),
    ]
    if chosen.document_ids:
        clauses.append(sql.SQL("document_id = ANY(%(documents)s)"))
    return sql.SQL(" AND ").join(clauses), {
        "roles": [role.value for role in chosen.roles],
        "classes": [persona.value for persona in chosen.clearance_classes],
        "spaces": sorted(chosen.space_ids),
        "types": sorted(chosen.asset_type_ids),
        "assets": sorted(chosen.asset_ids),
        "documents": sorted(chosen.document_ids),
    }


def keywords(text: str) -> str:
    """The words of a question as a tsquery that any one of them matches."""
    # Letters and digits only, so nothing in a question can be tsquery syntax.
    words = dict.fromkeys(re.findall(r"[^\W_]+", text.casefold()))
    return " | ".join(words)


class PostgresSearch:
    """Searches the search.<name> tables load wrote, through the service's reader login."""

    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def guide_catalogue(self, name: str, chosen: Filter) -> list[GuideEntry]:
        """Return only visible titles, anchors and field names, never field values."""
        passes, params = where(chosen)
        params["label"] = GUIDE_LABEL
        statement = sql.SQL(
            "SELECT title, space, ARRAY(SELECT m[1]"
            " FROM regexp_matches(text, %(label)s, 'g') AS r(m)), split_part(text, chr(10), 1)"
            " FROM {table} CROSS JOIN unnest(space_ids) AS a(space)"
            " WHERE kind = 'accessibility-page' AND {passes} AND space = ANY(%(spaces)s)"
            " ORDER BY 1, 2, 3"
        ).format(table=sql.Identifier(SEARCH_SCHEMA, name), passes=passes)
        try:
            with psycopg.connect(self._url, options="-c default_transaction_read_only=on") as conn:
                return [
                    (title, key, labels, guide_alias(title, heading))
                    for title, key, labels, heading in conn.execute(statement, params)
                ]
        except psycopg.Error as error:
            raise RetrievalUnavailable(f"guide catalogue on {name} failed: {error!r}") from error

    def search(self, name: str, query: Query) -> list[Hit]:
        if not query.filter.anchored:
            return []
        table = sql.Identifier(SEARCH_SCHEMA, name)
        passes, params = where(query.filter)
        params |= {"top": query.top, "rrf_k": RRF_K}
        columns = sql.SQL(", ").join(sql.Identifier("chunk", f) for f in Chunk.model_fields)
        if query.text is None and query.vector is None:
            statement = sql.SQL(
                "SELECT {columns}, 1.0 AS score FROM {table} chunk WHERE {passes}"
                " ORDER BY id LIMIT %(top)s"
            ).format(columns=columns, table=table, passes=passes)
            return self._hits(name, statement, params)
        rankings: list[sql.Composable] = []
        if query.text is not None and (words := keywords(query.text)):
            params |= {"words": words, "recall": _KEYWORD_RECALL}
            rankings.append(
                sql.SQL(
                    "(SELECT id, row_number() OVER"
                    " (ORDER BY ts_rank(words, q) DESC, id) AS position"
                    " FROM {table}, to_tsquery('english', %(words)s) q"
                    " WHERE words @@ q AND {passes} ORDER BY position LIMIT %(recall)s)"
                ).format(table=table, passes=passes)
            )
        if query.vector is not None:
            params |= {
                "vector": "[" + ",".join(repr(float(x)) for x in query.vector) + "]",
                "neighbours": _NEIGHBOURS,
                "minimum": query.min_cosine,
            }
            rankings.append(
                sql.SQL(
                    "(SELECT id, row_number() OVER"
                    " (ORDER BY embedding <=> %(vector)s::vector, id) AS position"
                    " FROM {table} WHERE {passes}"
                    " AND 1 - (embedding <=> %(vector)s::vector) >= %(minimum)s"
                    " ORDER BY position LIMIT %(neighbours)s)"
                ).format(table=table, passes=passes)
            )
        if not rankings:
            return []
        statement = sql.SQL(
            "SELECT {columns}, fused.score, {cosine} AS cosine FROM"
            " (SELECT id, sum(1.0 / (%(rrf_k)s + position)) AS score"
            " FROM ({rankings}) ranked GROUP BY id) fused"
            " JOIN {table} chunk USING (id)"
            " ORDER BY fused.score DESC, id LIMIT %(top)s"
        ).format(
            columns=columns,
            cosine=sql.SQL(
                "1 - (chunk.embedding <=> %(vector)s::vector)"
                if query.vector is not None
                else "NULL"
            ),
            rankings=sql.SQL(" UNION ALL ").join(rankings),
            table=table,
        )
        return self._hits(name, statement, params)

    def _hits(self, name: str, statement: sql.Composed, params: dict[str, Any]) -> list[Hit]:
        try:
            with psycopg.connect(
                self._url,
                row_factory=dict_row,
                options="-c default_transaction_read_only=on",
            ) as conn:
                rows = conn.execute(statement, params).fetchall()
            return [
                Hit(
                    chunk=Chunk.model_validate({f: row[f] for f in Chunk.model_fields}),
                    rank=rank,
                    score=float(row["score"]),
                    cosine=row.get("cosine"),
                )
                for rank, row in enumerate(rows, start=1)
            ]
        except (psycopg.Error, KeyError, ValueError) as error:
            raise RetrievalUnavailable(f"search on {name} failed: {error!r}") from error


class AzureEmbedder:
    """Embeds a query with the deployment the snapshot's chunks were embedded with."""

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        api_version: str,
        timeout_seconds: float = 30,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=endpoint.rstrip("/"),
            params={"api-version": api_version},
            headers={"api-key": api_key},
            timeout=timeout_seconds,
            transport=transport,
        )

    def embed(self, deployment: str, text: str) -> Embedded:
        try:
            response = self._client.post(
                f"/openai/deployments/{deployment}/embeddings", json={"input": [text]}
            )
            response.raise_for_status()
            answer = response.json()
            return Embedded(
                vector=tuple(float(value) for value in answer["data"][0]["embedding"]),
                deployment=deployment,
                input_tokens=int(answer["usage"]["prompt_tokens"]),
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise RetrievalUnavailable(f"embedding on {deployment} failed: {error!r}") from error


class OpenAIEmbedder:
    """Embeds a query on an OpenAI-compatible /v1 server. The deployment is the model's name.

    It asks for the model's native size. The retriever cuts the vector to the
    index's, which for a Matryoshka model is the same vector the server would cut.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 30,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
            transport=transport,
        )

    def embed(self, deployment: str, text: str) -> Embedded:
        try:
            response = self._client.post("/embeddings", json={"model": deployment, "input": [text]})
            response.raise_for_status()
            answer = response.json()
            return Embedded(
                vector=tuple(float(value) for value in answer["data"][0]["embedding"]),
                deployment=deployment,
                input_tokens=int(answer["usage"]["prompt_tokens"]),
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise RetrievalUnavailable(f"embedding on {deployment} failed: {error!r}") from error


class RoutedEmbedder:
    """One embedder for named deployments, another for the rest."""

    def __init__(self, routes: Mapping[str, Embedder], otherwise: Embedder) -> None:
        self._routes = dict(routes)
        self._otherwise = otherwise

    def embed(self, deployment: str, text: str) -> Embedded:
        return self._routes.get(deployment, self._otherwise).embed(deployment, text)


def embedder_from_env(
    env: Mapping[str, str],
    *,
    endpoint: str,
    api_key: str,
    api_version: str,
    timeout_seconds: float = 30,
) -> Embedder:
    """Azure for every deployment, unless the environment names a /v1 server for one model."""
    azure = AzureEmbedder(
        endpoint=endpoint, api_key=api_key, api_version=api_version, timeout_seconds=timeout_seconds
    )
    if not env.get(EMBEDDING_BASE_URL_ENV):
        return azure
    missing = [name for name in (EMBEDDING_API_KEY_ENV, EMBEDDING_MODEL_ENV) if not env.get(name)]
    if missing:
        raise ValueError(f"{EMBEDDING_BASE_URL_ENV} is set, so set {', '.join(missing)} too")
    v1 = OpenAIEmbedder(
        base_url=env[EMBEDDING_BASE_URL_ENV],
        api_key=env[EMBEDDING_API_KEY_ENV],
        timeout_seconds=timeout_seconds,
    )
    return RoutedEmbedder({env[EMBEDDING_MODEL_ENV]: v1}, azure)


def from_env(env: Mapping[str, str], database_url: str) -> SearchQueries:
    """The index the service searches. The service's own database unless told otherwise."""
    if env.get(SEARCH_DIR_ENV):
        return LocalIndex(Path(env[SEARCH_DIR_ENV]))
    return PostgresSearch(database_url)
