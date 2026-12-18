"""The snapshot's prose: a corpus of sources in, anchored English chunks out.

For each source of the corpus, build

1. resolves its anchors against the snapshot, and drops the source when none is
   left. A manual is only ingested for a type that is actually placed.
2. fetches the original, which is also the link check, and keeps it under
   documents/originals/. Nothing ever serves that file again.
3. reads its text, cuts it into passages, drops the passages that are mostly OCR
   junk and translates non-English passages. A source with no readable body is skipped.
4. reads a document date where the page states one and works out the clearance
   class from the anchors.

Then every document gets a summary, one clearance class at a time (see
spatial_ingest.summaries), and every chunk is embedded with its document's
summary in front of it.

Fetching, translating, summarising and embedding are the four things here that
are not deterministic, so each keeps what it got in the bundle:
documents/fetched.json, translations.jsonl, summaries.jsonl and vectors.jsonl.
A second build reads those instead of asking again, which is why it writes the
same bytes and costs nothing.

    anchor-building-by-ref@1   a building number in the corpus is the building
                               space whose sourced ref is that number
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from importlib import resources
from itertools import batched
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from spatial_core import clearance
from spatial_core.records import (
    PERSONAS,
    Anchor,
    AnchorKind,
    Asset,
    AssetType,
    Chunk,
    ChunkRole,
    Document,
    DocumentKind,
    Edge,
    LinkCheck,
    LinkStatus,
    Persona,
    RecordProvenance,
    Space,
    TranslationSource,
    Value,
    ValueProvenance,
)
from spatial_core.search import EMBEDDING_PROMPTS
from spatial_ingest import summaries as sac
from spatial_ingest.corpus import AnchorSpec, Corpus, Source
from spatial_ingest.models import PROMPT_VERSION, Models
from spatial_ingest.rules import passages, readable, tiers
from spatial_ingest.summaries import Summary

ANCHOR_RULE = "anchor-building-by-ref@1"
SITE_RULE = "public-page-unmapped-building@1"
RULES = (
    ANCHOR_RULE,
    SITE_RULE,
    passages.TEXT_RULE,
    passages.CHUNK_RULE,
    readable.RULE,
    passages.DATE_RULE,
    "anchor-rooms-in-building@1",
    clearance.DOCUMENT_RULE,
)

DIR = "documents"
ORIGINALS_DIR = "originals"
FETCHED_FILE = "fetched.json"
DOCUMENTS_PART = f"{DIR}/documents.jsonl"
CHUNKS_PART = f"{DIR}/chunks.jsonl"
TRANSLATIONS_PART = f"{DIR}/translations.jsonl"
VECTORS_PART = f"{DIR}/vectors.jsonl"

_USER_AGENT = "spatial-knowledge-layer-ingest (github.com/JoranBergfeld/spatial-knowledge-layer)"
_EXTENSIONS = {"html": ".html", "pdf": ".pdf", "text": ".txt", "other": ".bin"}


BATCH_SIZE = 32


def atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def finish(bundle: Path) -> None:
    """Published bundle parts are now the cache."""
    for path in (bundle / DIR / ".pending").glob("*.json"):
        path.unlink()


class DocumentsError(Exception):
    pass


class _Stored(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Translation(_Stored):
    """One passage's original and its English, kept so it is never translated twice.

    The original text lives here and in originals/, and nowhere outside the bundle.
    """

    chunk_id: str
    language: str
    original_text_sha256: str
    original: str
    # As the model wrote it.
    english: str
    deployment: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int


class Vector(_Stored):
    """The embedding of one chunk's title and text."""

    chunk_id: str
    text_sha256: str
    deployment: str
    model: str
    input_tokens: int
    vector: tuple[float, ...]
    batch: str | None = None
    requested_dimensions: int | None = None


@dataclass(frozen=True)
class Ingested:
    documents: list[Document]
    chunks: list[Chunk]
    translations: list[Translation]
    # One per document and one per part of a long one. Bundle only.
    summaries: list[Summary]
    # The summaries as the index holds them. chunks above are the passages.
    summary_chunks: list[Chunk]
    vectors: list[Vector]
    # What the manifest says about the corpus: counts, links, translations, spend.
    summary: dict[str, Any]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedded_text(chunk: Chunk, summary: str | None = None) -> str:
    """What a chunk's vector is the embedding of.

    A passage is embedded as its document's title, the document's summary and
    then its own text. That is the summary-augmented chunk. The summary is only
    in the vector: the chunk's text stays the passage. A summary chunk is just
    its title and text.
    """
    if chunk.role is ChunkRole.SUMMARY or summary is None:
        return f"{chunk.title}\n\n{chunk.text}"
    return f"{chunk.title}\n\n{summary}\n\n{chunk.text}"


def _is_english(language: str) -> bool:
    return language.split("-")[0].lower() == "en"


def fetch(url: str) -> tuple[bytes, str] | None:
    """The original and its content type, or None when the source does not answer."""
    try:
        response = httpx.get(
            url, headers={"User-Agent": _USER_AGENT}, follow_redirects=True, timeout=60
        )
    except httpx.HTTPError:
        return None
    if not response.is_success:
        return None
    return response.content, response.headers.get("content-type", "")


Fetcher = Callable[[str], tuple[bytes, str] | None]


def _read_jsonl[R: BaseModel](path: Path, model: type[R]) -> list[R]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return [model.model_validate_json(line) for line in lines]
    except ValueError as error:
        raise DocumentsError(f"{path} is not what build wrote: {error}") from error


def _rates() -> dict[str, dict[str, Any]]:
    table = json.loads((resources.files("spatial_ingest") / "rates.json").read_text("utf-8"))
    return {row["deployment"]: row for row in table["rates"]}


def _spend(
    translations: Sequence[Translation], summaries: Sequence[Summary], vectors: Sequence[Vector]
) -> dict[str, Any]:
    """Ingestion spend: tokens per purpose and deployment, times a dated rate where one is listed.

    It counts what the bundle's translations, summaries and vectors cost to make,
    whichever build made them.
    """
    used: dict[tuple[str, str], list[int]] = {}
    for purpose, written in (("translation", translations), ("summary", summaries)):
        for made in written:
            entry = used.setdefault((purpose, made.deployment), [0, 0, 0])
            entry[0] += 1
            entry[1] += made.input_tokens
            entry[2] += made.output_tokens
    batches: set[str] = set()
    for vector in {v.text_sha256: v for v in vectors}.values():
        entry = used.setdefault(("embedding", vector.deployment), [0, 0, 0])
        batch = vector.batch or vector.text_sha256
        entry[0] += int(batch not in batches)
        batches.add(batch)
        entry[1] += vector.input_tokens
    rates = _rates()
    million = Decimal(1_000_000)
    calls = []
    total = Decimal(0)
    for (purpose, deployment), (count, tokens_in, tokens_out) in sorted(used.items()):
        rate = rates.get(deployment)
        cost = None
        if rate is not None:
            priced = Decimal(str(rate.get("usd_per_million_input", 0))) * tokens_in / million
            priced += Decimal(str(rate.get("usd_per_million_output", 0))) * tokens_out / million
            total += priced
            cost = float(round(priced, 6))
        calls.append(
            {
                "purpose": purpose,
                "deployment": deployment,
                "calls": count,
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "rate": rate,
                "cost_usd": cost,
            }
        )
    return {
        "calls": calls,
        "total_usd": float(round(total, 6)),
        # Deployments with no row in rates.json. Their tokens are above, their cost is not.
        "unpriced": sorted({call["deployment"] for call in calls if call["rate"] is None}),
    }


class _Snapshot:
    """What anchors resolve against: the spaces, types and assets of this snapshot."""

    def __init__(
        self, spaces: Iterable[Space], types: Iterable[AssetType], assets: Iterable[Asset]
    ) -> None:
        self.spaces = {space.id: space for space in spaces}
        self.types = {kind.id: kind for kind in types}
        self.assets = {asset.id: asset for asset in assets}
        self.placed = {asset.type_id for asset in self.assets.values()}
        self.buildings: dict[str, list[str]] = {}
        for space in self.spaces.values():
            if space.tier.value == tiers.BUILDING and space.ref is not None:
                self.buildings.setdefault(space.ref.value, []).append(space.id)

    def resolve(self, spec: AnchorSpec) -> tuple[list[Anchor], str | None]:
        """The anchors a corpus entry stands for, or why it stands for none."""

        def sourced(kind: AnchorKind, anchor_id: str) -> list[Anchor]:
            if spec.rule is not None:
                derived = ValueProvenance.DERIVED
                return [Anchor(kind=kind, id=anchor_id, provenance=derived, rule=spec.rule)]
            return [Anchor(kind=kind, id=anchor_id, provenance=ValueProvenance.SOURCED)]

        if spec.building is not None:
            found = sorted(self.buildings.get(spec.building, []))
            if not found:
                return [], f"no building numbered {spec.building}"
            if spec.rooms:
                matches = []
                for name in spec.rooms:
                    hits = [
                        room.id
                        for room in self.spaces.values()
                        if room.tier.value == tiers.ROOM
                        and any(a.id in found for a in room.ancestor_path)
                        and name.casefold()
                        in {v.value.casefold() for v in (room.name, room.label) if v}
                    ]
                    if len(hits) != 1:
                        return [], f"no unique room {name} in building {spec.building}"
                    matches.append(
                        Anchor(
                            kind=AnchorKind.SPACE,
                            id=hits[0],
                            provenance=ValueProvenance.DERIVED,
                            rule="anchor-rooms-in-building@1",
                        )
                    )
                return matches, None
            return [
                Anchor(
                    kind=AnchorKind.SPACE,
                    id=space_id,
                    provenance=ValueProvenance.DERIVED,
                    rule=ANCHOR_RULE,
                )
                for space_id in found
            ], None
        if spec.space is not None:
            if spec.space not in self.spaces:
                return [], f"no space {spec.space}"
            return sourced(AnchorKind.SPACE, spec.space), None
        if spec.asset_type is not None:
            if spec.asset_type not in self.types or spec.asset_type not in self.placed:
                return [], f"no asset of type {spec.asset_type} is placed"
            return sourced(AnchorKind.ASSET_TYPE, spec.asset_type), None
        assert spec.asset is not None
        if spec.asset not in self.assets:
            return [], f"no asset {spec.asset}"
        return sourced(AnchorKind.ASSET, spec.asset), None

    def clearance_of(self, anchor: Anchor) -> Persona | None:
        if anchor.kind is AnchorKind.SPACE:
            cleared = self.spaces[anchor.id].clearance
            return cleared.persona if cleared is not None else None
        type_id = (
            anchor.id if anchor.kind is AnchorKind.ASSET_TYPE else self.assets[anchor.id].type_id
        )
        return self.types[type_id].clearance.persona

    def ancestors(self, anchors: Sequence[Anchor]) -> tuple[str, ...]:
        found: set[str] = set()
        for anchor in anchors:
            if anchor.kind is AnchorKind.SPACE:
                found.add(anchor.id)
                found.update(step.id for step in self.spaces[anchor.id].ancestor_path)
            elif anchor.kind is AnchorKind.ASSET:
                found.update(step.id for step in self.assets[anchor.id].ancestor_path)
        return tuple(sorted(found))


def public_page_sites(spaces: Iterable[Space], edges: Iterable[Edge]) -> dict[str, str]:
    """Site secondary anchors for public guides to buildings with no mapped interior.

    Never infer public access from a missing visibility row. An access tag,
    any interior or any edge is enough to leave the existing scope alone.
    """
    by_id = {s.id: s for s in spaces}
    mapped = {s.parent_id for s in by_id.values()}
    for edge in edges:
        mapped.update((edge.from_id, edge.to_id))
    return {
        s.id: s.parent_id
        for s in by_id.values()
        if s.tier.value == tiers.BUILDING
        and s.clearance is None
        and "access" not in s.attributes
        and s.id not in mapped
        and s.parent_id in by_id
        and s.parent_id is not None
        and by_id[s.parent_id].tier.value == tiers.SITE
    }


def page_anchors(
    kind: DocumentKind, anchors: tuple[Anchor, ...], sites: dict[str, str]
) -> tuple[Anchor, ...]:
    if kind == DocumentKind.ACCESSIBILITY_PAGE and len(anchors) == 1:
        building = anchors[0]
        if building.rule == ANCHOR_RULE and building.id in sites:
            site = Anchor(
                kind=AnchorKind.SPACE,
                id=sites[building.id],
                provenance=ValueProvenance.DERIVED,
                rule=SITE_RULE,
            )
            return tuple(sorted((building, site), key=lambda a: a.id))
    return anchors


def _original_name(source_id: str, kind: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", source_id).strip("_") or "source"
    return f"{safe}-{sha256(source_id)[:8]}{_EXTENSIONS[kind]}"


def ingest(
    *,
    corpus: Corpus | None,
    bundle: Path,
    spaces: Iterable[Space],
    types: Iterable[AssetType],
    assets: Iterable[Asset],
    models: Callable[[], Models],
    today: str,
    refetch: bool = False,
    fetcher: Fetcher | None = None,
    embedding: str | None = None,
    dimensions: int | None = None,
    summary_prefix: bool = True,
    edges: Iterable[Edge] | None = None,
) -> Ingested:
    """The corpus as documents and chunks for this snapshot.

    ``models`` is only called once there is a passage to translate or a chunk to
    embed that the bundle does not already hold. ``fetcher`` gets an original by
    its URL. The test bench passes one that reads OCR'd text from disk.
    ``embedding`` is the deployment (or model) the environment would embed with.
    A stored vector from any other is embedded again, and the model's document
    prompt, if it has one, goes in front of every text.
    """
    directory = bundle / DIR
    pending = directory / ".pending"

    def checkpoint(made: BaseModel) -> None:
        pending.mkdir(parents=True, exist_ok=True)
        data = made.model_dump_json()
        target = pending / f"{type(made).__name__}-{sha256(data)}.json"
        atomic_write(target, data.encode())

    def cached[T: BaseModel](part: str, record: type[T]) -> list[T]:
        rows = _read_jsonl(bundle / part, record)
        for path in sorted(pending.glob(f"{record.__name__}-*.json")):
            rows.append(record.model_validate_json(path.read_bytes()))
        return rows

    originals = directory / ORIGINALS_DIR
    snapshot = _Snapshot(spaces, types, assets)
    sites = public_page_sites(snapshot.spaces.values(), edges) if edges is not None else {}

    fetched_path = directory / FETCHED_FILE
    fetched: dict[str, dict[str, Any]] = (
        json.loads(fetched_path.read_text(encoding="utf-8")) if fetched_path.is_file() else {}
    )
    # Checkpoint fetched originals separately. A failed refetch must not replace
    # the published source map. Only reuse completed downloads on a normal retry.
    downloads = pending / FETCHED_FILE
    if not refetch and downloads.is_file():
        fetched.update(json.loads(downloads.read_text(encoding="utf-8")))
    # Whichever deployment made them: the bundle is the record of what was said,
    # and a rebuild pointed at another deployment should not quietly redo it all.
    # A translation made under another prompt version is made again.
    known_translations = {
        (made.original_text_sha256, made.language): made
        for made in cached(TRANSLATIONS_PART, Translation)
        if made.prompt_version == PROMPT_VERSION
    }
    # Unlike a translation, a vector from another deployment is no use: one index
    # cannot hold two models' vectors. So a rebuild pointed at another embedder
    # embeds everything again, and one that names none keeps what is there.
    stored_vectors = cached(VECTORS_PART, Vector)
    offline = embedding is None
    if offline and stored_vectors:
        embedding = stored_vectors[0].deployment
        # Do not mix an interrupted resize with the last published index.
        dimensions = stored_vectors[0].requested_dimensions
    known_vectors = {
        vector.text_sha256: vector
        for vector in stored_vectors
        if vector.deployment == embedding
        and (
            vector.requested_dimensions == dimensions
            and (dimensions is None or len(vector.vector) == dimensions)
            and not (
                not offline
                and dimensions is None
                and vector.batch is None
                and embedding in EMBEDDING_PROMPTS
            )
        )
    }
    prompts = EMBEDDING_PROMPTS.get(embedding) if embedding else None
    client: list[Models] = []

    def model() -> Models:
        if not client:
            client.append(models())
        return client[0]

    documents: list[Document] = []
    chunks: list[Chunk] = []
    translations: list[Translation] = []
    vectors: list[Vector] = []
    skipped: list[dict[str, str]] = []
    dropped: list[dict[str, str]] = []
    links: list[dict[str, str]] = []
    translated: list[dict[str, Any]] = []
    # How many passages readable-passage dropped, per document that lost any.
    unreadable: dict[str, int] = {}
    kept: dict[str, dict[str, Any]] = {}

    for source in sorted(corpus.sources if corpus else (), key=lambda entry: entry.id):
        anchors: dict[tuple[AnchorKind, str], Anchor] = {}
        for spec in source.anchors:
            resolved, reason = snapshot.resolve(spec)
            if reason is not None:
                dropped.append({"document": source.id, "reason": reason})
            for anchor in resolved:
                anchors.setdefault((anchor.kind, anchor.id), anchor)
        if not anchors:
            skipped.append({"id": source.id, "reason": "none of its anchors is in the snapshot"})
            continue
        anchored = tuple(anchors[key] for key in sorted(anchors))
        if len(source.anchors) == 1:
            anchored = page_anchors(source.kind, anchored, sites)

        entry = _original(
            source, fetched.get(source.id), originals, today, refetch, fetcher or fetch
        )
        kept[source.id] = entry
        if entry["file"] and entry is not fetched.get(source.id):
            pending.mkdir(parents=True, exist_ok=True)
            fetched[source.id] = entry
            atomic_write(downloads, json.dumps(fetched, sort_keys=True).encode())
        link = LinkCheck.model_validate(entry["link"])
        links.append({"document": source.id, "url": source.url, **link.model_dump(mode="json")})
        if entry["file"] is None:
            skipped.append(
                {"id": source.id, "reason": "its source is offline and the bundle has no original"}
            )
            continue
        content = (originals / entry["file"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise DocumentsError(
                f"{originals / entry['file']} no longer matches the hash it was stored with"
            )
        try:
            assert corpus is not None
            text = passages.text_of(content, entry["content_type"], corpus.html_content_between)
        except passages.UnreadableSource as error:
            skipped.append({"id": source.id, "reason": str(error)})
            continue
        cut = passages.chunk(text)
        if not cut:
            skipped.append({"id": source.id, "reason": "its original holds no text"})
            continue

        english = _is_english(source.language)
        # A passage keeps the ordinal it had in the document, so dropping one
        # changes no other chunk's id.
        readable_passages = [
            (ordinal, original)
            for ordinal, original in enumerate(cut)
            if readable.readable(original, english)
        ]
        if len(readable_passages) < len(cut):
            unreadable[source.id] = len(cut) - len(readable_passages)
        if not readable_passages:
            skipped.append({"id": source.id, "reason": "no readable passages"})
            continue
        cleared = clearance.document_clearance(
            source.kind, [(anchor.kind, snapshot.clearance_of(anchor)) for anchor in anchored]
        )
        dated = passages.last_change(content, entry["content_type"])
        served: TranslationSource | None = None
        for ordinal, original in readable_passages:
            chunk_id = f"{source.id}#{ordinal}"
            original_hash = sha256(original)
            body = original
            if not english:
                made = known_translations.get((original_hash, source.language))
                if made is None:
                    answer = model().translate(original, source.language)
                    made = Translation(
                        chunk_id=chunk_id,
                        language=source.language,
                        original_text_sha256=original_hash,
                        original=original,
                        english=answer.text,
                        deployment=answer.deployment,
                        model=answer.model,
                        prompt_version=PROMPT_VERSION,
                        input_tokens=answer.input_tokens,
                        output_tokens=answer.output_tokens,
                    )
                    checkpoint(made)
                    known_translations[original_hash, source.language] = made
                made = made.model_copy(update={"chunk_id": chunk_id})
                translations.append(made)
                served = TranslationSource(
                    deployment=made.deployment,
                    model=made.model,
                    prompt_version=made.prompt_version,
                )
                body = made.english
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=source.id,
                    ordinal=ordinal,
                    kind=source.kind,
                    title=source.title,
                    text=body,
                    language=source.language,
                    url=source.url,
                    original_text_sha256=original_hash,
                    translated=not english,
                    space_ids=_ids(anchored, AnchorKind.SPACE),
                    asset_type_ids=_ids(anchored, AnchorKind.ASSET_TYPE),
                    asset_ids=_ids(anchored, AnchorKind.ASSET),
                    ancestor_ids=snapshot.ancestors(anchored),
                    clearance_class=cleared,
                    document_date=dated,
                    link_status=link.status,
                    link_checked_on=link.checked_on,
                )
            )
        if served is not None:
            translated.append(
                {
                    "document": source.id,
                    "chunks": len(readable_passages),
                    **served.model_dump(mode="json"),
                }
            )
        documents.append(
            Document(
                id=source.id,
                record_provenance=RecordProvenance.SOURCED,
                kind=source.kind,
                title=source.title,
                url=source.url,
                language=source.language,
                original_sha256=entry["sha256"],
                anchors=anchored,
                clearance_class=cleared,
                date=Value.derived(dated, passages.DATE_RULE) if dated else None,
                link=link,
                translation=served,
                chunks=len(readable_passages),
            )
        )

    # A summary made under another prompt version is made again, like a translation.
    summaries = sac.build(chunks, cached(sac.PART, Summary), model, checkpoint)
    summary_chunks = sac.chunks_of(summaries, chunks)
    summary_of = {
        document_id: summary.text for document_id, summary in sac.by_document(summaries).items()
    }

    missing: dict[str, str] = {}
    hashes = {}
    for chunk in [*chunks, *summary_chunks]:
        text = embedded_text(chunk, summary_of.get(chunk.document_id) if summary_prefix else None)
        if prompts is not None:
            text = prompts.document + text
        text_hash = sha256(text)
        hashes[chunk.id] = text_hash
        if text_hash not in known_vectors:
            missing[text_hash] = text
    for keys in batched(missing, BATCH_SIZE):
        results = model().embed_many([missing[key] for key in keys])
        batch = sha256("".join(keys))
        for key, embedded in zip(keys, results, strict=True):
            stored = Vector(
                chunk_id=key,
                text_sha256=key,
                deployment=embedded.deployment,
                model=embedded.model,
                input_tokens=embedded.input_tokens,
                vector=embedded.vector,
                batch=batch,
                requested_dimensions=dimensions,
            )
            checkpoint(stored)
            known_vectors[key] = stored
    vectors = [
        known_vectors[key].model_copy(update={"chunk_id": cid}) for cid, key in hashes.items()
    ]
    sizes = sorted({len(vector.vector) for vector in vectors})
    if len(sizes) > 1:
        raise DocumentsError(f"the chunk vectors come in more than one size: {sizes}")
    served_by = sorted({(vector.deployment, vector.model) for vector in vectors})
    if len(served_by) > 1:
        raise DocumentsError(
            f"the chunk vectors come from more than one embedding deployment: {served_by}. "
            f"Delete {bundle / VECTORS_PART} to embed them all again."
        )

    if corpus is not None:
        directory.mkdir(parents=True, exist_ok=True)
        atomic_write(
            fetched_path,
            (json.dumps(kept, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(),
        )

    summary = {
        "documents": len(documents),
        "chunks": len(chunks),
        "by_kind": {
            kind.value: sum(1 for document in documents if document.kind is kind)
            for kind in DocumentKind
            # Handover records are the test bench's. A venue with none does not list them.
            if kind is not DocumentKind.HANDOVER_RECORD
            or any(document.kind is kind for document in documents)
        },
        "chunks_by_clearance_class": {
            persona.value: sum(1 for chunk in chunks if chunk.clearance_class is persona)
            for persona in PERSONAS
        },
        "dated": sum(1 for document in documents if document.date is not None),
        "undated": sum(1 for document in documents if document.date is None),
        # Sources the corpus lists and this snapshot does not hold, each with why.
        "skipped": skipped,
        "dropped_anchors": dropped,
        # Passages dropped as OCR junk, per document.
        "unreadable_passages": {
            "dropped": sum(unreadable.values()),
            "by_document": dict(sorted(unreadable.items())),
        },
        # Every source asked for, with whether it answered and the day build asked.
        "links": links,
        "offline": sum(1 for link_ in links if link_["status"] == LinkStatus.OFFLINE.value),
        "translations": translated,
        "summaries": sac.manifest(summaries),
        "summary_prefix": summary_prefix,
        "embedding": (_embedding(served_by[0][0], served_by[0][1], sizes[0]) if vectors else None),
        "originals": {
            source_id: entry["sha256"] for source_id, entry in sorted(kept.items()) if entry["file"]
        },
        "spend": _spend(translations, summaries, vectors),
    }
    return Ingested(documents, chunks, translations, summaries, summary_chunks, vectors, summary)


def _embedding(deployment: str, model: str, dimensions: int) -> dict[str, Any]:
    """The manifest's embedding entry. The service embeds a query by it."""
    entry: dict[str, Any] = {"deployment": deployment, "model": model, "dimensions": dimensions}
    prompts = EMBEDDING_PROMPTS.get(deployment)
    if prompts is not None:
        entry["prompts"] = {"query": prompts.query, "document": prompts.document}
    return entry


def _ids(anchors: Sequence[Anchor], kind: AnchorKind) -> tuple[str, ...]:
    return tuple(anchor.id for anchor in anchors if anchor.kind is kind)


def _original(
    source: Source,
    stored: dict[str, Any] | None,
    originals: Path,
    today: str,
    refetch: bool,
    fetcher: Fetcher,
) -> dict[str, Any]:
    """Where a source's original is in the bundle, fetching it when it has to.

    One GET is both the fetch and the link check. A source that does not answer
    keeps the original the bundle already has, and is recorded as offline.
    """
    if stored is not None and stored.get("url") != source.url:
        stored = None
    if stored is not None and not refetch:
        return stored
    have = stored if stored is not None and stored.get("file") else None
    got = fetcher(source.url)
    if got is None:
        link = {"status": LinkStatus.OFFLINE.value, "checked_on": today}
        if have is not None and (originals / have["file"]).is_file():
            return {**have, "link": link}
        return {"url": source.url, "file": None, "sha256": None, "content_type": None, "link": link}
    content, content_type = got
    try:
        kind = passages.kind_of(content, content_type)
    except passages.UnreadableSource:
        kind = "other"
    name = _original_name(source.id + "-" + hashlib.sha256(content).hexdigest()[:16], kind)
    originals.mkdir(parents=True, exist_ok=True)
    atomic_write(originals / name, content)
    return {
        "url": source.url,
        "file": name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "content_type": content_type,
        "link": {"status": LinkStatus.ONLINE.value, "checked_on": today},
    }
