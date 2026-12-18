"""Replay a small fixed KIT retrieval set on an isolated pgvector database.

Run via uv run --with fastembed python scripts/compare_retrieval.py BUNDLE.
Uses SPATIAL_TEST_DATABASE_URL, including its pgvector extension and spatial_reader role.
Downloads MiniLM weights, then embeds locally. Never modifies the bundle.
"""

import json
import os
import sys
from pathlib import Path
from statistics import mean
from uuid import uuid4

from fastembed import TextEmbedding

from spatial_bench.legacy import SummaryBaseline
from spatial_core.records import Chunk, Persona
from spatial_core.search import IndexEntry, IndexRef
from spatial_ingest.documents import embedded_text
from spatial_ingest.search import PostgresSearchIndex
from spatial_ingest.summaries import Summary, by_document, chunks_of
from spatial_service.places import Venue
from spatial_service.retrieval import Anchors, Embedded, Retriever
from spatial_service.search import PostgresSearch

# The whole campus is the scope. Values are KIT page numbers and a supporting
# substring. An empty answer tests whether the search returns any candidates.
CASES = [
    ("Hauptbau microphone channel", 116, "37.1 MHz"),
    ("Hertz wireless frequency", 117, "36.7 MHz"),
    ("headphones for Nusselt", 119, "headphones"),
    ("Engesser passenger lift", 121, "passenger"),
    ("wooden steps at the entrance", 124, "wooden steps"),
    ("Grashof headphones", 126, "headphones"),
    ("Tulla gallery access", 130, "gallery"),
    ("hours of elevator operation", 130, "15.30"),
    ("lecture hall 37 steep ramp", 133, "steep ramp"),
    ("Eiermann hearing assistance frequency", 135, "36.70 MHz"),
    ("Jordan lecturer area", 137, "lecturer"),
    ("Gerthsen restroom key", 139, "EU locking"),
    ("Otto Lehmann freight lift", 140, "freight elevator"),
    ("Gaede accessible toilet", 141, "EU locking"),
    ("Lichttechnik cargo lift", 143, "freight elevator"),
    ("Criegee elevator", 146, "30.44"),
    ("Fasanengarten radio microphone", 150, "36.70 MHz"),
    ("Multimedia rear entrance", 407, "rear side"),
    ("Audimax wheelchair toilet", 406, "Accessible toilet"),
    ("wireless internet password", None, None),
    ("coffee machine warranty", None, None),
    ("bicycle repair workshop", None, None),
    ("lunch menu vegetarian soup", None, None),
    ("exam registration deadline", None, None),
    ("solar panels electricity consumption", None, None),
]


def main(bundle: Path) -> None:
    docs = bundle / "documents"
    passages = [
        Chunk.model_validate_json(line)
        for line in (docs / "chunks.jsonl").read_bytes().splitlines()
    ]
    summaries = [
        Summary.model_validate_json(line)
        for line in (docs / "summaries.jsonl").read_bytes().splitlines()
    ]
    chunks = passages + chunks_of(summaries, passages)
    for _, number, span in CASES:
        if number:
            assert any(
                c.document_id == f"kit:hoersaal/{number}"
                and span in c.text
                and c.clearance_class == Persona.VISITOR
                for c in passages
            ), number
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=4)
    vectors = dict(
        zip([q for q, _, _ in CASES], model.embed([q for q, _, _ in CASES]), strict=True)
    )

    class Cached:
        def embed(self, deployment, text):
            return Embedded(tuple(map(float, vectors[text])), deployment, None)

    url = os.environ["SPATIAL_TEST_DATABASE_URL"]
    writer, index = PostgresSearchIndex(url), PostgresSearch(url)
    name = "eval_" + uuid4().hex
    venue = Venue("kit", Persona.VISITOR, {}, index=IndexRef(name, "minilm"))
    anchors = Anchors("places", None, space_ids=frozenset(a for c in passages for a in c.space_ids))
    made = by_document(summaries)
    writer.create(name, 384)
    try:
        for prefix in [True, False]:
            texts = [embedded_text(c, made[c.document_id].text if prefix else None) for c in chunks]
            writer.upload(
                name,
                [
                    IndexEntry(chunk=c, vector=tuple(v))
                    for c, v in zip(chunks, model.embed(texts), strict=True)
                ],
            )
            for cutoff in [None, -1, 0.25, 0.4, 0.5]:
                if not prefix and cutoff is None:
                    continue
                retriever = Retriever(
                    index,
                    None if cutoff is None else Cached(),
                    min_cosine=cutoff if cutoff is not None else -1,
                )
                results = [retriever.retrieve(venue, anchors, q) for q, _, _ in CASES]
                baseline = SummaryBaseline(index)
                for fusion in (False, True):
                    ranks, negative = [], []
                    for (_, num, span), result in zip(CASES, results, strict=True):
                        hits = baseline.compare(result) if fusion else result.passages
                        if not num:
                            negative.append(bool(hits))
                            continue
                        ranks.append(
                            next(
                                (
                                    p.rank
                                    for p in hits
                                    if p.chunk.document_id == f"kit:hoersaal/{num}"
                                    and span in p.chunk.text
                                ),
                                0,
                            )
                        )
                    print(
                        json.dumps(
                            dict(
                                prefix=prefix,
                                cosine=cutoff,
                                fusion=fusion,
                                top1=ranks.count(1),
                                top5=sum(map(bool, ranks)),
                                n=len(ranks),
                                mrr=round(mean(1 / r if r else 0 for r in ranks), 3),
                                negatives_with_hits=sum(negative),
                                negatives=len(negative),
                            )
                        )
                    )
    finally:
        writer.delete(name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
