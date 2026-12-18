"""Frozen summary fusion baseline, used only by the paired retrieval evaluation."""

from dataclasses import replace

from spatial_core.records import Chunk, ChunkRole
from spatial_core.search import RRF_K, Hit, Query, SearchQueries
from spatial_service.retrieval import Passage, Retrieval


class SummaryBaseline:
    """Replay the same query vector and filter against both roles, with no second model call."""

    def __init__(self, index: SearchQueries) -> None:
        self.index = index

    def compare(self, result: Retrieval) -> tuple[Passage, ...]:
        if result.index is None or not result.filter.anchored:
            return ()
        chosen = replace(result.filter, roles=(ChunkRole.PASSAGE, ChunkRole.SUMMARY))
        asked = Query(
            text=result.query,
            filter=chosen,
            vector=result.embedding.vector if result.embedding else None,
            top=result.top * 4,
            min_cosine=result.min_cosine,
        )
        hits = self.index.search(result.index, asked)
        passed = [hit for hit in hits if chosen.matches(hit.chunk)]
        # A summary's rank is its document's. The best one, if an index held two.
        by_summary: dict[str, int] = {}
        for hit in passed:
            if not hit.chunk.is_evidence:
                by_summary.setdefault(hit.chunk.document_id, hit.rank)
        own = {hit.chunk.id: hit for hit in passed if hit.chunk.is_evidence}
        missing = by_summary.keys() - {hit.chunk.document_id for hit in own.values()}
        fetched: dict[str, Hit] = {}
        if missing:
            only = replace(chosen, roles=(ChunkRole.PASSAGE,), document_ids=frozenset(missing))
            # A plain fetch, not a search: these passages did not match the query themselves.
            more = self.index.search(result.index, Query(text=None, filter=only, top=asked.top))
            fetched = {hit.chunk.id: hit for hit in more if only.matches(hit.chunk)}

        def fused(chunk: Chunk) -> float:
            score = 0.0
            if chunk.id in own:
                score += 1 / (RRF_K + own[chunk.id].rank)
            if chunk.document_id in by_summary:
                score += 1 / (RRF_K + by_summary[chunk.document_id])
            return score

        def order(chunk: Chunk) -> tuple[float, int, str]:
            # Passages fetched for a summary have no rank of their own: after those that do.
            rank = own[chunk.id].rank if chunk.id in own else len(passed) + fetched[chunk.id].rank
            return (-fused(chunk), rank, chunk.id)

        def lifted(chunk: Chunk) -> bool:
            # Its summary matched better than it did itself, or it did not match at all.
            summary = by_summary.get(chunk.document_id)
            return summary is not None and (chunk.id not in own or summary < own[chunk.id].rank)

        # Evidence only, whatever came back. A summary never gets past this line.
        found = (*own.values(), *fetched.values())
        evidence = [hit.chunk for hit in found if hit.chunk.is_evidence]
        best = sorted(evidence, key=order)[: result.top]
        return tuple(
            Passage(ref=f"p{number}", rank=number, chunk=chunk, via_summary=lifted(chunk))
            for number, chunk in enumerate(best, start=1)
        )
