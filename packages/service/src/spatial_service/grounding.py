"""Fill structured sentences from host facts and check passage citations and source spans.

The website performs the separate entailment check for document paraphrases.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spatial_core.records import DocumentKind
from spatial_service.facts import ANY_ASSETS, Citation, Fact, FactKind
from spatial_service.retrieval import DroppedSegment, Passage, link

_PLACEHOLDER = re.compile(r"\{(f[0-9]+)\}")
# The model writing the noun anyway, right after the count: not said twice.
_NOUN_WRITTEN = re.compile(r"\s+(?:assets?|items?)\b", re.IGNORECASE)
# A segment about what the documents leave out. Short on purpose: the wordings seen,
# and their near neighbours. "The manual says do not open it" is not one.
_SAYS_NOTHING = re.compile(
    r"\b(?:do|does|did)(?:\s+not|n['’]t)\s+(?:say|mention|cover|contain|describe|include|"
    r"give|provide|address|discuss|specify|state)\b"
    r"|\bsays?\s+nothing\b|\bnothing\s+(?:about|on|regarding)\b|\bnot\s+mentioned\b"
    r"|\bno\s+(?:information|mention|details?)\b"
    r"|\b(?:no|none\s+of\s+the)\s+(?:documents?|passages?|manuals?)\b",
    re.IGNORECASE,
)
_PASSAGE_REF = re.compile(r"p[0-9]+")
# A quoted span: straight or curly double quotes.
_QUOTED = re.compile(r"\"([^\"]+)\"|“([^”]+)”")


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DraftSegment(_Model):
    text: str = Field(min_length=1, max_length=500)
    cites: list[str]


class Draft(_Model):
    """What the composing model returns."""

    segments: list[DraftSegment]


class FieldSelection(_Model):
    fields: list[str] = Field(max_length=8)


def guide_fields(passages: Iterable[Passage]) -> dict[str, tuple[str, str]]:
    """Only use selection for directories with a heading and labelled lines."""
    fields = {}
    for passage in passages:
        if passage.chunk.kind != DocumentKind.ACCESSIBILITY_PAGE:
            return {}
        lines = [line.strip() for line in passage.chunk.text.splitlines() if line.strip()]
        if not lines or ":" in lines[0]:
            return {}
        heading = lines[0]
        for n, line in enumerate(lines[1:], 1):
            if (
                ":" not in line
                or len(heading) + len(line) > 490
                or re.search('[“”"]', heading + line)
            ):
                return {}
            fields[f"{passage.ref}.{n}"] = (heading, line)
    return fields


def selected_draft(text: str, fields: dict[str, tuple[str, str]]) -> Draft:
    """Copy the subject and complete field. Both spans still go through provenance."""
    selection = FieldSelection.model_validate_json(text)
    # Some writers return the full path in entries. Accept it only when
    # both the heading and the field ID identify the very same source.
    paths = {f"{title}.{key}": key for key, (title, _) in fields.items()}
    keys = [paths.get(value, value) for value in selection.fields]
    segments = []
    for key in dict.fromkeys(keys):
        if key not in fields:
            raise ValueError("unavailable source field")
        heading, line = fields[key]
        segments.append(DraftSegment(text=f"“{heading}” — “{line}”", cites=[key.split(".")[0]]))
    return Draft(segments=segments)


class CompositionRejected(Exception):
    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class PassageCitation(_Model):
    """A passage a segment cites, with its whole text, for the entailment check elsewhere."""

    ref: str
    chunk_id: str
    document_id: str
    kind: str
    title: str
    # The ingested English text: the translation, where the original was not English.
    text: str
    # The spans the segment quotes from it, each found in the text word for word.
    quotes: list[str]
    # Where the original lives. None when the source was offline at build: then
    # it is cited unlinked, as of the day build checked.
    url: str | None
    link_status: str
    link_checked_on: str
    translated: bool
    # The original's language.
    language: str


class Segment(_Model):
    text: str
    citations: list[Citation]
    # The passages a document segment cites. Empty for a segment of facts alone.
    passages: list[PassageCitation] = []


def _squash(text: str) -> str:
    return " ".join(text.split())


def _source_span(span: str, source: str) -> bool:
    """A copied value cannot be a fragment of another value, such as 9 inside 90."""
    if not span:
        return False
    if not any(ch.isdigit() for ch in span):
        return span in source
    # Keep decimals, signs and fractions intact even for very short quotations.
    return (
        re.search(
            r"(?<!\w)(?<![+−-])(?<!\d[.,/])" + re.escape(span) + r"(?!\w|[.,/]\d)",
            source,
        )
        is not None
    )


def _ungrounded(
    segment: DraftSegment, by_passage: dict[str, Passage]
) -> tuple[list[str], dict[str, list[str]]]:
    """Why a segment fails provenance, and the spans it quotes, by the passage each is in."""
    reasons = []
    cited = [ref for ref in segment.cites if _PASSAGE_REF.fullmatch(ref)]
    for ref in cited:
        if ref not in by_passage:
            reasons.append(f"cites {ref}, which is not a passage retrieved this turn")
    known = [ref for ref in dict.fromkeys(cited) if ref in by_passage]
    quotes: dict[str, list[str]] = {ref: [] for ref in known}
    for match in _QUOTED.finditer(segment.text):
        span = _squash(match[1] or match[2])
        home = next(
            (ref for ref in known if _source_span(span, _squash(by_passage[ref].chunk.text))), None
        )
        if home is None:
            reasons.append("quotes text that is not in a passage it cites")
        else:
            quotes[home].append(span)
    return reasons, quotes


def _off_the_passages(segment: DraftSegment, by_ref: dict[str, Fact]) -> list[str]:
    """Why a segment of a document answer is not about what the passages say."""
    reasons = []
    names = set(_PLACEHOLDER.findall(segment.text)) | (set(segment.cites) & by_ref.keys())
    if names and any(_PASSAGE_REF.fullmatch(ref) for ref in segment.cites):
        reasons.append("names a fact and cites a passage, and a segment rests on one or the other")
    if _SAYS_NOTHING.search(_PLACEHOLDER.sub("", segment.text)):
        reasons.append("says what the documents do not say")
    return reasons


def _jammed(text: str, by_ref: dict[str, Fact]) -> list[str]:
    """Count placeholders run straight into another placeholder that is not what they count."""
    reasons = []
    found = list(_PLACEHOLDER.finditer(text))
    for one, after in zip(found, found[1:], strict=False):
        fact = by_ref.get(one[1])
        if (
            fact is None
            or fact.kind is not FactKind.COUNT
            or text[one.end() : after.start()].strip()
        ):
            continue
        if after[1] != fact.noun:
            reasons.append(f"runs {{{one[1]}}} into {{{after[1]}}}: a count is followed by words")
    return reasons


def _filled(text: str, by_ref: dict[str, Fact]) -> tuple[str, list[str]]:
    """The segment with its placeholders filled, and the type facts a count put in for itself."""
    used = set(_PLACEHOLDER.findall(text))
    out: list[str] = []
    nouns: list[str] = []
    position = 0
    for match in _PLACEHOLDER.finditer(text):
        fact = by_ref[match[1]]
        out += [text[position : match.start()], fact.text]
        position = match.end()
        if fact.noun is None or fact.noun in used:
            continue
        if fact.noun == ANY_ASSETS:
            if not _NOUN_WRITTEN.match(text, position):
                out.append(" asset" if fact.citation.count == 1 else " assets")
        else:
            out.append(f" {by_ref[fact.noun].text}")
            nouns.append(fact.noun)
    out.append(text[position:])
    return "".join(out), nouns


def ground(
    text: str | Draft,
    facts: list[Fact],
    required: Iterable[str] = (),
    together: Iterable[list[str]] = (),
    passages: Iterable[Passage] = (),
    *,
    trusted: int = 0,
) -> tuple[list[Segment], list[DroppedSegment]]:
    """Segments from a model's raw output, and the ones provenance dropped.

    Raises CompositionRejected for anything wrong with a fact. With no passages
    nothing is ever dropped, and a quotation mark is just punctuation.
    """
    by_passage = {passage.ref: passage for passage in passages}
    try:
        draft = text if isinstance(text, Draft) else Draft.model_validate_json(text)
    except ValidationError as error:
        raise CompositionRejected(
            [f"{'.'.join(map(str, e['loc'])) or 'draft'}: {e['msg']}" for e in error.errors()]
        ) from error

    by_ref = {fact.ref: fact for fact in facts}
    reasons: list[str] = []
    if not draft.segments:
        reasons.append("no segments")
    named: set[str] = set()
    dropped: dict[int, list[str]] = {}
    quoted: dict[int, dict[str, list[str]]] = {}
    for number, segment in enumerate(draft.segments, start=1):
        if by_passage and number > trusted:
            failures, quoted[number] = _ungrounded(segment, by_passage)
            failures += _off_the_passages(segment, by_ref)
            if any(not _PASSAGE_REF.fullmatch(r) and r not in by_ref for r in segment.cites):
                failures.append("unknown citation")
            if not quoted[number] and not failures:
                failures.append("a document claim needs a passage citation")
            if failures:
                dropped[number] = failures
                continue
            # Numbers must be in verified quotations or an exact source excerpt.
            remainder = _QUOTED.sub("", segment.text)
            if any(ch.isdigit() for ch in remainder):
                span = _squash(segment.text)
                home = next(
                    (
                        ref
                        for ref in quoted[number]
                        if _source_span(span, _squash(by_passage[ref].chunk.text))
                    ),
                    None,
                )
                if home:
                    quoted[number][home].append(span)
                else:
                    failures.append("numeric claim is not a cited source span")
            if failures:
                dropped[number] = failures
            continue
        reasons += [f"segment {number} {why}" for why in _jammed(segment.text, by_ref)]
        used = set(_PLACEHOLDER.findall(segment.text))
        named |= used
        for ref in sorted((used | set(segment.cites)) - by_ref.keys()):
            # In a document answer a passage reference is provenance's to judge.
            if not (by_passage and _PASSAGE_REF.fullmatch(ref)):
                reasons.append(f"segment {number} names {ref}, which is not a fact")
        if not segment.cites and not used:
            reasons.append(f"segment {number} cites nothing")
        if "{" in _PLACEHOLDER.sub("", segment.text) or "}" in _PLACEHOLDER.sub("", segment.text):
            reasons.append(f"segment {number} has a malformed placeholder")
    for ref in required:
        if ref not in named:
            reasons.append(f"no segment names {ref}, which the answer has to")
    for halves in together:
        missing = [ref for ref in halves if ref not in named]
        if missing and len(missing) < len(halves):
            reasons.append(
                f"{', '.join(missing)} is left out, but it is one count with "
                f"{', '.join(ref for ref in halves if ref in named)}"
            )
    if reasons:
        raise CompositionRejected(reasons)

    segments = []
    for number, segment in enumerate(draft.segments, start=1):
        if number in dropped:
            continue
        if number in quoted:
            segments.append(
                Segment(
                    text=segment.text,
                    citations=[],
                    passages=[
                        _passage_citation(by_passage[ref], quotes)
                        for ref, quotes in quoted[number].items()
                    ],
                )
            )
            continue
        text, nouns = _filled(segment.text, by_ref)
        refs = dict.fromkeys([*_PLACEHOLDER.findall(segment.text), *segment.cites, *nouns])
        segments.append(
            Segment(
                text=text,
                citations=[by_ref[ref].citation for ref in refs if ref in by_ref],
                passages=[],
            )
        )
    notes = [DroppedSegment(segment=number, reasons=why) for number, why in dropped.items()]
    return segments, notes


def _passage_citation(passage: Passage, quotes: list[str]) -> PassageCitation:
    chunk = passage.chunk
    return PassageCitation(
        ref=passage.ref,
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        kind=chunk.kind.value,
        title=chunk.title,
        text=chunk.text,
        quotes=quotes,
        url=link(chunk),
        link_status=chunk.link_status.value,
        link_checked_on=chunk.link_checked_on,
        translated=chunk.translated,
        language=chunk.language,
    )
