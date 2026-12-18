"""Interpret visitor vocabulary only against the current persona's places and pages."""

import re
from collections.abc import Iterable

from spatial_service.conversation import ConversationState
from spatial_service.places import (
    BUILDING,
    ROOM,
    How,
    Outcome,
    Venue,
    first_ref,
    hall_text,
    hall_words,
    label,
    normalise,
    resolve_place,
    tier,
)
from spatial_service.plan import MentionKind

_TOPIC = re.compile(
    r"\b(?:accessib\w*|wheelchair|step[- ]free|lift|elevator|gallery|ramp|steps|"
    r"stairs?|staircase|entrance|(?:roll|wheel)(?:ing)? (?:straight )?(?:in|through)|"
    r"street address|contact (?:phone|number)|phone(?: number)?|"
    r"caretaker[’\x27]s number|headphones?|headsets?|earphones?|hearing loop|"
    r"microport|"
    r"mic(?:rophone)?s?|mikes?|frequenc(?:y|ies)|[kmg]?hz|"
    r"loo|wc|restroom|toilet|bathroom)\b",
    re.I,
)
_OTHER = re.compile(
    r"\b(?:nearest|closest|inventory|maintenance|"
    r"manual(?! (?:wheel)?chair)|handbook|repair|warranty)\b",
    re.I,
)
# A destination alone can still be located on a map without a routing origin.
_DIRECTIONS = re.compile(r"\b(?:directions|how (?:do|can) (?:i|we) get to)\b", re.I)
_PATH = re.compile(
    r"\b(?:route (?:to|from|via|between)|(?:plan|show|give|find) (?:me )?(?:a |the )?route|"
    r"between|distance|minutes|walk|from (?:room|building|the entrance))\b",
    re.I,
)
# These words have both visitor and operational meanings. Defer the choice to the
# guide classifier only when there is also a facility topic and a bound subject.
_MIXED = re.compile(r"\b(?:how many|servic\w*)\b", re.I)
_INSTALLED = re.compile(r"\binstalled\b", re.I)
_CATEGORY = re.compile(r"\b(?:kind|sort|type) of\s+", re.I)
_ROOM = re.compile(
    r"\b(?:room|raum|rm\.?)\s+(?:(?:number|marked|no\.?)\s*[,#:]?\s*)?(\d[\w-]*)\b", re.I
)
_NUMBER = re.compile(r"(?<![\w.])\d{1,4}\.\d{1,4}\b")
_LOCATION = re.compile(
    r"\b(?:where\w*|locat\w*|find\w*|which building|looking for|track down|"
    r"which way|point me)\b",
    re.I,
)
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth")
_DIGITS = {
    word: str(i)
    for i, word in enumerate("zero one two three four five six seven eight nine".split())
}
_DIGITS["oh"] = "0"
_DIGIT = "(?:" + "|".join(_DIGITS) + ")"
_SPOKEN = re.compile(rf"\b(?:room|raum) ({_DIGIT}(?:[ -]{_DIGIT}){{1,4}})\b")
_ASSETS = re.compile(
    r"\b(?:assets?|lights?|fixtures?|equipment|doors?|windows?|extinguishers?)\b", re.I
)
_DURATION = re.compile(
    r"\b(?:how long|how much time|duration|how many (?:hours|days|weeks|months|years)|"
    r"warranty (?:length|period|term)|how much warranty)\b",
    re.I,
)
_CREDENTIAL = re.compile(
    r"\b(?:pass(?:word|phrase)|(?:wi-?fi|wireless|network) (?:key|code))\b", re.I
)


def _mixed(question: str) -> bool:
    if _MIXED.search(question):
        return True
    if not _INSTALLED.search(question):
        return False
    if re.search(r"\b(?:count|list)\b", question, re.I):
        return True
    # A facility category asks for a description. Bind the noun after "of"
    # so a nearby facility cannot turn a different asset into a guide request.
    category = _CATEGORY.search(question)
    return not (category and _TOPIC.match(question, category.end()))


def incompatible_inventory(question: str, *, untyped: bool) -> bool:
    """A count cannot answer a duration or silently drop a requested asset category."""
    if guide_topic(question) or _DURATION.search(question) or _CREDENTIAL.search(question):
        return True
    if not untyped:
        return False
    subject = _CATEGORY.search(question) or re.search(r"\bhow many\s+", question, re.I)
    if not subject:
        return False
    # A place alone scopes a general inventory, not a particular kind of equipment.
    return not re.match(
        r"(?:assets?|items?|equipment|pieces of equipment|are|do|does)\b",
        question[subject.end() :],
        re.I,
    )


def mixed_sources(text: str) -> bool:
    return bool(
        re.search(r"\b(?:map|mapped|mapping)\b", text, re.I)
        and re.search(r"\b(?:guide|page|directory)\b", text, re.I)
    )


def property_question(text: str) -> bool:
    """Let the full planner bind map subjects before shortcuts discard them."""
    if re.search(r"\b(?:manual|guide|page|directions?|route|nearest|closest)\b", text, re.I):
        return False
    return bool(
        re.search(
            r"\b(?:capacit(?:y|ies)|seats?|seating|amenit(?:y|ies)|unisex|all-gender|"
            r"attributes?|ratings?|tagged|tags?|mapped|map description|on the map|"
            r"levels|floors|teaching use|described|descriptions?|"
            r"how many (?:people|can)|how (?:big|large)|trips|loads|shortfall|attendees)\b",
            text,
            re.I,
        )
        or (
            re.search(
                r"\b(?:wheelchair|accessible|accessibility|uses?|classified|flags?)\b", text, re.I
            )
            and re.search(
                r"\b(?:rooms?|toilets?|wc|loo|cafes?)\s+-?\d|\b\d{3}\b|\b(?:which|list|"
                r"find)\b.*\b(?:rooms|toilets|cafes|libraries)\b",
                text,
                re.I,
            )
        )
    )


def property_matches(text: str, venue: Venue) -> list[dict[str, str]]:
    """Suggest visible room labels omitted by the collapsed tree. Never select by rank."""
    words = hall_words(text)
    refs = set(re.findall(r"(?<![\w.-])-?\d+(?:\.\d+)?(?!\w|\.\d)", text))
    matches = []
    for space in venue.spaces.values():
        if tier(space) != ROOM or not space.label:
            continue
        ref = first_ref(space)
        terms = hall_words(space.name.value) if space.name else frozenset()
        if ref not in refs and not any(len(w) >= 4 and w != "hall" for w in terms & words):
            continue
        item = {"label": space.label.value}
        if "highway" in space.attributes:
            item["kind"] = space.attributes["highway"].value
        if ref:
            item["ref"] = ref
        if building := venue.building_of(space):
            item["building"] = first_ref(building) or label(building) or ""
        matches.append(item)
    # The visible ref and enclosing building together are stronger than a name fragment.
    scoped = [m for m in matches if m.get("building") in refs and m.get("ref") in refs]
    if scoped:
        matches = scoped
    return matches if len(matches) <= 16 else []


def is_location(text: str) -> bool:
    return bool(
        _LOCATION.search(text) or _DIRECTIONS.search(text) or _ROOM.fullmatch(normalise(text))
    )


def _numbers(question: str) -> tuple[list[str], list[str]]:
    """Extract a room identifier without consuming the two halves of a building ref."""
    text = _SPOKEN.sub(
        lambda m: "room " + "".join(_DIGITS[w] for w in re.split("[ -]", m[1])), normalise(question)
    )
    rest = _NUMBER.sub(" ", text)
    rooms = _ROOM.findall(rest)
    if not rooms and is_location(text):
        # An unlabelled identifier must end the phrase or introduce its scope.
        # A quantity within an asset name (e.g. "valve 50 mm") is not a room.
        rooms = re.findall(
            r"(?<![\w.])\d{2,5}[a-z]?\b(?=$|[,?!;:]|\s+(?:in|inside|at|within|over|on|of)\b)",
            rest,
        )
    return _NUMBER.findall(text), rooms


def _selection(text: str, count: int) -> int | None:
    """An ordinal qualifies a choice, not a floor or another new destination."""
    position = "|".join((*_ORDINALS, "last", "final"))
    noun = r"(?:one|option|choice|place|candidate|result|entry|suggestion)"
    if re.search(r"\b(?:not|except|neither|instead of|rather than)\b|n['’]t\b", text):
        return None
    tokens = re.findall(rf"\b(?:{position})\b", text)
    if len(tokens) == 1 and (
        re.fullmatch(rf"(?:{position})(?:,? please)?", text)
        or re.search(rf"\b(?:{position}) {noun}\b", text)
    ):
        return count if tokens[0] in ("last", "final") else _ORDINALS.index(tokens[0]) + 1
    numbered = re.fullmatch(
        r"(?:option|choice|candidate|result) (\w+)(?:,? (?:please|thanks))?", text
    )
    if numbered and not tokens:
        digit = _DIGITS.get(numbered[1], numbered[1])
        if re.fullmatch("[1-9]", digit):
            return int(digit)
    return None


def candidate(question: str, venue: Venue, state: ConversationState) -> int | None:
    """Intersect the offered choices with all supplied constraints."""
    pending = state.pending
    if not pending or pending.kind != MentionKind.PLACE or not state.questions:
        return None
    ids = pending.candidates
    if (
        _OTHER.search(question)
        or _PATH.search(question)
        or _DIRECTIONS.search(question)
        or _mixed(question)
        or _TOPIC.search(question)
        or _ASSETS.search(question)
    ):
        return None
    text = normalise(question)
    numbers, rooms = _numbers(text)
    ordinal = _selection(text, len(ids))
    if ordinal is not None:
        if not numbers and not rooms:
            return ordinal
        if not 1 <= ordinal <= len(ids):
            return None
    if len(numbers) != 1 or len(rooms) > 1:
        return None
    matches = []
    for n, key in enumerate(ids, 1):
        room = venue.spaces[key]
        parent = venue.building_of(room)
        if (
            parent
            and first_ref(parent) == numbers[0]
            and (not rooms or first_ref(room) == rooms[0])
        ):
            matches.append(n)
    if ordinal is not None:
        return ordinal if ordinal in matches else None
    return matches[0] if len(matches) == 1 else None


def location(question: str, venue: Venue) -> list[str]:
    """Bind map references. Defer actual routes, assets and mixed scopes."""
    if _TOPIC.search(question) or _ASSETS.search(question):
        return []
    directions = _DIRECTIONS.search(question)
    if (
        _OTHER.search(question)
        or _mixed(question)
        or _PATH.search(question)
        or guide_topic(question)
    ):
        return []
    if re.search(r"\b(?:via|route)\b", question, re.I) or (
        directions and re.search(r"\bfrom (?!here\b)", question, re.I)
    ):
        return []
    buildings, rooms = _numbers(question)
    literal = re.fullmatch(r"where is (.+)", normalise(question))
    if literal and rooms:
        found = resolve_place(venue, literal[1])
        if found.ids and found.how in (How.LABEL, How.BUILDING_AND_ROOM, How.BARE_NUMBER):
            return [literal[1]]
    locating = (
        is_location(question)
        or len(question.split()) <= 4
        or bool(
            rooms and re.search(r"\b(?:timetable|room assignment|class schedule)\b", question, re.I)
        )
    )
    if directions and rooms and venue.default_origin:
        return []
    if len(rooms) == 1 and locating:
        if len(buildings) == 1:
            return [f"building {buildings[0]}", f"room {rooms[0]}"]
        if not buildings and not re.search(
            r"\b(?:in|at|inside|of)\s+(?:the )?(?!(?:campus|kit|room|raum)\b)\w+", question, re.I
        ):
            if _ROOM.search(question) or _SPOKEN.search(normalise(question)):
                return [f"room {rooms[0]}"]
            if resolve_place(venue, rooms[0]).ids:
                return [rooms[0]]
    # Resolve a short standalone label before the venue tree loses lettered rooms.
    if locating and not directions and not buildings and not rooms:
        subject, _, locator = question.partition(",")
        if _LOCATION.fullmatch(normalise(locator)) and 0 < len(subject.split()) <= 5:
            match = resolve_place(venue, subject)
            if match.outcome == Outcome.RESOLVED and tier(venue.spaces[match.ids[0]]) == ROOM:
                return [subject]
    words = hall_words(question)
    if "hall" not in words or not locating:
        return []
    names = {}
    for space in venue.spaces.values():
        if tier(space) != ROOM or not space.name or not (name := label(space)):
            continue
        tokens = hall_words(space.name.value)
        if "hall" not in tokens or len(tokens) < 2 or not tokens <= words:
            continue
        if all(_hall_id(question, w) for w in tokens if len(w) == 1 or w.isdigit()):
            names[name] = tokens
    # Prefer the full label over a strict subset, e.g. Main Hall A over Hall A.
    best = [
        name
        for name, tokens in names.items()
        if not any(tokens < other for other in names.values())
    ]
    if len(best) != 1:
        return []
    if (
        directions
        and venue.default_origin
        and any(venue.doors.get(space.id) for space in venue.by_label.get(normalise(best[0]), []))
    ):
        return []
    return best


def _hall_id(question: str, token: str) -> bool:
    """Keep short identifiers adjacent to the hall marker, in either order."""
    identifier = re.escape(token)
    text = hall_text(question)
    if re.search(rf"\bhall {identifier}\b", text):
        return True
    # In English "a hall" is usually indefinite. "The A hall" names a choice.
    if token == "a":
        return bool(re.search(r"\bthe a hall\b", text))
    return bool(re.search(rf"\b{identifier} hall\b", text))


def unrelated(question: str) -> bool:
    return bool(
        _OTHER.search(question)
        or _DIRECTIONS.search(question)
        or _PATH.search(question)
        or ((_ASSETS.search(question) or _mixed(question)) and not _TOPIC.search(question))
    )


def has_credentials(question: str) -> bool:
    return bool(_CREDENTIAL.search(question))


def facility(question: str) -> bool:
    return bool(_TOPIC.search(question) and not unrelated(question))


def guide_topic(question: str) -> bool:
    return facility(question) and not _mixed(question)


def page(text: str, venue: Venue, titles: Iterable[tuple[str, str]]) -> tuple[str, str] | None:
    """Only distinctive title terms may select a guide. Never break ties by rank."""
    words = hall_words(text)
    matches: dict[tuple[str, str], frozenset[str]] = {}
    for title, key in titles:
        if key not in venue.spaces:
            continue
        name = _NUMBER.sub("", title)
        terms = hall_words(name) - {
            "hall",
            "room",
            "building",
            "campus",
            "guide",
            "page",
            "accessibility",
            "main",
            "large",
            "small",
            "upper",
            "floor",
            "entry",
            "access",
        }
        shared = terms & words
        if not any(
            (len(w) >= 4 and not w.isdigit()) or (w.isdigit() and _hall_id(text, w)) for w in shared
        ):
            continue
        space = venue.spaces[key]
        scope: str | None
        if tier(space) == BUILDING and space.ref:
            scope = f"building {first_ref(space)}"
        else:
            scope = label(space)
        if scope:
            matches[title, scope] = terms
    if len(matches) == 1:
        return next(iter(matches))
    # A full name can disambiguate partial matches only when it accounts for
    # every shared term. Equal or competing names still need clarification.
    for candidate, terms in matches.items():
        if terms <= words and all(
            (other & words) < terms for key, other in matches.items() if key != candidate
        ):
            return candidate
    return None


def route_covers_buildings(question: str, venue: Venue, endpoints: set[str]) -> bool:
    """A real path between identically numbered rooms elsewhere is still wrong."""
    required = re.findall(r"\b(?:building|bldg|location)\s+(\d+\.\d+)\b", question, re.I)
    if not required:
        return True
    buildings = [venue.building_of(venue.spaces[k]) or venue.spaces[k] for k in endpoints]
    return set(required) <= {first_ref(b) for b in buildings}


def needs_booking_data(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:who (?:has )?(?:booked|reserved)|(?:whose|which) (?:bookings?|"
            r"reservations?)|"
            r"(?:free|vacant|occupied|available) (?:right now|now|rn|today|tomorrow|"
            r"this (?:morning|afternoon|evening))|"
            r"(?:book|reserve) (?:me )?(?:\w+ )?(?:seats?|room|hall))\b",
            question,
            re.I,
        )
        and not re.search(r"\b(?:step[- ]free|barrier[- ]free|free of charge)\b", question, re.I)
    )


def limitation(question: str) -> str | None:
    """Static records cannot establish a live reading or confirm an action."""
    if needs_booking_data(question):
        return "I don't have access to bookings or live occupancy."
    if has_credentials(question):
        return "I don't have access to network credentials."
    for pattern, reason in _UNAVAILABLE:
        if re.search(pattern, question, re.I):
            return reason
    return None


_UNAVAILABLE = (
    (
        r"\b(?:operational|working|running|out of order) (?:today|now|rn|right now)|"
        r"\b(?:current|live|latest) (?:co2|temperature|pressure|reading|status|stock)|"
        r"\b(?:lift|elevator|alarm panel|equipment) status\b|"
        r"\bwait(?:ing)? time\b|\bhow long is the wait\b",
        "I can't verify live conditions or equipment status from the snapshot.",
    ),
    (
        r"\b(?:open work orders?|(?:report|fix) (?:a |the )?(?:broken|faulty)|"
        r"turn (?:it |the \w+ )?(?:down|up|on|off))\b",
        "I can't access work orders, file reports or control equipment.",
    ),
    (
        r"\b(?:next (?:lecture|class)(?! hall)|(?:teaches|teaching) next|"
        r"class timetable|on[- ]call)\b",
        "I don't have access to class timetables or duty rosters.",
    ),
    (
        r"\b(?:price (?:of|at)|(?:electricity|electric|elec|energy|water) bill)\b",
        "I don't have access to current prices or utility bills.",
    ),
)


def needs_service_history(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:last (?:inspected|serviced|checked|inspection|service)|"
            r"(?:inspection|service|maintenance) history)\b",
            question,
            re.I,
        )
    )
