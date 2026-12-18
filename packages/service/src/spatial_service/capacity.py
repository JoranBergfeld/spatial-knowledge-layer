"""Bind quantities to user wording. A room number is never a party size."""

import re

_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_NUMBER = r"(?:[1-9]\d{0,6}|" + "|".join(_WORDS[1:]) + ")"
_TOKEN = re.compile(rf"(?<![\w.+-]){_NUMBER}(?!\w|[.,]\d)", re.I)


def _value(token: str) -> int:
    return int(token) if token.isdecimal() else _WORDS.index(token.lower())


def group_size(question: str) -> int | None:
    sizes = set()
    for match in _TOKEN.finditer(question):
        before, after = question[: match.start()], question[match.end() :]
        if re.search(
            r"\b(?:room|hall|level|building|floor|lift|elevator|channel|wc|looking for)\s*$",
            before,
            re.I,
        ):
            continue
        if re.match(
            r"\s*(?:[kmg]?hz|cm|mm|metres?|kg|rooms?|trips?|floors?|minutes?|hours?|days?)\b",
            after,
            re.I,
        ):
            continue
        if re.match(r"\s+fit\b", after, re.I) and re.search(
            r"\b(?:would|will|can|could)\s*$", before, re.I
        ):
            sizes.add(_value(match[0]))
        if re.match(
            r"\s*(?:people|ppl|persons?|attendees?|visitors?|students?|guests?|of us|"
            r"seats?)\b",
            after,
            re.I,
        ) or re.search(
            r"\b(?:for|fits?|seat|hold|take|accommodate|group of|party of|split|"
            r"short of|we are)\s*$",
            before,
            re.I,
        ):
            sizes.add(_value(match[0]))
    if len(sizes) != 1:
        return None
    size = sizes.pop()
    return size if size <= 1_000_000 else None


def requested(question: str) -> bool:
    """Offer the relationship choice only for group fit, joint capacity or loads."""
    if re.search(
        r"\b(?:guide|manual|nearest|route|inventory|schedule|find|where|warranty|password)\b",
        question,
        re.I,
    ):
        return False
    if re.search(r"\blist\b", question, re.I) and not re.search(r"\bfits?\b", question, re.I):
        return False
    return bool(
        re.search(
            r"\b(?:combined|total|joint)\s+(?:seats|capacity|seating)\b|"
            r"\b(?:loads|trips)\b.*\b(?:lift|elevator|people|of us)\b|"
            r"\b(?:lift|elevator)\b.*\b(?:loads|trips)\b|"
            r"\b(?:we|us|group|party|everyone|class|all)\b.*\bfit\b|"
            r"\bfit\s+(?:us|our|everyone|the group)\b",
            question,
            re.I,
        )
        or group_size(question) is not None
        and re.search(
            r"\b(?:fits?|accommodate|space for|big enough|seats?|seating|hold|take|"
            r"capacit(?:y|ies)|"
            r"split|between|hall|room|or|trips|loads|shortfall)\b",
            question,
            re.I,
        )
    )


def reply(question: str) -> int | None:
    match = re.fullmatch(
        r"\s*(" + _NUMBER + r")(?:\s+(?:people|of us|students))?[.! ]*", question, re.I
    )
    if match and (size := _value(match[1])) <= 1_000_000:
        return size
    return None


def followup_size(question: str) -> int | None:
    """Only a standalone fit question can inherit the selected space."""
    if re.fullmatch(
        rf"\s*(?:(?:so|and) )?(?:(?:can|could) we fit|(?:does|will|would|could) "
        rf"(?:it )?fit) {_NUMBER}(?: people)?(?: (?:in )?there)?[?!. ]*"
        rf"|\s*(?:(?:so|and) )?(?:would|will|can|could) {_NUMBER}(?: people)? "
        rf"fit(?: (?:in )?there)?[?!. ]*",
        question,
        re.I,
    ):
        return group_size(question)
    return None


_EXTRA = re.compile(
    rf"\s*(?:(?:we |we actually |we've )?(?:have |got )?|plus |\+)({_NUMBER}) (?:extra|more)"
    r"(?: (?:people|now|coming|just showed up))*[,.!? ]*(?:so )?"
    r"(?:still (?:ok|okay|fit)|does it still fit|capacity issue)?[?!. ]*",
    re.I,
)


def revised_size(question: str, previous: int | None) -> int | None:
    """Only a single explicit change can be applied to a previous headcount."""
    if previous and (extra := _EXTRA.fullmatch(question)):
        total = previous + _value(extra[1])
        return total if total <= 1_000_000 else None
    # "the one we chose" names the place, not another attendee.
    change_text = re.sub(r"\b(?:the|that|this) one\b", "", question, flags=re.I)
    if not previous or len(_TOKEN.findall(change_text)) != 1:
        return None
    match = re.search(
        rf"\b({_NUMBER})(?: of (?:us|our (?:original )?group)| more| people| students)?"
        r"(?: just)? (cancels?|cancelled|canceled|dropped out|drop out|joined|join us)\b",
        change_text,
        re.I,
    )
    if not match:
        return None
    change = _value(match[1])
    size = previous + (change if match[2].lower().startswith("join") else -change)
    return size if 0 < size <= 1_000_000 else None


def selected_change(question: str, previous: int | None) -> int | None:
    """Bind an unqualified attendance change, never a new destination or comparison."""
    size = revised_size(question, previous)
    if size is None or _EXTRA.fullmatch(question):
        return size
    if re.fullmatch(
        rf"\s*(?:(?:and|what if|if|another|now)\s+)*(?:{_NUMBER})"
        r"(?: of (?:us|our (?:original )?group)| more| people| students)?"
        r"(?: just)? (?:cancels?|cancelled|canceled|dropped out|drop out|joined|join us)"
        r"(?:[.,!? ]+(?:how many |any )?(?:seats? |spaces? )?(?:spare|free|left)"
        r"(?: (?:in|at) (?:it|there|the one (?:you|we) (?:picked|chose)))?)?[.?! ]*",
        question,
        re.I,
    ):
        return size
    return None


def needs_headcount(question: str) -> bool:
    return bool(
        requested(question)
        and group_size(question) is None
        and re.search(r"\bfit\b", question, re.I)
    )
