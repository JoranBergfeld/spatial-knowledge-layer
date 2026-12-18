"""Host-owned sentences over typed facts. Only passage prose comes from a model."""

from typing import Any

from spatial_service.facts import Answer
from spatial_service.grounding import DraftSegment


def _ref(key: str | None, fallback: str = "") -> str:
    return "{" + key + "}" if key else fallback


def _join(refs: list[str]) -> str:
    return " and ".join(_ref(ref) for ref in refs)


def _filters(filters: list[dict[str, Any]], lines: list[DraftSegment]) -> None:
    for item in filters:
        lines.append(DraftSegment(text=f"Counted: {_ref(item['condition'])}.", cites=[]))
        if gap := item.get("not_recorded"):
            text = f"{_join(gap['counts'])} with {_ref(gap['as'])}."
            lines.append(DraftSegment(text=text, cites=[]))


def render(answer: Answer) -> list[DraftSegment]:
    data = answer.payload
    lines: list[DraftSegment] = []

    def say(text: str) -> None:
        lines.append(DraftSegment(text=text, cites=[]))

    if "properties" in data:
        for idx, (subject, *values) in enumerate(data["properties"]):
            prefix = "Map record for " if answer.passages else ""
            if data["duplicates"]:
                prefix = "One map record for " if idx == 0 else "Another map record for "
            say(prefix + _ref(subject) + " — " + ", ".join(_ref(v) for v in values) + ".")
        for comparison, cites in data["comparisons"]:
            if isinstance(comparison, list):
                text = "Highest listed capacity: " + _join(comparison)
            else:
                text = _ref(comparison)
            lines.append(DraftSegment(text=text + ".", cites=cites))
        if data["more"]:
            say(f"Another {_ref(data['more'])} matches are not shown.")
    elif "subject" in data:
        subject = _ref(data["subject"])
        if answer.passages:
            say(f"About {subject}.")
        else:
            parents = ", ".join(_ref(f.ref) for f in answer.facts[1:])
            say(f"{subject} is in {parents}." if parents else f"{subject}.")
            if data.get("position_missing"):
                say(f"The exact position of {subject} is not recorded.")
    elif "routes" in data:
        for route in data["routes"]:
            origin = _ref(route["origin"], "the starting point")
            for path in [route, *route["alternatives"]]:
                dest = _ref(path["destination"], "the destination")
                via = ", ".join(_ref(place) for place in path["via"])
                direction = f"From {origin} to {dest}"
                if via:
                    direction += f" via {via}"
                if modes := path["changes_level_by"]:
                    direction += " (by " + " and ".join(modes) + ")"
                say(f"{direction}: {_ref(path['duration'])}, {_ref(path['distance'])}.")
    elif "nearest" in data:
        for row in data["nearest"]:
            where = _ref(row["in"], "a room with no label")
            text = f"Nearest {_join(data['types'])}: {_join(row['counts'])} in {where}"
            if "duration" in data:
                text += f", {_ref(data['duration'])}, {_ref(data['distance'])}"
            else:
                text += f", in the same {_ref(data.get('shared'), 'place')}"
            say(text + ".")
    else:
        scope = _ref(data.get("scope"), "The venue")
        say(f"{scope} holds {_join(data['total'])}.")
        if answer.passages:
            _filters(data.get("filters", []), lines)
            return lines
        for row in data.get("rows", []):
            say(f"{_ref(row['of'])}: {_join(row['counts'])}.")
        if gaps := data.get("no_recorded_installations"):
            say(f"No recorded installations: {_join(gaps)}.")
        if unknown := data.get("in_spaces_with_no_label"):
            say(f"In spaces without labels: {_join(unknown)}.")
        for key, label in (
            ("more_rows", "Additional rows"),
            ("more_no_recorded_installations", "Other spaces without records"),
            ("position_not_recorded", "Position not recorded"),
        ):
            if key in data:
                say(f"{label}: {_ref(data[key])}.")
        _filters(data.get("filters", []), lines)
        for job in data.get("jobs", []):
            say(f"{_ref(job['type'])} has {_ref(job['jobs'])}.")
        for interval in data.get("intervals", []):
            say(f"{_ref(interval)}.")
        for kind in data.get("no_jobs", []):
            say(f"No planned maintenance is recorded for {_ref(kind)}.")
        if "more_no_jobs" in data:
            say(f"{_ref(data['more_no_jobs'])} more types have none.")
        if nearby := data.get("nearby"):
            for row in nearby["rows"]:
                say(f"Also in {_ref(nearby['building'])}: {_join(row['counts'])}.")
    return lines
