"""Compact model-facing operations. The host still validates every executable step."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from spatial_service.conversation import Missing
from spatial_service.plan import (
    ALTERNATIVES_CAP,
    FILTER_CAP,
    MENTION_CAP,
    ROUTE_STEP_CAP,
    STEP_CAP,
    Filter,
    Predicate,
)

Label = Annotated[str, Field(min_length=1, max_length=MENTION_CAP)]
Path = Annotated[list[Label], Field(max_length=STEP_CAP)]
Fields = Annotated[list[str], Field(min_length=1, max_length=10)]
Filters = Annotated[list[Filter], Field(max_length=FILTER_CAP)]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Location(_Request):
    shape: Literal["place-location"]
    place: Path = Field(min_length=1)


class Guide(_Request):
    shape: Literal["place-document"]
    place: Path = Field(min_length=1)
    query: Label


class Properties(_Request):
    shape: Literal["properties"]
    place: Path = []
    subjects: Path = []
    fields: Fields


class Comparison(Properties):
    subjects: list[Label] = Field(min_length=1, max_length=1)


class Find(_Request):
    shape: Literal["find-places"]
    place: Path = []
    where: list[Predicate] = Field(min_length=1, max_length=FILTER_CAP)
    fields: Fields


class Destination(_Request):
    text: Label
    kind: Literal["place", "description", "asset-type", "asset"] = "place"
    within: Path = []


class Route(_Request):
    shape: Literal["route"]
    origin: Path = []
    destinations: list[Destination] = Field(min_length=1, max_length=ROUTE_STEP_CAP)
    step_free: bool = False
    alternatives: int = Field(default=1, ge=1, le=ALTERNATIVES_CAP)


class Inventory(_Request):
    shape: Literal["asset-containment"]
    place: Path = []
    asset_type: Label | None = None


class Aggregation(_Request):
    shape: Literal["asset-aggregation"]
    place: Path = []
    asset_type: Label | None = None
    by: Label
    filters: Filters = []


class Filtered(_Request):
    shape: Literal["attribute-filter"]
    place: Path = []
    asset_type: Label | None = None
    filters: Filters = Field(min_length=1)


class AssetLocation(_Request):
    shape: Literal["asset-location"]
    asset: Label


class ScopedProximity(_Request):
    shape: Literal["proximity"]
    place: Path = []
    asset_type: Label
    filters: Filters = []


class Proximity(ScopedProximity):
    asset: Label | None = None


class ScopedMaintenance(_Request):
    shape: Literal["asset-maintenance"]
    place: Path = []
    asset_type: Label | None = None


class Maintenance(ScopedMaintenance):
    asset: Label | None = None


class ScopedManual(_Request):
    shape: Literal["asset-document"]
    place: Path = []
    asset_type: Label | None = None
    query: Label
    filters: Filters = []


class Manual(ScopedManual):
    asset: Label | None = None


class ScopedAssetProperties(_Request):
    shape: Literal["asset-properties"]
    place: Path = []
    asset_type: Label | None = None
    fields: Fields


class AssetProperties(ScopedAssetProperties):
    asset: Label | None = None


class MissingInput(_Request):
    shape: Literal["clarify"]
    missing: Missing


class Decline(_Request):
    shape: Literal["unsupported", "step-dependent"]


Common = (
    Location
    | Guide
    | Properties
    | Find
    | Route
    | Inventory
    | Aggregation
    | Filtered
    | MissingInput
    | Decline
)


class LookupIntent(_Request):
    request: Common | AssetLocation | Proximity | Maintenance | Manual | AssetProperties


class ScopedLookupIntent(_Request):
    """No earlier asset can be referenced. Keep type and place operands available."""

    request: Common | ScopedProximity | ScopedMaintenance | ScopedManual | ScopedAssetProperties


class CombinedIntent(_Request):
    """The host binds one named map subject to the user's guide question."""

    request: Comparison | Decline


class CapacityIntent(_Request):
    shape: Literal["properties", "unsupported"]
    subjects: Path = []
    place: Path = []
    fields: list[str] = Field(default=[], max_length=10)
    relation: Literal["listed", "combined", "individual", "loads"]


class FieldRepair(_Request):
    """Replacement names in the order of the unknown fields. Empty means unavailable."""

    replacements: list[Label] = Field(max_length=10)
