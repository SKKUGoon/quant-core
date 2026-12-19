"""One value with its economic reference, release and logical evaluation times."""

from datetime import UTC
from typing import Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    field_validator,
    model_validator,
)


class FeatureValue[ValueT](BaseModel):
    """A logical evaluation record, not a timestamp of downloading historical data.

    Future effective dates are valid for publicly announced future actions.
    Frozen fields do not make an arbitrary mutable payload deeply immutable;
    prefer scalars, tuples or frozen Pydantic payload models.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: ValueT
    effective_at: AwareDatetime
    reported_at: AwareDatetime
    evaluated_at: AwareDatetime

    @field_validator("effective_at", "reported_at", "evaluated_at")
    @classmethod
    def normalize_timestamp_to_utc(cls, timestamp: AwareDatetime) -> AwareDatetime:
        return timestamp.astimezone(UTC)

    @model_validator(mode="after")
    def validate_evaluation_follows_release(self) -> Self:
        if self.evaluated_at < self.reported_at:
            raise ValueError("evaluated_at must not precede reported_at")
        return self
