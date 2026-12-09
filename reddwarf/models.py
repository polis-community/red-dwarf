# Imported as a module: Vote and Statement have a field named `datetime`, which
# shadows a bare `datetime` type in their annotations under Python 3.14's lazy
# annotation evaluation (PEP 649).
import datetime as dt
from enum import IntEnum
from typing import Literal, TypeAlias

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    NonNegativeInt,
    field_serializer,
    field_validator,
)


class VoteEnum(IntEnum):
    AGREE = 1
    PASS = 0
    DISAGREE = -1


class ModeratedEnum(IntEnum):
    APPROVED = 1
    UNMODERATED = 0
    REJECTED = -1


IncrementingId: TypeAlias = NonNegativeInt


class Vote(BaseModel):
    @field_serializer("modified")
    def serialize_modified(self, modified: dt.datetime, _info):
        return modified.timestamp() * 1000

    participant_id: IncrementingId = Field(
        validation_alias=AliasChoices("participant_id", "pid", "voter-id"),
        serialization_alias="participant_id",
    )
    statement_id: IncrementingId = Field(
        validation_alias=AliasChoices("statement_id", "tid", "comment-id"),
    )
    vote: VoteEnum
    weight_x_32767: int | None = None
    modified: dt.datetime = Field(
        validation_alias=AliasChoices("modified", "timestamp"),
        serialization_alias="modified",
    )
    conversation_id: str | None = None
    datetime: str | None = Field(default=None, exclude=True)


class Statement(BaseModel):
    txt: str = Field(
        validation_alias=AliasChoices("txt", "comment-body"),
    )
    statement_id: IncrementingId = Field(
        validation_alias=AliasChoices("statement_id", "tid", "comment-id"),
    )
    created: dt.datetime = Field(
        validation_alias=AliasChoices("timestamp", "created"),
    )
    tweet_id: int | None = None
    quote_src_url: str | None = None
    is_seed: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("is_seed", "is-seed"),
    )
    is_meta: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("is_meta", "is-meta"),
    )
    lang: str | None = None
    participant_id: IncrementingId = Field(
        validation_alias=AliasChoices("participant_id", "pid", "author-id"),
        serialization_alias="participant_id",
    )
    velocity: Literal[1] | None = None
    # Public API responses can omit moderation metadata; absence is not approval.
    moderated: ModeratedEnum | None = Field(
        default=None,
        validation_alias=AliasChoices("moderated", "mod"),
    )

    @field_validator("moderated", mode="before")
    @classmethod
    def parse_empty_moderation(cls, value):
        # CSV exports represent unavailable moderation metadata as an empty cell.
        return None if value == "" else value

    active: bool | None = None
    agree_count: NonNegativeInt | None = Field(
        validation_alias=AliasChoices("agree_count", "agrees"),
        default=None,
    )
    disagree_count: NonNegativeInt | None = Field(
        validation_alias=AliasChoices("disagree_count", "disagrees"),
        default=None,
    )
    pass_count: NonNegativeInt | None = None
    count: NonNegativeInt | None = None
    conversation_id: str | None = None
    datetime: str | None = Field(default=None, exclude=True)
