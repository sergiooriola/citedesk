"""One deployment: its entries, how to reach the office and its rules of behaviour."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Annotated, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from citedesk.assistant import Assistant
from citedesk.knowledge import Knowledge
from citedesk.model import Effort, Usage

if TYPE_CHECKING:
    from pathlib import Path

    from citedesk.model import Model


# The fields of a record (citedesk.service.records.Exchange), which a deployment may rename.
RECORD_FIELDS = frozenset(
    {
        "at",
        "conversation",
        "turn",
        "asked",
        "replied",
        "kind",
        "entry_ids",
        "reason",
        "language",
        "usd",
        "ms",
    }
)


class DeploymentError(ValueError):
    """The deployment file cannot be used as it is."""


class Limits(BaseModel):
    """What one deployment's service accepts, so that abuse cannot run up a bill.

    Attributes:
        message_chars: The longest message a person may send.
        turns: The most messages a conversation may have, the assistant's included.
        client_requests_per_minute: How many replies one client may ask for in a minute.
        requests_per_minute: How many replies all clients together may ask for in a minute.
        daily_budget_usd: What the model may cost in one day. Once it is spent, every
            reply is the fallback until the next day.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_chars: int = Field(default=600, gt=0)
    turns: int = Field(default=20, gt=0)
    client_requests_per_minute: int = Field(default=6, gt=0)
    requests_per_minute: int = Field(default=60, gt=0)
    daily_budget_usd: float = Field(default=1.0, gt=0)


class Prices(BaseModel):
    """What the deployment's model costs, in US dollars per million tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_read: float = Field(ge=0)
    cache_write: float = Field(ge=0)

    def cost(self, usage: Usage) -> float:
        """Work out what one model call cost, in US dollars."""
        return (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + usage.cache_read_tokens * self.cache_read
            + usage.cache_write_tokens * self.cache_write
        ) / 1_000_000


class Access(BaseModel):
    """Who may use the deployment's service, when it is not open to everyone.

    Attributes:
        issuer: The identity provider the people sign in with, as it names itself in the
            `iss` claim of its tokens.
        jwks_url: Where the provider publishes the public keys its tokens are signed with.
        audience: The `aud` claim a token has to carry. Not checked when absent.
        emails: The people let through, by the `email` claim of their token. Only for a
            provider that puts an address there once its owner has confirmed it.
        subjects: The people let through, by the `sub` claim of their token: the
            provider's own identifier of the person, which never changes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    issuer: str = Field(min_length=1)
    jwks_url: str = Field(pattern=r"^https://")
    audience: str | None = Field(default=None, min_length=1)
    emails: tuple[Annotated[str, Field(min_length=3)], ...] = ()
    subjects: tuple[Annotated[str, Field(min_length=1)], ...] = ()

    @model_validator(mode="after")
    def _someone_is_listed(self) -> Self:
        if not self.emails and not self.subjects:
            message = "An access list with nobody on it lets nobody through."
            raise ValueError(message)
        return self


class Records(BaseModel):
    """Where each exchange is sent to be kept, as a JSON object in a POST request.

    Attributes:
        url: The address that takes the records.
        headers: Headers sent with every record that are no secret, such as a public key
            the receiver asks for.
        key_header: The header that carries the receiver's secret. The secret itself is not
            in this file: the service reads it from its environment.
        fields: Other names for the fields of a record, when the receiver has its own:
            `{"asked": "question"}` sends the person's message as `question`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    url: str = Field(pattern=r"^https://")
    headers: dict[str, str] = {}
    key_header: str | None = Field(default=None, min_length=1)
    fields: dict[str, Annotated[str, Field(min_length=1)]] = {}

    @model_validator(mode="after")
    def _only_known_fields_are_renamed(self) -> Self:
        unknown = sorted(set(self.fields) - RECORD_FIELDS)
        if unknown:
            message = f"A record has no field called {', '.join(unknown)}."
            raise ValueError(message)
        return self


class _File(BaseModel):
    """The deployment file as it is written."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    knowledge: str = Field(min_length=1)
    office_entry_ids: tuple[str, ...] = Field(min_length=1)
    fallback: str = Field(min_length=1)
    rules: tuple[str, ...] = ()
    model: str = Field(default="claude-haiku-5-5", min_length=1)
    effort: Effort = "low"
    limits: Limits = Limits()
    prices: Prices | None = None
    access: Access | None = None
    records: Records | None = None
    time_zone: ZoneInfo | None = None


@dataclass(frozen=True)
class Deployment:
    """What makes an assistant the assistant of one organisation.

    The exam and the service read the same file, so what is examined is what is served.
    `time_zone` is where the organisation's days are counted, so that an entry expires at
    the end of its last day there; a deployment with an entry that expires needs one.
    """

    knowledge: Knowledge
    office_entry_ids: tuple[str, ...]
    fallback: str
    rules: tuple[str, ...] = ()
    model: str = "claude-haiku-5-5"
    effort: Effort = "low"
    limits: Limits = field(default_factory=Limits)
    prices: Prices | None = None
    access: Access | None = None
    records: Records | None = None
    time_zone: ZoneInfo | None = None

    def __post_init__(self) -> None:
        """Refuse expiring entries that the deployment could not keep to.

        Raises:
            DeploymentError: If an entry expires and there is no time zone to count its
                days in, or an office entry expires: every hand-off cites one.
        """
        expiring = [entry.id for entry in self.knowledge if entry.expires is not None]
        if expiring and self.time_zone is None:
            message = (
                f"Entries {', '.join(expiring)} expire, so the deployment needs a time_zone "
                "to count their days in, such as Europe/Madrid."
            )
            raise DeploymentError(message)
        office = [entry_id for entry_id in self.office_entry_ids if entry_id in expiring]
        if office:
            message = (
                f"Office entries cannot expire: every hand-off cites one ({', '.join(office)})."
            )
            raise DeploymentError(message)

    @classmethod
    def from_file(cls, path: Path) -> Deployment:
        """Read a deployment from a JSON file.

        The file has `knowledge` (the path of the entries file, relative to this one),
        `office_entry_ids`, `fallback` and, optionally, `rules`, `model`, `effort`, `limits`,
        `prices`, `access`, `records` and `time_zone`, an IANA name such as Europe/Madrid.
        The service needs the prices: without them it cannot keep to a budget. Without
        `access` it replies to whoever reaches it, and without `records` it keeps nothing of
        what is said.

        Raises:
            DeploymentError: If the file is not a valid deployment.
            KnowledgeError: If the entries file cannot be used.
        """
        try:
            file = _File.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as error:
            message = f"{path.name}: not a valid deployment."
            raise DeploymentError(message) from error
        return cls(
            Knowledge.from_jsonl(path.parent / file.knowledge),
            file.office_entry_ids,
            file.fallback,
            file.rules,
            file.model,
            file.effort,
            file.limits,
            file.prices,
            file.access,
            file.records,
            file.time_zone,
        )

    def day(self, at: datetime | None = None) -> date:
        """Say which day it is in the deployment's time zone, or in UTC without one.

        Args:
            at: The moment, with its time zone. Now when absent.

        Raises:
            ValueError: If the moment has no time zone: it would be read in the computer's.
        """
        at = datetime.now(UTC) if at is None else at
        if at.utcoffset() is None:
            message = "A moment without a time zone cannot be placed in a day."
            raise ValueError(message)
        return at.astimezone(self.time_zone or UTC).date()

    def assistant(self, model: Model, *, day: date | None = None) -> Assistant:
        """Build this deployment's assistant on top of a model, with the entries of a day.

        Args:
            model: The model the assistant runs on.
            day: The entries it answers from are those in force on this day: today, in
                the deployment's time zone, when absent.

        Raises:
            KnowledgeError: If an office entry is not in the knowledge.
        """
        return Assistant(
            model=model,
            knowledge=self.knowledge.on(self.day() if day is None else day),
            office_entry_ids=self.office_entry_ids,
            fallback=self.fallback,
            rules=self.rules,
        )
