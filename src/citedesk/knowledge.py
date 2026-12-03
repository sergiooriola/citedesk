"""The reviewed entries an assistant may answer from."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class KnowledgeError(ValueError):
    """The knowledge file cannot be used as it is."""


class Entry(BaseModel):
    """One reviewed question and its answer.

    Attributes:
        id: The identifier the assistant cites the entry by.
        question: The question the entry answers.
        answer: The reviewed answer.
        expires: The last day the entry may be said, for an answer that stops being true,
            such as an event's date. It is counted in the deployment's time zone. None
            when the entry does not expire.
    """

    model_config = ConfigDict(frozen=True, extra="ignore", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    expires: date | None = None

    @field_validator("expires", mode="before")
    @classmethod
    def _a_day_as_written(cls, value: object) -> object:
        """Take a day only as a date or as YYYY-MM-DD text.

        Left to itself, pydantic reads a number, or a string of digits such as 20270306, as
        seconds since 1970: the entry would have expired long ago, and nobody would know.

        Raises:
            ValueError: If the value is anything else, or not a day of the calendar.
        """
        if value is None or (isinstance(value, date) and not isinstance(value, datetime)):
            return value
        if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            return date.fromisoformat(value)
        message = "expires has to be a YYYY-MM-DD day"
        raise ValueError(message)

    def in_force(self, day: date) -> bool:
        """Say whether the entry may still be said on a day: until the end of its last one."""
        return self.expires is None or day <= self.expires


class Knowledge:
    """The entries of one deployment, in the order they were written."""

    def __init__(self, entries: list[Entry]) -> None:
        """Keep the entries, refusing an empty list and repeated identifiers.

        Raises:
            KnowledgeError: If there are no entries or two share an identifier.
        """
        if not entries:
            message = "The knowledge has no entries."
            raise KnowledgeError(message)
        self._entries = {entry.id: entry for entry in entries}
        if len(self._entries) != len(entries):
            counts = Counter(entry.id for entry in entries)
            repeated = sorted(entry_id for entry_id, count in counts.items() if count > 1)
            message = f"Repeated entry identifiers: {', '.join(repeated)}."
            raise KnowledgeError(message)

    @classmethod
    def from_jsonl(cls, path: Path) -> Knowledge:
        """Read entries from a file with one JSON object per line.

        Each object needs `id`, `question` and `answer`, and may have `expires`, a
        YYYY-MM-DD day. Other fields are ignored, so a file exported with review metadata can
        be used as it is.

        Raises:
            KnowledgeError: If a line is not a valid entry, or the entries cannot be used.
        """
        entries: list[Entry] = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                entries.append(Entry.model_validate_json(line))
            except ValidationError as error:
                message = f"{path.name}, line {number}: not a valid entry."
                raise KnowledgeError(message) from error
        return cls(entries)

    def on(self, day: date) -> Knowledge:
        """Keep the entries that may still be said on a day, in the order they were written.

        Raises:
            KnowledgeError: If every entry has expired by then.
        """
        return Knowledge([entry for entry in self if entry.in_force(day)])

    def __contains__(self, entry_id: object) -> bool:
        """Say whether an identifier belongs to an entry."""
        return entry_id in self._entries

    def __iter__(self) -> Iterator[Entry]:
        """Go through the entries in the order they were written."""
        return iter(self._entries.values())

    def __len__(self) -> int:
        """Count the entries."""
        return len(self._entries)
