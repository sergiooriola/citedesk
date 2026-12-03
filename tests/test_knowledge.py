from datetime import date
from pathlib import Path

import pytest

from citedesk import Entry, Knowledge, KnowledgeError


def test_entries_keep_their_order_and_can_be_looked_up(knowledge: Knowledge) -> None:
    assert [entry.id for entry in knowledge] == ["DAY-01", "DAY-02", "OFFICE-01"]
    assert len(knowledge) == 3
    assert "DAY-02" in knowledge
    assert "DAY-99" not in knowledge


def test_knowledge_without_entries_is_refused() -> None:
    with pytest.raises(KnowledgeError, match="no entries"):
        Knowledge([])


def test_repeated_identifiers_are_refused_and_named() -> None:
    entry = Entry(id="DAY-01", question="What are the hours?", answer="From 8:45.")
    with pytest.raises(KnowledgeError, match="DAY-01"):
        Knowledge([entry, entry])


def test_a_file_is_read_ignoring_blank_lines_and_extra_fields(tmp_path: Path) -> None:
    path = tmp_path / "knowledge.jsonl"
    path.write_text(
        '{"id": "A-1", "question": "Q1?", "answer": " A1. ", "status": "approved"}\n'
        "\n"
        '{"id": "A-2", "question": "Q2?", "answer": "A2."}\n',
        encoding="utf-8",
    )

    knowledge = Knowledge.from_jsonl(path)

    assert [(entry.id, entry.answer) for entry in knowledge] == [("A-1", "A1."), ("A-2", "A2.")]


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        '{"id": "A-1", "question": "Q1?"}',
        '{"id": "A-1", "question": "Q1?", "answer": "   "}',
        '{"id": "A-1", "question": "Q1?", "answer": "A1.", "expires": "2027-02-30"}',
        '{"id": "A-1", "question": "Q1?", "answer": "A1.", "expires": "28/01/2027"}',
        '{"id": "A-1", "question": "Q1?", "answer": "A1.", "expires": "20270128"}',
        '{"id": "A-1", "question": "Q1?", "answer": "A1.", "expires": 20270128}',
        '{"id": "A-1", "question": "Q1?", "answer": "A1.", "expires": "2027-01-28T00:00:00"}',
    ],
)
def test_a_line_that_is_not_an_entry_is_reported_by_its_number(tmp_path: Path, line: str) -> None:
    path = tmp_path / "knowledge.jsonl"
    path.write_text(f'{{"id": "A-0", "question": "Q0?", "answer": "A0."}}\n{line}\n', "utf-8")

    with pytest.raises(KnowledgeError, match="line 2"):
        Knowledge.from_jsonl(path)


def test_an_entry_may_say_the_last_day_it_is_in_force(tmp_path: Path) -> None:
    path = tmp_path / "knowledge.jsonl"
    path.write_text(
        '{"id": "FAIR-01", "question": "When is the fair?", "answer": "On 28 January.", '
        '"expires": "2027-01-28"}\n'
        '{"id": "DAY-01", "question": "What are the hours?", "answer": "From 8:45."}\n',
        encoding="utf-8",
    )

    knowledge = Knowledge.from_jsonl(path)

    assert [entry.expires for entry in knowledge] == [date(2027, 1, 28), None]


def test_an_entry_is_in_force_until_the_end_of_its_last_day(knowledge: Knowledge) -> None:
    fair = Entry(id="FAIR-01", question="When?", answer="On 28 January.", expires=date(2027, 1, 28))
    entries = Knowledge([fair, *knowledge])

    on_the_day = entries.on(date(2027, 1, 28))
    the_day_after = entries.on(date(2027, 1, 29))

    assert [entry.id for entry in on_the_day] == ["FAIR-01", "DAY-01", "DAY-02", "OFFICE-01"]
    assert [entry.id for entry in the_day_after] == ["DAY-01", "DAY-02", "OFFICE-01"]


def test_knowledge_whose_every_entry_has_expired_is_refused() -> None:
    entry = Entry(
        id="FAIR-01", question="When?", answer="On 28 January.", expires=date(2027, 1, 28)
    )

    with pytest.raises(KnowledgeError, match="no entries"):
        Knowledge([entry]).on(date(2027, 1, 29))


@pytest.mark.parametrize("expires", ["2027-01-28", date(2027, 1, 28)])
def test_an_expiry_day_is_taken_as_text_or_as_a_date(expires: object) -> None:
    entry = Entry.model_validate(
        {"id": "A-1", "question": "Q?", "answer": "A.", "expires": expires}
    )

    assert entry.expires == date(2027, 1, 28)
    assert Entry.model_validate(entry.model_dump(mode="json")) == entry


@pytest.mark.parametrize("expires", [0, 20270128, "20270128", "2027-01-28T00:00:00", "2027-02-30"])
def test_an_expiry_that_is_not_a_day_as_written_is_refused(expires: object) -> None:
    with pytest.raises(ValueError, match="expires"):
        Entry.model_validate({"id": "A-1", "question": "Q?", "answer": "A.", "expires": expires})
