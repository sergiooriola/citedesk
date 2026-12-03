import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from citedesk import Draft, Generation, KnowledgeError, Turn, Usage
from citedesk.deployment import Access, Deployment, DeploymentError, Limits, Prices, Records

from .conftest import ScriptedModel

ENTRIES = (
    '{"id": "DAY-01", "question": "What are the hours?", "answer": "From 8:45 to 15:30."}\n'
    '{"id": "OFFICE-01", "question": "How do I reach the office?", "answer": "Call 555 0100."}\n'
)
FAIR = (
    '{"id": "FAIR-01", "question": "When is the fair?", "answer": "On 28 January 2027.", '
    '"expires": "2027-01-28"}\n'
)


def write(folder: Path, **changes: object) -> Path:
    (folder / "entries.jsonl").write_text(ENTRIES, encoding="utf-8")
    content = {
        "knowledge": "entries.jsonl",
        "office_entry_ids": ["OFFICE-01"],
        "fallback": "Call 555 0100.",
        "rules": ["Never state a fee."],
    } | changes
    path = folder / "deployment.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def write_with_the_fair(folder: Path, **changes: object) -> Path:
    path = write(folder, **changes)
    (folder / "entries.jsonl").write_text(ENTRIES + FAIR, encoding="utf-8")
    return path


def test_a_file_becomes_a_deployment_with_its_entries(tmp_path: Path) -> None:
    deployment = Deployment.from_file(write(tmp_path))

    assert [entry.id for entry in deployment.knowledge] == ["DAY-01", "OFFICE-01"]
    assert deployment.office_entry_ids == ("OFFICE-01",)
    assert deployment.fallback == "Call 555 0100."
    assert deployment.rules == ("Never state a fee.",)
    assert (deployment.model, deployment.effort) == ("claude-haiku-5-5", "low")


def test_a_deployment_has_limits_by_default_and_no_prices(tmp_path: Path) -> None:
    deployment = Deployment.from_file(write(tmp_path))

    assert deployment.limits == Limits(
        message_chars=600,
        turns=20,
        client_requests_per_minute=6,
        requests_per_minute=60,
        daily_budget_usd=1.0,
    )
    assert deployment.prices is None


def test_a_deployment_can_set_its_limits_and_prices(tmp_path: Path) -> None:
    prices = {"input": 0.1, "output": 0.5, "cache_read": 0.01, "cache_write": 0.125}
    path = write(tmp_path, limits={"daily_budget_usd": 0.5, "turns": 8}, prices=prices)

    deployment = Deployment.from_file(path)

    assert (deployment.limits.daily_budget_usd, deployment.limits.turns) == (0.5, 8)
    assert deployment.limits.message_chars == 600
    assert deployment.prices == Prices(**prices)


def test_a_deployment_is_open_unless_it_lists_who_may_use_it(tmp_path: Path) -> None:
    assert Deployment.from_file(write(tmp_path)).access is None

    access = {
        "issuer": "https://id.example",
        "jwks_url": "https://id.example/keys",
        "emails": ["staff@school.example"],
    }
    deployment = Deployment.from_file(write(tmp_path, access=access))

    assert deployment.access == Access(
        issuer="https://id.example",
        jwks_url="https://id.example/keys",
        emails=("staff@school.example",),
    )


def test_a_deployment_keeps_no_records_unless_it_says_where(tmp_path: Path) -> None:
    assert Deployment.from_file(write(tmp_path)).records is None

    records = {
        "url": "https://records.example/exchanges",
        "headers": {"apikey": "a-public-key"},
        "key_header": "X-Records-Key",
        "fields": {"asked": "question"},
    }
    deployment = Deployment.from_file(write(tmp_path, records=records))

    assert deployment.records == Records.model_validate(records)


def test_prices_turn_usage_into_dollars() -> None:
    prices = Prices(input=0.1, output=0.5, cache_read=0.01, cache_write=0.125)
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=2_000_000,
        cache_read_tokens=10_000_000,
        cache_write_tokens=4_000_000,
    )

    assert prices.cost(usage) == pytest.approx(0.1 + 1.0 + 0.1 + 0.5)


def test_a_deployment_can_set_its_model_and_effort(tmp_path: Path) -> None:
    deployment = Deployment.from_file(write(tmp_path, model="a-model", effort="medium"))

    assert (deployment.model, deployment.effort) == ("a-model", "medium")


def test_the_entries_file_is_found_next_to_the_deployment_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(tmp_path)
    monkeypatch.chdir(tmp_path.parent)

    assert len(Deployment.from_file(path).knowledge) == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"office_entry_ids": []},
        {"fallback": " "},
        {"knowledge": ""},
        {"effort": "extreme"},
        {"limits": {"turns": 0}},
        {"limits": {"daily_budget_usd": -1}},
        {"prices": {"input": 0.1}},
        {"access": {"issuer": "https://id.example", "jwks_url": "https://id.example/keys"}},
        {"access": {"issuer": "x", "jwks_url": "http://id.example/keys", "subjects": ["a"]}},
        {"records": {"url": "http://records.example"}},
        {"records": {"url": "https://records.example", "fields": {"question": "pregunta"}}},
        {"time_zone": "Europe/Nowhere"},
        {"unexpected": True},
    ],
)
def test_a_file_that_is_not_a_deployment_is_refused(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    with pytest.raises(DeploymentError, match=r"deployment\.json: not a valid deployment"):
        Deployment.from_file(write(tmp_path, **changes))


def test_its_assistant_carries_the_rules_the_office_entries_and_the_fallback(
    deployment: Deployment,
) -> None:
    model = ScriptedModel(Generation("failed"))

    reply = asyncio.run(deployment.assistant(model).reply([Turn("user", "Hours?")]))

    assert "- Fees are reserved for the office." in model.instructions
    assert "Office entries: OFFICE-01" in model.instructions
    assert reply.text == "The office can help: call 555 0100."


def test_an_office_entry_missing_from_the_entries_is_refused(tmp_path: Path) -> None:
    deployment = Deployment.from_file(write(tmp_path, office_entry_ids=["OFFICE-09"]))

    with pytest.raises(KnowledgeError, match="OFFICE-09"):
        deployment.assistant(ScriptedModel(Generation("failed")))


def test_a_deployment_may_say_its_time_zone(tmp_path: Path) -> None:
    assert Deployment.from_file(write(tmp_path)).time_zone is None

    deployment = Deployment.from_file(write(tmp_path, time_zone="Europe/Madrid"))

    assert deployment.time_zone == ZoneInfo("Europe/Madrid")


def test_entries_that_expire_need_a_time_zone_to_count_their_days_in(tmp_path: Path) -> None:
    with pytest.raises(
        DeploymentError, match="FAIR-01 expire, so the deployment needs a time_zone"
    ):
        Deployment.from_file(write_with_the_fair(tmp_path))


def test_an_office_entry_cannot_expire(tmp_path: Path) -> None:
    path = write_with_the_fair(tmp_path, office_entry_ids=["FAIR-01"], time_zone="Europe/Madrid")

    with pytest.raises(DeploymentError, match=r"Office entries cannot expire.*FAIR-01"):
        Deployment.from_file(path)


@pytest.mark.parametrize(
    ("time_zone", "at", "day"),
    [
        # Madrid is an hour ahead of UTC in winter and two hours in summer.
        ("Europe/Madrid", datetime(2027, 1, 28, 22, 59, 59, tzinfo=UTC), date(2027, 1, 28)),
        ("Europe/Madrid", datetime(2027, 1, 28, 23, 0, tzinfo=UTC), date(2027, 1, 29)),
        ("Europe/Madrid", datetime(2027, 4, 6, 21, 59, 59, tzinfo=UTC), date(2027, 4, 6)),
        ("Europe/Madrid", datetime(2027, 4, 6, 22, 0, tzinfo=UTC), date(2027, 4, 7)),
        (None, datetime(2027, 1, 28, 23, 30, tzinfo=UTC), date(2027, 1, 28)),
    ],
)
def test_the_day_is_counted_in_the_deployments_time_zone_or_in_utc(
    tmp_path: Path, time_zone: str | None, at: datetime, day: date
) -> None:
    deployment = Deployment.from_file(write(tmp_path, time_zone=time_zone))

    assert deployment.day(at) == day


def test_its_assistant_answers_from_the_entries_in_force_on_the_day(tmp_path: Path) -> None:
    deployment = Deployment.from_file(write_with_the_fair(tmp_path, time_zone="Europe/Madrid"))
    cites_the_fair = Generation(
        "completed",
        Draft(language="en", action="answer", text="On 28 January.", entry_ids=["FAIR-01"]),
    )
    model = ScriptedModel(cites_the_fair)

    on_the_day = asyncio.run(
        deployment.assistant(model, day=date(2027, 1, 28)).reply([Turn("user", "The fair?")])
    )
    assert '<entry id="FAIR-01">' in model.instructions
    assert on_the_day.kind == "answer"

    the_day_after = asyncio.run(
        deployment.assistant(model, day=date(2027, 1, 29)).reply([Turn("user", "The fair?")])
    )
    assert "FAIR-01" not in model.instructions
    assert (the_day_after.kind, the_day_after.rejection) == ("fallback", "unknown_entry")


def test_a_moment_without_a_time_zone_is_refused(deployment: Deployment) -> None:
    with pytest.raises(ValueError, match="without a time zone"):
        deployment.day(datetime(2027, 1, 28, 23, 30))  # noqa: DTZ001 - the naive moment under test
