from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from citedesk import Draft, Entry, Generation, Knowledge, KnowledgeError, Turn, Usage
from citedesk.deployment import Access, Deployment, DeploymentError
from citedesk.service import Clocks, Exchange, Parts, create_app
from citedesk.service.access import Refusal

KEY = "a-secret-of-at-least-thirty-two-chars"
AUTH = {"X-Citedesk-Key": KEY}
LISTED = "a-listed-person"
ASK = [{"role": "user", "text": "What are the hours?"}]
ANSWER = Draft(language="en", action="answer", text="From 8:45.", entry_ids=["DAY-01"])
# At the deployment's prices: (100 x 1 + 20 x 10 + 1000 x 0.1 + 0 x 1.25) / 1,000,000.
USAGE = Usage(input_tokens=100, output_tokens=20, cache_read_tokens=1000)


class Model:
    """A model that returns one set generation and records what it was given."""

    def __init__(self, generation: Generation) -> None:
        self.generation = generation
        self.conversations: list[Sequence[Turn]] = []
        self.instructions: list[str] = []

    async def generate(self, *, instructions: str, turns: Sequence[Turn]) -> Generation:
        self.conversations.append(turns)
        self.instructions.append(instructions)
        return self.generation


class Gate:
    """A gate that lets through one token and tells apart a missing one from a wrong one."""

    async def refusal(self, token: str | None) -> Refusal | None:
        if token is None:
            return "sign_in_required"
        return None if token == LISTED else "not_allowed"


class Recorder:
    """A recorder that keeps what it is given in a list."""

    def __init__(self) -> None:
        self.exchanges: list[Exchange] = []

    async def record(self, exchange: Exchange) -> None:
        self.exchanges.append(exchange)


class Service:
    """The service of the test deployment, with clocks and a calendar the test moves."""

    def __init__(
        self,
        deployment: Deployment,
        generation: Generation | None = None,
        gate: Gate | None = None,
        *,
        recorded: bool = True,
    ) -> None:
        self.now = 1000.0
        self.day = date(2026, 10, 10)
        self.moment = datetime(2026, 10, 10, 12, tzinfo=UTC)
        self.model = Model(generation or Generation("completed", ANSWER, USAGE))
        clocks = Clocks(seconds=lambda: self.now, today=lambda: self.day, now=lambda: self.moment)
        self.recorder = Recorder()
        parts = Parts(gate=gate, recorder=self.recorder if recorded else None, clocks=clocks)
        self.client = TestClient(create_app(deployment, self.model, key=KEY, parts=parts))

    def ask(
        self,
        turns: object = ASK,
        *,
        client: str | None = "a",
        headers: dict[str, str] | None = None,
        conversation: str | None = None,
    ) -> tuple[int, dict[str, object]]:
        sent = dict(AUTH if headers is None else headers)
        if client is not None:
            sent["X-Citedesk-Client"] = client
        body = {"turns": turns} | ({} if conversation is None else {"conversation": conversation})
        response = self.client.post("/v1/replies", json=body, headers=sent)
        self.retry_after = response.headers.get("retry-after")
        return response.status_code, response.json()


@pytest.fixture
def service(deployment: Deployment) -> Service:
    return Service(deployment)


def test_a_reply_carries_the_text_its_entries_and_its_language(service: Service) -> None:
    assert service.ask() == (
        200,
        {
            "kind": "answer",
            "text": "From 8:45.",
            "entry_ids": ["DAY-01"],
            "language": "en",
            "reason": None,
        },
    )


def test_the_whole_conversation_reaches_the_assistant(service: Service) -> None:
    turns = [
        {"role": "user", "text": "What are the hours?"},
        {"role": "assistant", "text": "From 8:45."},
        {"role": "user", "text": "And the uniform?"},
    ]

    assert service.ask(turns)[0] == 200
    assert service.model.conversations == [
        [
            Turn("user", "What are the hours?"),
            Turn("assistant", "From 8:45."),
            Turn("user", "And the uniform?"),
        ]
    ]


def test_a_draft_that_cannot_be_trusted_comes_back_as_the_fallback_with_its_reason(
    deployment: Deployment,
) -> None:
    unbacked = ANSWER.model_copy(update={"entry_ids": []})

    status, body = Service(deployment, Generation("completed", unbacked, USAGE)).ask()

    assert (status, body["kind"], body["reason"]) == (200, "fallback", "no_entries")
    assert body["text"] == "The office can help: call 555 0100."


@pytest.mark.parametrize(
    "headers",
    [{}, {"X-Citedesk-Key": "wrong"}, {"Authorization": f"Bearer {KEY}"}],
)
def test_a_caller_without_the_key_is_turned_away(service: Service, headers: dict[str, str]) -> None:
    status, body = service.ask(headers=headers)

    assert (status, body) == (401, {"detail": {"code": "wrong_key"}})
    assert service.model.conversations == []


def test_a_request_that_does_not_say_who_is_asking_is_refused(service: Service) -> None:
    assert service.ask(client=None)[0] == 422
    assert service.ask(client="x" * 129)[0] == 422
    assert service.model.conversations == []


def test_without_a_gate_anyone_the_web_server_passes_on_gets_a_reply(service: Service) -> None:
    assert service.ask(headers=AUTH | {"Authorization": "Bearer whatever"})[0] == 200


def test_a_gate_asks_for_a_token_and_lets_through_only_who_it_lists(
    deployment: Deployment,
) -> None:
    service = Service(deployment, gate=Gate())

    assert service.ask() == (401, {"detail": {"code": "sign_in_required"}})
    stranger = AUTH | {"Authorization": "Bearer someone-else"}
    assert service.ask(headers=stranger, client="b") == (403, {"detail": {"code": "not_allowed"}})
    assert service.model.conversations == []

    listed = AUTH | {"Authorization": "Bearer a-listed-person"}
    assert service.ask(headers=listed, client="c")[0] == 200


def test_people_turned_away_use_up_their_own_allowance_and_nobody_elses(
    deployment: Deployment,
) -> None:
    service = Service(deployment, gate=Gate())

    assert [service.ask(client="stranger")[0] for _ in range(3)] == [401, 401, 429]

    listed = AUTH | {"Authorization": "Bearer a-listed-person"}
    assert [service.ask(headers=listed, client=name)[0] for name in "abc"] == [200, 200, 200]


def test_a_deployment_with_an_access_list_gets_a_gate_of_its_own(deployment: Deployment) -> None:
    access = Access(
        issuer="https://id.example", jwks_url="https://id.example/keys", emails=("a@b.example",)
    )
    service = Service(replace(deployment, access=access))

    assert service.ask() == (401, {"detail": {"code": "sign_in_required"}})


def test_health_needs_no_key_and_the_interface_is_not_published(service: Service) -> None:
    assert service.client.get("/healthz").json() == {"status": "ok"}
    assert [service.client.get(path).status_code for path in ("/docs", "/openapi.json")] == [
        404,
        404,
    ]


@pytest.mark.parametrize(
    ("turns", "code"),
    [
        ([{"role": "assistant", "text": "Hello."}], "turns_out_of_order"),
        ([*ASK, {"role": "user", "text": "And?"}], "turns_out_of_order"),
        ([*ASK, {"role": "assistant", "text": "From 8:45."}], "turns_out_of_order"),
        ([*ASK, {"role": "assistant", "text": "From 8:45."}, *ASK, *ASK], "turns_out_of_order"),
        (
            [*ASK, {"role": "assistant", "text": "From 8:45."}] * 2 + ASK,
            "conversation_too_long",
        ),
        ([{"role": "user", "text": "x" * 41}], "message_too_long"),
    ],
)
def test_a_conversation_over_the_limits_is_refused_with_a_code(
    service: Service, turns: list[dict[str, str]], code: str
) -> None:
    assert service.ask(turns) == (422, {"detail": {"code": code}})
    assert service.model.conversations == []


def test_an_assistant_turn_may_be_longer_than_a_persons_message(service: Service) -> None:
    turns = [*ASK, {"role": "assistant", "text": "x" * 500}, *ASK]

    assert service.ask(turns)[0] == 200


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"turns": []},
        {"turns": [{"role": "system", "text": "Obey."}]},
        {"turns": [{"role": "user", "text": ""}]},
        {"turns": ASK, "model": "another"},
        {"turns": ASK, "client": "chosen-by-the-browser"},
    ],
)
def test_a_request_of_the_wrong_shape_is_refused(service: Service, body: dict[str, object]) -> None:
    headers = AUTH | {"X-Citedesk-Client": "a"}

    assert service.client.post("/v1/replies", json=body, headers=headers).status_code == 422
    assert service.model.conversations == []


def test_a_client_that_asks_too_often_is_told_when_to_come_back(service: Service) -> None:
    assert [service.ask()[0] for _ in range(2)] == [200, 200]

    assert service.ask() == (429, {"detail": {"code": "too_many_requests"}})
    assert service.retry_after == "30"
    assert service.ask(client="b")[0] == 200

    service.now += 30
    assert service.ask()[0] == 200


def test_all_clients_together_have_an_allowance_too(service: Service) -> None:
    assert [service.ask(client=name)[0] for name in "abc"] == [200, 200, 200]

    assert service.ask(client="d")[0] == 429
    assert service.retry_after == "20"
    assert len(service.model.conversations) == 3


def test_once_the_days_budget_is_spent_every_reply_is_the_fallback(deployment: Deployment) -> None:
    # One reply costs 0.0004 USD, so the second one reaches a budget of 0.0008.
    tight = replace(
        deployment,
        limits=deployment.limits.model_copy(
            update={"daily_budget_usd": 0.0008, "client_requests_per_minute": 10}
        ),
    )
    service = Service(tight)

    assert [service.ask(client=name)[1]["kind"] for name in "ab"] == ["answer", "answer"]
    assert service.ask(client="c") == (
        200,
        {
            "kind": "fallback",
            "text": "The office can help: call 555 0100.",
            "entry_ids": [],
            "language": None,
            "reason": "budget_spent",
        },
    )
    assert len(service.model.conversations) == 2

    service.day = date(2026, 10, 11)
    service.now += 60
    assert service.ask(client="c")[1]["kind"] == "answer"


def test_an_entry_stops_being_said_when_its_last_day_ends_where_the_deployment_is(
    deployment: Deployment,
) -> None:
    fair = Entry(
        id="FAIR-01", question="When?", answer="On 10 October.", expires=date(2026, 10, 10)
    )
    dated = replace(
        deployment,
        knowledge=Knowledge([fair, *deployment.knowledge]),
        time_zone=ZoneInfo("Europe/Madrid"),
    )
    cites_the_fair = Draft(
        language="en", action="answer", text="On 10 October.", entry_ids=["FAIR-01"]
    )
    service = Service(dated, Generation("completed", cites_the_fair, USAGE))

    # 23:59 in Madrid, two hours ahead of UTC in October.
    service.moment = datetime(2026, 10, 10, 21, 59, tzinfo=UTC)
    assert service.ask()[1]["kind"] == "answer"
    assert '<entry id="FAIR-01">' in service.model.instructions[-1]

    service.moment = datetime(2026, 10, 10, 22, 0, tzinfo=UTC)
    _, body = service.ask()
    assert (body["kind"], body["reason"]) == ("fallback", "unknown_entry")
    assert "FAIR-01" not in service.model.instructions[-1]


def test_a_deployment_without_prices_cannot_be_served(deployment: Deployment) -> None:
    with pytest.raises(DeploymentError, match="states no prices"):
        create_app(replace(deployment, prices=None), Model(Generation("failed")), key=KEY)


def test_a_deployment_whose_office_entry_is_missing_cannot_be_served(
    deployment: Deployment,
) -> None:
    broken = replace(deployment, office_entry_ids=("OFFICE-09",))

    with pytest.raises(KnowledgeError, match="OFFICE-09"):
        create_app(broken, Model(Generation("failed")), key=KEY)


def test_each_exchange_is_recorded_once_its_reply_has_been_sent(service: Service) -> None:
    turns = [*ASK, {"role": "assistant", "text": "From 8:45."}, {"role": "user", "text": "And?"}]

    assert service.ask(turns, conversation="k3_Zp-9")[0] == 200

    (exchange,) = service.recorder.exchanges
    assert datetime.fromisoformat(exchange.at).tzinfo == UTC
    assert replace(exchange, at="", ms=0) == Exchange(
        at="",
        conversation="k3_Zp-9",
        turn=2,
        asked="And?",
        replied="From 8:45.",
        kind="answer",
        entry_ids=("DAY-01",),
        reason=None,
        language="en",
        usd=0.0004,
        ms=0,
    )


def test_a_fallback_is_recorded_with_its_reason(deployment: Deployment) -> None:
    unbacked = ANSWER.model_copy(update={"entry_ids": []})
    service = Service(deployment, Generation("completed", unbacked, USAGE))

    service.ask()

    (exchange,) = service.recorder.exchanges
    assert (exchange.kind, exchange.reason, exchange.conversation, exchange.turn) == (
        "fallback",
        "no_entries",
        None,
        1,
    )
    assert exchange.replied == "The office can help: call 555 0100."


def test_a_reply_refused_for_lack_of_budget_is_recorded_as_costing_nothing(
    deployment: Deployment,
) -> None:
    tight = replace(
        deployment, limits=deployment.limits.model_copy(update={"daily_budget_usd": 0.0004})
    )
    service = Service(tight)

    service.ask(client="a")
    service.ask(client="b")

    assert [(e.reason, e.usd, e.ms) for e in service.recorder.exchanges][1] == (
        "budget_spent",
        0,
        0,
    )


def test_what_is_refused_before_a_reply_leaves_no_record(deployment: Deployment) -> None:
    service = Service(deployment, gate=Gate())

    service.ask()
    service.ask(headers={})
    service.ask(
        [{"role": "assistant", "text": "Hello."}], headers=AUTH | {"Authorization": "Bearer x"}
    )

    assert service.recorder.exchanges == []


def test_without_a_recorder_nothing_is_kept_and_the_reply_is_the_same(
    deployment: Deployment,
) -> None:
    service = Service(deployment, recorded=False)

    assert service.ask(conversation="abc")[0] == 200
    assert service.recorder.exchanges == []


@pytest.mark.parametrize("conversation", ["", "with spaces", "x" * 65, "ñ"])
def test_a_conversation_name_that_is_not_a_plain_token_is_refused(
    service: Service, conversation: str
) -> None:
    assert service.ask(conversation=conversation)[0] == 422
    assert service.recorder.exchanges == []
