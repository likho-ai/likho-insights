"""The form, the prompt and the reading of a model's answer: no database or network needed."""

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from likho_insights.__main__ import completed_handler, make_model
from likho_insights.analyser import AnalysisError, build_prompt, interpret
from likho_insights.bus import MAX_DELIVER, Bus, Handler
from likho_insights.choice import ModelChoice
from likho_insights.form import Form, load_form
from likho_insights.model import FakeModel, LocalModel, Model, ModelError, parse_json
from likho_insights.settings import Settings
from tests.conftest import GOOD_ANSWER, make_transcript

FORM = load_form("config/qa.example.json")


class TestForm:
    def test_the_example_form_loads(self) -> None:
        assert FORM.version == "example-1"
        assert len(FORM.checks) == 8 and len(FORM.scores) == 3
        assert FORM.score_max == 20

    def test_keys_must_be_unique_and_well_formed(self, tmp_path: Path) -> None:
        bad = tmp_path / "qa.json"
        bad.write_text(
            json.dumps(
                {"version": "x", "checks": [{"key": "a", "label": "A"}, {"key": "a", "label": "B"}], "scores": []}
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unique"):
            load_form(bad)
        with pytest.raises(ValueError):
            Form.model_validate({"version": "x", "checks": [{"key": "Bad Key", "label": "A"}], "scores": []})


class TestPrompt:
    def test_the_prompt_names_every_check_and_score_and_carries_the_lines(self) -> None:
        prompt = build_prompt(FORM, make_transcript("trn_1", "rec_1"), "English", 24_000)
        for check in FORM.checks:
            assert f'"{check.key}": {check.label}' in prompt.system
        for point in FORM.scores:
            assert f'"{point.key}": {point.label} (0 to {point.max:g})' in prompt.system
        assert "[00:05] aapne Ashwagandha ke liye call kiya tha" in prompt.user
        assert "5 lines" in prompt.user and not prompt.cut
        assert "JSON" in prompt.system

    def test_a_long_transcript_is_cut_with_a_note(self) -> None:
        prompt = build_prompt(FORM, make_transcript("trn_1", "rec_1"), "English", 80)
        assert prompt.cut
        assert "left out for length" in prompt.user and "shortened" in prompt.user
        assert "[00:20]" not in prompt.user


class TestInterpret:
    def test_a_good_answer_is_read_against_the_form(self) -> None:
        read = interpret(GOOD_ANSWER, FORM)
        assert read["sentiment"] == "positive" and read["products"] == ["Ashwagandha"]
        assert [c["key"] for c in read["checks"]] == [c.key for c in FORM.checks]
        assert read["checks"][0] == {
            "key": "greeting",
            "label": FORM.checks[0].label,
            "answer": "yes",
            "evidence": "namaste, Herbal House se bol raha hoon",
        }
        assert read["checks"][2]["answer"] == "na"
        assert read["score_total"] == 16 and read["score_max"] == 20
        assert read["scores"][2] == {
            "key": "resolution",
            "label": FORM.scores[2].label,
            "score": 9,
            "max": 10,
            "reason": "The order was confirmed.",
        }

    def test_what_is_missing_or_out_of_bounds_is_tamed(self) -> None:
        others = [{"key": c.key, "answer": "maybe"} for c in FORM.checks if c.key not in ("greeting", "closing")]
        read = interpret(
            {
                "summary": "  Short.  ",
                "sentiment": "ecstatic",
                "products": "not a list",
                "checks": [{"key": "greeting", "answer": "YES"}, {"key": "unknown", "answer": "yes"}, *others],
                "scores": {
                    "resolution": {"score": 42, "reason": "too much"},
                    "knowledge": "3",
                    "communication": {"score": "-1", "reason": "below"},
                },
            },
            FORM,
        )
        assert read["summary"] == "Short." and read["sentiment"] == "neutral" and read["products"] == []
        by_key = {c["key"]: c for c in read["checks"]}
        assert by_key["greeting"]["answer"] == "yes" and by_key["closing"]["answer"] == "na"
        assert by_key["polite"]["answer"] == "na"  # not one of yes, no, na
        assert "unknown" not in by_key
        scores = {s["key"]: s for s in read["scores"]}
        assert scores["resolution"]["score"] == 10  # clamped to the maximum
        assert scores["knowledge"]["score"] == 3
        assert scores["communication"]["score"] == 0  # clamped to 0
        assert read["score_total"] == 13

    @pytest.mark.parametrize("bad", ["nan", "NaN", float("nan"), "inf", float("-inf"), "abc", None])
    def test_a_score_that_is_not_a_finite_number_is_missing(self, bad: object) -> None:
        answer = {**GOOD_ANSWER, "scores": {**GOOD_ANSWER["scores"], "knowledge": {"score": bad, "reason": "?"}}}
        with pytest.raises(ModelError) as error:
            interpret(answer, FORM)
        assert error.value.code == "bad_answer" and error.value.retryable

    def test_a_missing_score_is_a_bad_answer_worth_another_try(self, caplog: pytest.LogCaptureFixture) -> None:
        scores = {k: v for k, v in GOOD_ANSWER["scores"].items() if k != "communication"}
        with caplog.at_level("WARNING"), pytest.raises(ModelError) as error:
            interpret({**GOOD_ANSWER, "scores": scores}, FORM)
        assert error.value.code == "bad_answer" and error.value.retryable
        assert "communication" in error.value.message and "communication" in caplog.text

    def test_up_to_two_checks_off_are_read_more_are_a_bad_answer(self, caplog: pytest.LogCaptureFixture) -> None:
        checks = dict(GOOD_ANSWER["checks"])
        del checks["greeting"]
        checks["made_up"] = {"answer": "yes", "evidence": ""}
        read = interpret({**GOOD_ANSWER, "checks": checks}, FORM)  # one missing, one unknown: two off
        assert {c["key"]: c["answer"] for c in read["checks"]}["greeting"] == "na"

        del checks["closing"]  # three off
        with caplog.at_level("WARNING"), pytest.raises(ModelError) as error:
            interpret({**GOOD_ANSWER, "checks": checks}, FORM)
        assert error.value.code == "bad_answer" and error.value.retryable
        assert "made_up" in caplog.text and "greeting" in caplog.text and "closing" in caplog.text

    def test_no_checks_at_all_is_a_bad_answer(self) -> None:
        with pytest.raises(ModelError) as error:
            interpret({**GOOD_ANSWER, "checks": {}}, FORM)
        assert error.value.retryable

    def test_no_summary_is_a_bad_answer(self) -> None:
        with pytest.raises(ModelError) as error:
            interpret({"sentiment": "positive"}, FORM)
        assert error.value.code == "bad_answer"


class TestParseJson:
    def test_json_with_or_without_a_fence_or_chatter(self) -> None:
        assert parse_json('{"a": 1}') == {"a": 1}
        assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
        assert parse_json('Here you go:\n{"a": {"b": 2}}\nThanks.') == {"a": {"b": 2}}

    def test_not_json_is_a_bad_answer(self) -> None:
        for text in ("no json here", "[1, 2]", "{broken"):
            with pytest.raises(ModelError) as error:
                parse_json(text)
            assert error.value.code == "bad_answer" and not error.value.retryable


class _FakeServer(BaseHTTPRequestHandler):
    """An OpenAI-compatible /chat/completions that answers what the test sets on the class."""

    status = 200
    reply: ClassVar[dict[str, object]] = {}
    seen: ClassVar[list[dict[str, object]]] = []

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        type(self).seen.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "body": json.loads(self.rfile.read(length))}
        )
        payload = json.dumps(self.reply).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def local_server() -> Iterator[str]:
    _FakeServer.status, _FakeServer.reply, _FakeServer.seen = 200, {}, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1/"
    server.shutdown()


class TestLocalModel:
    async def test_asks_for_json_and_reads_the_answer(self, local_server: str) -> None:
        _FakeServer.reply = {
            "choices": [{"message": {"content": '```json\n{"summary": "ok"}\n```'}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        }
        model = LocalModel(local_server, "qwen2.5:7b-instruct", 5, api_key="k")
        answer = await model.ask("system", "user", 500)
        assert model.name == "local/qwen2.5:7b-instruct"
        assert answer.data == {"summary": "ok"} and (answer.input_tokens, answer.output_tokens) == (120, 30)
        seen = _FakeServer.seen[0]
        assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer k"
        body = seen["body"]
        assert isinstance(body, dict)
        assert body["max_tokens"] == 500 and body["response_format"] == {"type": "json_object"}
        assert [m["role"] for m in body["messages"]] == ["system", "user"]

    async def test_a_server_error_is_retryable_a_client_error_is_not(self, local_server: str) -> None:
        model = LocalModel(local_server, "m", 5)
        for status, retryable in ((503, True), (429, True), (400, False)):
            _FakeServer.status = status
            with pytest.raises(ModelError) as error:
                await model.ask("s", "u", 10)
            assert error.value.code == "model_error" and error.value.retryable is retryable

    async def test_no_server_is_retryable(self) -> None:
        with pytest.raises(ModelError) as error:
            await LocalModel("http://127.0.0.1:9/v1", "m", 2).ask("s", "u", 10)
        assert error.value.retryable

    async def test_no_message_is_a_bad_answer(self, local_server: str) -> None:
        _FakeServer.reply = {"choices": []}
        with pytest.raises(ModelError) as error:
            await LocalModel(local_server, "m", 5).ask("s", "u", 10)
        assert error.value.code == "bad_answer"


class TestConcurrency:
    async def test_one_local_answer_at_a_time_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model = LocalModel("http://127.0.0.1:9/v1", "m", 5)
        busy = 0
        most = 0

        def post(body: dict[str, object]) -> dict[str, object]:
            nonlocal busy, most
            busy += 1
            most = max(most, busy)
            time.sleep(0.05)
            busy -= 1
            return {"choices": [{"message": {"content": '{"summary": "ok"}'}}]}

        monkeypatch.setattr(model, "_post", post)
        await asyncio.gather(*(model.ask("s", "u", 10) for _ in range(4)))
        assert most == 1

    async def test_the_limit_is_a_setting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model = make_model(Settings(model_provider="local", local_model_url="http://x/v1", model_max_concurrent=3))
        assert isinstance(model, LocalModel) and model._slots._value == 3
        default = make_model(Settings(model_provider="local", local_model_url="http://x/v1", model_max_concurrent=0))
        assert isinstance(default, LocalModel) and default._slots._value == 1


@dataclass
class _Metadata:
    num_delivered: int


@dataclass
class _Message:
    data: bytes
    metadata: _Metadata
    done: list[str] = field(default_factory=list)

    async def ack(self) -> None:
        self.done.append("ack")

    async def nak(self, delay: float = 0) -> None:
        self.done.append("nak")

    async def term(self) -> None:
        self.done.append("term")

    async def in_progress(self) -> None:
        self.done.append("in_progress")


class _Subscription:
    def __init__(self, messages: list[_Message], stop: asyncio.Event) -> None:
        self._messages = messages
        self._stop = stop

    async def fetch(self, batch: int, **kwargs: float) -> list[_Message]:
        if not self._messages:
            self._stop.set()
            raise TimeoutError
        return [self._messages.pop(0)]


class _JetStream:
    def __init__(self, subscription: _Subscription) -> None:
        self.subscription = subscription
        self.published: list[bytes] = []

    async def pull_subscribe(self, *args: object, **kwargs: object) -> _Subscription:
        return self.subscription

    async def publish(self, subject: str, payload: bytes, **kwargs: object) -> None:
        self.published.append(payload)


def _bus_with(messages: list[_Message], stop: asyncio.Event) -> Bus:
    bus = Bus("nats://unused")
    bus._js = _JetStream(_Subscription(messages, stop))
    return bus


def _message(delivered: int) -> _Message:
    event = {"id": "evt_1", "data": {"transcript_id": "trn_1", "recording_id": "rec_1", "workspace_id": "wsp_1"}}
    return _Message(json.dumps(event).encode(), _Metadata(delivered))


class TestBus:
    async def test_nan_is_never_published(self) -> None:
        bus = _bus_with([], asyncio.Event())
        with pytest.raises(ValueError):
            await bus.publish("s", {"id": "evt_1", "type": "t", "data": {"score_total": float("nan")}})
        assert bus._js.published == []

    async def test_the_handler_is_told_the_attempt_and_a_failure_is_naked_then_termed(self) -> None:
        stop = asyncio.Event()
        early, final, fine = _message(2), _message(MAX_DELIVER), _message(1)
        seen: list[tuple[int, bool]] = []

        async def handle(event: dict[str, object], attempt: int, last: bool) -> None:
            seen.append((attempt, last))
            if len(seen) < 3:
                raise RuntimeError("down")

        await _bus_with([early, final, fine], stop).take("s", "d", "new", handle, stop)
        assert seen == [(2, False), (MAX_DELIVER, True), (1, False)]
        assert early.done == ["nak"] and final.done == ["term"] and fine.done == ["ack"]

    async def test_a_slow_handler_keeps_the_message_in_progress(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("likho_insights.bus.ACK_WAIT_SECONDS", 0.06)
        stop = asyncio.Event()
        slow = _message(1)

        async def handle(event: dict[str, object], attempt: int, last: bool) -> None:
            await asyncio.sleep(0.1)

        await _bus_with([slow], stop).take("s", "d", "new", handle, stop)
        assert slow.done[-1] == "ack" and "in_progress" in slow.done


@dataclass
class _Analyser:
    error: Exception | None = None
    reported: list[tuple[str, int]] = field(default_factory=list)

    async def analyse(self, transcript_id: str, workspace_id: str) -> None:
        if self.error is not None:
            raise self.error

    async def report_failure(
        self, transcript_id: str, recording_id: str, workspace_id: str, error: AnalysisError, attempt: int
    ) -> None:
        self.reported.append((error.code, attempt))


class _Counter:
    def add(self, *args: object) -> None:
        pass


class TestCompletedHandler:
    EVENT: ClassVar[dict[str, object]] = json.loads(_message(1).data)

    def _handler(self, analyser: _Analyser) -> Handler:
        metrics = type("M", (), {"events_handled": _Counter()})()
        return completed_handler(analyser, metrics)  # type: ignore[arg-type]

    async def test_a_retryable_failure_goes_back_until_the_last_delivery(self) -> None:
        analyser = _Analyser(AnalysisError("model_error", "down", retryable=True))
        handle = self._handler(analyser)
        with pytest.raises(AnalysisError):
            await handle(self.EVENT, 1, False)
        assert analyser.reported == []
        with pytest.raises(AnalysisError):
            await handle(self.EVENT, 5, True)
        assert analyser.reported == [("model_error", 5)]

    async def test_any_failure_on_the_last_delivery_is_reported(self) -> None:
        analyser = _Analyser(RuntimeError("mongo is gone"))
        with pytest.raises(RuntimeError):
            await self._handler(analyser)(self.EVENT, 5, True)
        assert analyser.reported == [("internal", 5)]

    async def test_a_final_failure_is_reported_at_once_with_its_attempt(self) -> None:
        analyser = _Analyser(AnalysisError("transcript_not_found", "gone"))
        await self._handler(analyser)(self.EVENT, 2, False)
        assert analyser.reported == [("transcript_not_found", 2)]


class TestMakeModel:
    def test_anthropic_first_then_local_then_none(self) -> None:
        both = Settings(anthropic_api_key="key", local_model_url="http://x/v1")
        assert make_model(both).name.startswith("anthropic/")  # type: ignore[union-attr]
        assert make_model(Settings(anthropic_api_key="", local_model_url="http://x/v1")).name.startswith("local/")  # type: ignore[union-attr]
        assert make_model(Settings(anthropic_api_key="", local_model_url="")) is None

    def test_the_provider_can_be_forced(self) -> None:
        local = Settings(model_provider="local", anthropic_api_key="key", local_model_url="http://x/v1")
        assert make_model(local).name.startswith("local/")  # type: ignore[union-attr]
        assert (
            make_model(Settings(model_provider="anthropic", anthropic_api_key="", local_model_url="http://x/v1"))
            is None
        )
        with pytest.raises(ValueError, match="MODEL_PROVIDER"):
            make_model(Settings(model_provider="gemini"))

    def test_openai_only_when_asked_for_by_name(self) -> None:
        keyed = {"openai_api_key": "k", "anthropic_api_key": "", "local_model_url": "http://x/v1"}
        # A key alone never sends text there: the local model is still the one chosen.
        assert make_model(Settings(**keyed)).name.startswith("local/")  # type: ignore[union-attr]
        chosen = make_model(Settings(model_provider="openai", **keyed))
        assert chosen is not None and chosen.name == "openai/gpt-4o-mini"
        assert make_model(Settings(model_provider="openai", openai_api_key="")) is None


class TestModelChoice:
    """The admin app's choice of model, read from likho-api for every call."""

    @staticmethod
    def _choice(value: str | Exception, ttl: float = 60.0) -> tuple["ModelChoice", list[int]]:
        calls: list[int] = []

        def fetch() -> str:
            calls.append(1)
            if isinstance(value, Exception):
                raise value
            return value

        models: dict[str, Model] = {
            "local": FakeModel(model="local/x"),
            "openai:gpt-4o": FakeModel(model="openai/gpt-4o"),
        }
        return ModelChoice(models, fetch, ttl), calls

    async def test_no_choice_keeps_the_default(self) -> None:
        choice, _ = self._choice("")
        default = FakeModel(model="default/one")
        assert await choice.pick(default) is default

    async def test_a_choice_picks_that_model(self) -> None:
        choice, _ = self._choice("openai:gpt-4o")
        picked = await choice.pick(FakeModel(model="default/one"))
        assert picked is not None and picked.name == "openai/gpt-4o"

    async def test_a_model_the_service_is_not_set_up_for_is_an_error_not_a_swap(self) -> None:
        choice, _ = self._choice("anthropic")
        with pytest.raises(ModelError) as error:
            await choice.pick(FakeModel(model="default/one"))
        assert error.value.code == "no_model" and "anthropic" in error.value.message

    async def test_the_choice_is_read_once_per_ttl(self) -> None:
        choice, calls = self._choice("local")
        for _ in range(3):
            await choice.pick(None)
        assert len(calls) == 1

    async def test_when_likho_api_is_down_the_default_is_used_until_a_choice_was_read(self) -> None:
        choice, _ = self._choice(ConnectionError("down"))
        default = FakeModel(model="default/one")
        assert await choice.pick(default) is default
