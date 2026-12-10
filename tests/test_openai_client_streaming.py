"""Tests for OpenAIClient streaming helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from haindy.auth import CODEX_SYSTEM_INSTRUCTIONS
from haindy.auth.manager import ResolvedOpenAIAuth
from haindy.models.openai_client import OpenAIClient, ResponseStreamObserver
from haindy.models.structured_output import build_json_schema_response_format


class RecordingObserver(ResponseStreamObserver):
    """Test observer that records streaming callbacks."""

    def __init__(self) -> None:
        self.started = False
        self.ended = False
        self.deltas: list[dict[str, int]] = []
        self.totals: dict[str, int] | None = None
        self.errors: list[Any] = []
        self.token_updates: list[dict[str, int]] = []

    def on_stream_start(self) -> None:  # pragma: no cover - simple flag
        self.started = True

    def on_text_delta(self, delta: str) -> None:  # pragma: no cover - ignored in tests
        return

    def on_usage_delta(self, delta: dict[str, int]) -> None:
        self.deltas.append(delta)

    def on_usage_total(self, totals: dict[str, int]) -> None:
        self.totals = totals

    def on_error(self, error: Any) -> None:  # pragma: no cover - defensive logging path
        self.errors.append(error)

    def on_stream_end(self) -> None:
        self.ended = True

    def on_token_progress(
        self, total_tokens: int, delta_tokens: int, delta_chars: int
    ) -> None:
        self.token_updates.append(
            {
                "total": total_tokens,
                "delta_tokens": delta_tokens,
                "delta_chars": delta_chars,
            }
        )


class FakeStream:
    """Async stream stub returning predetermined events and final response."""

    def __init__(self, events: list[Any], final_response: Any) -> None:
        self._events = events
        self._final_response = final_response

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    def __aiter__(self):
        async def iterator():
            for event in self._events:
                yield event

        return iterator()

    async def get_final_response(self) -> Any:
        return self._final_response


class FakeResponses:
    """Stub for AsyncOpenAI.responses that captures kwargs."""

    def __init__(self, events: list[Any], final_response: Any) -> None:
        self._events = events
        self._final_response = final_response
        self.last_kwargs: dict[str, Any] | None = None

    def stream(self, **kwargs: Any) -> FakeStream:
        self.last_kwargs = kwargs
        return FakeStream(self._events, self._final_response)


class FakeCreateResponses:
    """Stub for AsyncOpenAI.responses.create that captures kwargs."""

    def __init__(self, final_response: Any) -> None:
        self._final_response = final_response
        self.last_kwargs: dict[str, Any] | None = None

    async def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        return self._final_response


class FakeAsyncOpenAI:
    """Minimal AsyncOpenAI replacement for tests."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # events injected later by monkeypatching instance attribute
        self.responses: FakeResponses | None = None


class StubAuthManager:
    """Simple auth manager stub for client tests."""

    def __init__(self, auth: ResolvedOpenAIAuth) -> None:
        self._auth = auth

    async def resolve_openai_auth(
        self, api_key_override: str | None = None
    ) -> ResolvedOpenAIAuth:
        return self._auth


@pytest.mark.parametrize(
    ("model", "expected"), [("gpt-6.2-sol", 12.0), ("gpt-6.2-astra", 48.0)]
)
def test_estimate_cost_uses_selected_model_pricing(model: str, expected: float) -> None:
    client = OpenAIClient(model=model, api_key="test-key")

    cost = client.estimate_cost(
        {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    )

    assert cost == pytest.approx(expected)


@pytest.mark.asyncio
async def test_streaming_requests_usage_and_emits_final_delta(monkeypatch) -> None:
    usage = SimpleNamespace(input_tokens=11, output_tokens=7, total_tokens=18)
    final_response = SimpleNamespace(
        output_text="hello world",
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    delta_event = SimpleNamespace(type="response.output_text.delta", delta="hello")
    events = [
        delta_event,
        SimpleNamespace(type="response.completed", response=final_response),
    ]

    fake_responses = FakeResponses(events=events, final_response=final_response)

    def fake_make_client(*args: Any, **kwargs: Any) -> FakeAsyncOpenAI:
        client = FakeAsyncOpenAI()
        client.responses = fake_responses
        return client

    dummy_settings = SimpleNamespace(
        openai_api_key="dummy",
        openai_request_timeout_seconds=30,
    )

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )
    monkeypatch.setattr(
        "haindy.models.openai_client.OpenAIClient._estimate_token_count",
        lambda self, text, encoder: len(text),
    )

    client = OpenAIClient(model="gpt-6.2-sol", api_key="test-key")

    observer = RecordingObserver()
    result = await client._call_responses_api_streaming(
        final_messages=[{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=None,
        response_format=None,
        reasoning_level=None,
        system_prompt=None,
        observer=observer,
    )

    assert fake_responses.last_kwargs is not None
    assert "stream_options" not in fake_responses.last_kwargs.get("extra_body", {})

    assert observer.deltas == [
        {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
    ]
    assert observer.totals == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert observer.started is True
    assert observer.ended is True
    assert not observer.errors
    assert observer.token_updates == [{"total": 5, "delta_tokens": 5, "delta_chars": 5}]

    assert result["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
    }


def test_ensure_json_keyword_appends_input_message_when_missing(monkeypatch) -> None:
    dummy_settings = SimpleNamespace(
        openai_api_key="dummy",
        openai_request_timeout_seconds=30,
    )

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", FakeAsyncOpenAI)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(model="gpt-6.2-sol", api_key="test-key")
    input_items = [
        {"role": "user", "content": [{"type": "input_text", "text": "Plan it"}]}
    ]
    instructions = client._ensure_json_keyword_for_response_format(
        instructions="You are a planner.",
        input_items=input_items,
        response_format={"type": "json_object"},
    )

    assert instructions == "You are a planner."
    assert input_items[-1]["role"] == "user"
    assert input_items[-1]["content"][0]["type"] == "input_text"
    assert input_items[-1]["content"][0]["text"] == "Respond with valid json."


def test_ensure_json_keyword_appends_input_even_if_only_instructions_mention_json(
    monkeypatch,
) -> None:
    dummy_settings = SimpleNamespace(
        openai_api_key="dummy",
        openai_request_timeout_seconds=30,
    )

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", FakeAsyncOpenAI)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(model="gpt-6.2-sol", api_key="test-key")
    input_items: list[dict[str, Any]] = []
    instructions = client._ensure_json_keyword_for_response_format(
        instructions="Return JSON only.",
        input_items=input_items,
        response_format={"type": "json_object"},
    )

    assert instructions == "Return JSON only."
    assert input_items[-1]["content"][0]["text"] == "Respond with valid json."


def test_ensure_json_keyword_keeps_existing_input_json_reference(monkeypatch) -> None:
    dummy_settings = SimpleNamespace(
        openai_api_key="dummy",
        openai_request_timeout_seconds=30,
    )

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", FakeAsyncOpenAI)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(model="gpt-6.2-sol", api_key="test-key")
    input_items = [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "Return json object only"}],
        }
    ]

    instructions = client._ensure_json_keyword_for_response_format(
        instructions="You are a planner.",
        input_items=input_items,
        response_format={"type": "json_object"},
    )

    assert instructions == "You are a planner."
    assert len(input_items) == 1


@pytest.mark.asyncio
async def test_call_responses_api_injects_json_keyword_into_input(monkeypatch) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
    final_response = SimpleNamespace(
        output_text="{}",
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    fake_responses = FakeCreateResponses(final_response=final_response)

    def fake_make_client(*args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(responses=fake_responses)

    dummy_settings = SimpleNamespace(
        openai_api_key="dummy",
        openai_request_timeout_seconds=30,
    )
    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(model="gpt-6.2-sol", api_key="test-key")
    result = await client._call_responses_api(
        final_messages=[{"role": "user", "content": "Assess context."}],
        temperature=0.0,
        max_tokens=None,
        response_format={"type": "json_object"},
        reasoning_level="none",
        system_prompt="You are a strict evaluator.",
    )

    assert result["content"] == {}
    assert fake_responses.last_kwargs is not None
    assert fake_responses.last_kwargs["reasoning"] == {"effort": "low"}
    assert "temperature" not in fake_responses.last_kwargs
    input_items = fake_responses.last_kwargs["input"]
    input_texts = [
        content.get("text", "")
        for item in input_items
        for content in item.get("content", [])
        if isinstance(content, dict) and isinstance(content.get("text"), str)
    ]
    assert any("json" in text.lower() for text in input_texts)
    assert fake_responses.last_kwargs["text"] == {"format": {"type": "json_object"}}


@pytest.mark.asyncio
async def test_call_responses_api_uses_json_schema_text_format(monkeypatch) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
    final_response = SimpleNamespace(
        output_text='{"decision":"continue"}',
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    fake_responses = FakeCreateResponses(final_response=final_response)

    def fake_make_client(*args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(responses=fake_responses)

    dummy_settings = SimpleNamespace(
        openai_api_key="dummy",
        openai_request_timeout_seconds=30,
    )
    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    response_format = build_json_schema_response_format(
        "haindy_awareness_assessment_v1",
        {
            "type": "object",
            "properties": {"decision": {"type": "string"}},
            "required": ["decision"],
            "additionalProperties": False,
        },
    )

    client = OpenAIClient(model="gpt-6.2-sol", api_key="test-key")
    result = await client._call_responses_api(
        final_messages=[{"role": "user", "content": "Assess context."}],
        temperature=0.0,
        max_tokens=None,
        response_format=response_format,
        reasoning_level="none",
        system_prompt="You are a strict evaluator.",
    )

    assert result["content"] == {"decision": "continue"}
    assert fake_responses.last_kwargs is not None
    assert fake_responses.last_kwargs["text"] == {
        "format": {
            "type": "json_schema",
            "name": "haindy_awareness_assessment_v1",
            "schema": response_format["json_schema"]["schema"],
            "strict": True,
        }
    }


@pytest.mark.asyncio
async def test_call_responses_api_streaming_uses_json_schema_text_format(
    monkeypatch,
) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
    final_response = SimpleNamespace(
        output_text='{"decision":"continue"}',
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    events = [SimpleNamespace(type="response.completed", response=final_response)]
    fake_responses = FakeResponses(events=events, final_response=final_response)

    def fake_make_client(*args: Any, **kwargs: Any) -> FakeAsyncOpenAI:
        client = FakeAsyncOpenAI()
        client.responses = fake_responses
        return client

    dummy_settings = SimpleNamespace(
        openai_api_key="dummy",
        openai_request_timeout_seconds=30,
    )
    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    response_format = build_json_schema_response_format(
        "haindy_awareness_assessment_v1",
        {
            "type": "object",
            "properties": {"decision": {"type": "string"}},
            "required": ["decision"],
            "additionalProperties": False,
        },
    )

    client = OpenAIClient(model="gpt-6.2-sol", api_key="test-key")
    result = await client._call_responses_api_streaming(
        final_messages=[{"role": "user", "content": "Assess context."}],
        temperature=0.0,
        max_tokens=None,
        response_format=response_format,
        reasoning_level="none",
        system_prompt="You are a strict evaluator.",
        observer=None,
    )

    assert result["content"] == {"decision": "continue"}
    assert fake_responses.last_kwargs is not None
    assert fake_responses.last_kwargs["reasoning"] == {"effort": "low"}
    assert "temperature" not in fake_responses.last_kwargs
    assert fake_responses.last_kwargs["text"] == {
        "format": {
            "type": "json_schema",
            "name": "haindy_awareness_assessment_v1",
            "schema": response_format["json_schema"]["schema"],
            "strict": True,
        }
    }


@pytest.mark.asyncio
async def test_call_responses_api_streaming_uses_delta_text_when_final_is_empty(
    monkeypatch,
) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=5, total_tokens=6)
    final_response = SimpleNamespace(
        output_text="",
        output=[],
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    events = [
        SimpleNamespace(type="response.output_text.delta", delta='{"decision":'),
        SimpleNamespace(type="response.output_text.delta", delta='"continue"}'),
        SimpleNamespace(type="response.completed", response=final_response),
    ]
    fake_responses = FakeResponses(events=events, final_response=final_response)

    def fake_make_client(*args: Any, **kwargs: Any) -> FakeAsyncOpenAI:
        client = FakeAsyncOpenAI()
        client.responses = fake_responses
        return client

    dummy_settings = SimpleNamespace(
        openai_api_key="dummy",
        openai_request_timeout_seconds=30,
    )
    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    response_format = build_json_schema_response_format(
        "haindy_awareness_assessment_v1",
        {
            "type": "object",
            "properties": {"decision": {"type": "string"}},
            "required": ["decision"],
            "additionalProperties": False,
        },
    )

    client = OpenAIClient(model="gpt-6.2-sol", api_key="test-key")
    result = await client._call_responses_api_streaming(
        final_messages=[{"role": "user", "content": "Assess context."}],
        temperature=0.0,
        max_tokens=None,
        response_format=response_format,
        reasoning_level="none",
        system_prompt="You are a strict evaluator.",
        observer=None,
    )

    assert result["content"] == {"decision": "continue"}


@pytest.mark.asyncio
async def test_codex_mode_uses_codex_base_url_headers_and_store_false(
    monkeypatch,
) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
    final_response = SimpleNamespace(
        output_text="hello",
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    fake_responses = FakeCreateResponses(final_response=final_response)
    captured_client_kwargs: dict[str, Any] = {}

    def fake_make_client(*args: Any, **kwargs: Any) -> FakeAsyncOpenAI:
        captured_client_kwargs.update(kwargs)
        client = FakeAsyncOpenAI()
        client.responses = fake_responses
        return client

    dummy_settings = SimpleNamespace(
        openai_api_key="",
        openai_request_timeout_seconds=30,
    )
    auth = ResolvedOpenAIAuth(
        mode="codex_oauth",
        token="oauth-token",
        base_url="https://chatgpt.com/backend-api/codex",
        default_headers={
            "OpenAI-Beta": "responses=experimental",
            "originator": "pi",
            "chatgpt-account-id": "acct_123",
        },
    )

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(
        model="gpt-6.2-sol",
        auth_manager=StubAuthManager(auth),
    )

    response = await client._call_responses_api(
        final_messages=[
            {"role": "system", "content": "Follow the system rules."},
            {"role": "user", "content": "Say hello"},
        ],
        temperature=0.0,
        max_tokens=None,
        response_format=None,
        reasoning_level=None,
        system_prompt=None,
    )

    assert response["content"] == "hello"
    assert captured_client_kwargs["base_url"] == auth.base_url
    assert captured_client_kwargs["default_headers"] == auth.default_headers
    assert fake_responses.last_kwargs is not None
    assert fake_responses.last_kwargs["store"] is False
    assert fake_responses.last_kwargs["instructions"] == "Follow the system rules."
    assert fake_responses.last_kwargs["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "Say hello"}],
        }
    ]


@pytest.mark.asyncio
async def test_codex_mode_defaults_instructions_when_missing(monkeypatch) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
    final_response = SimpleNamespace(
        output_text="hello",
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    fake_responses = FakeCreateResponses(final_response=final_response)

    def fake_make_client(*args: Any, **kwargs: Any) -> FakeAsyncOpenAI:
        client = FakeAsyncOpenAI()
        client.responses = fake_responses
        return client

    dummy_settings = SimpleNamespace(
        openai_api_key="",
        openai_request_timeout_seconds=30,
    )
    auth = ResolvedOpenAIAuth(
        mode="codex_oauth",
        token="oauth-token",
        base_url="https://chatgpt.com/backend-api/codex",
        default_headers={},
    )

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(
        model="gpt-6.2-sol",
        auth_manager=StubAuthManager(auth),
    )

    await client._call_responses_api(
        final_messages=[{"role": "user", "content": "Say hello"}],
        temperature=0.0,
        max_tokens=None,
        response_format=None,
        reasoning_level=None,
        system_prompt=None,
    )

    assert fake_responses.last_kwargs is not None
    assert fake_responses.last_kwargs["instructions"] == CODEX_SYSTEM_INSTRUCTIONS


@pytest.mark.asyncio
async def test_codex_call_uses_streaming_path_even_when_stream_false(
    monkeypatch,
) -> None:
    dummy_settings = SimpleNamespace(
        openai_api_key="",
        openai_request_timeout_seconds=30,
    )
    auth = ResolvedOpenAIAuth(
        mode="codex_oauth",
        token="oauth-token",
        base_url="https://chatgpt.com/backend-api/codex",
        default_headers={},
    )

    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )
    client = OpenAIClient(
        model="gpt-6.2-sol",
        auth_manager=StubAuthManager(auth),
    )

    streaming_mock = AsyncMock(
        return_value={
            "content": "streamed",
            "usage": {},
            "model": "gpt-6.2-sol",
            "finish_reason": "completed",
        }
    )
    standard_mock = AsyncMock()
    monkeypatch.setattr(client, "_call_responses_api_streaming", streaming_mock)
    monkeypatch.setattr(client, "_call_responses_api", standard_mock)

    result = await client.call(
        messages=[{"role": "user", "content": "Hello"}],
    )

    assert result["content"] == "streamed"
    streaming_mock.assert_awaited_once()
    standard_mock.assert_not_called()


@pytest.mark.asyncio
async def test_api_key_mode_uses_openai_base_url_override(monkeypatch) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
    final_response = SimpleNamespace(
        output_text="hello",
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    fake_responses = FakeCreateResponses(final_response=final_response)
    captured_client_kwargs: dict[str, Any] = {}

    def fake_make_client(*args: Any, **kwargs: Any) -> FakeAsyncOpenAI:
        captured_client_kwargs.update(kwargs)
        client = FakeAsyncOpenAI()
        client.responses = fake_responses
        return client

    dummy_settings = SimpleNamespace(
        openai_api_key="test-key",
        openai_request_timeout_seconds=30,
        openai_base_url="https://relay.example.com/v1",
    )
    auth = ResolvedOpenAIAuth(mode="api_key", token="test-key")

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(
        model="gpt-6.2-sol",
        auth_manager=StubAuthManager(auth),
    )

    await client._call_responses_api(
        final_messages=[{"role": "user", "content": "Hello"}],
        temperature=0.0,
        max_tokens=None,
        response_format=None,
        reasoning_level=None,
        system_prompt=None,
    )

    assert captured_client_kwargs["base_url"] == "https://relay.example.com/v1"
    assert captured_client_kwargs["api_key"] == "test-key"


@pytest.mark.asyncio
async def test_api_key_mode_omits_base_url_when_setting_blank(monkeypatch) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
    final_response = SimpleNamespace(
        output_text="hello",
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    fake_responses = FakeCreateResponses(final_response=final_response)
    captured_client_kwargs: dict[str, Any] = {}

    def fake_make_client(*args: Any, **kwargs: Any) -> FakeAsyncOpenAI:
        captured_client_kwargs.update(kwargs)
        client = FakeAsyncOpenAI()
        client.responses = fake_responses
        return client

    dummy_settings = SimpleNamespace(
        openai_api_key="test-key",
        openai_request_timeout_seconds=30,
        openai_base_url="",
    )
    auth = ResolvedOpenAIAuth(mode="api_key", token="test-key")

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(
        model="gpt-6.2-sol",
        auth_manager=StubAuthManager(auth),
    )

    await client._call_responses_api(
        final_messages=[{"role": "user", "content": "Hello"}],
        temperature=0.0,
        max_tokens=None,
        response_format=None,
        reasoning_level=None,
        system_prompt=None,
    )

    assert "base_url" not in captured_client_kwargs


@pytest.mark.asyncio
async def test_codex_mode_ignores_openai_base_url_override(monkeypatch) -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
    final_response = SimpleNamespace(
        output_text="hello",
        usage=usage,
        status="completed",
        model="gpt-6.2-sol",
    )
    fake_responses = FakeCreateResponses(final_response=final_response)
    captured_client_kwargs: dict[str, Any] = {}

    def fake_make_client(*args: Any, **kwargs: Any) -> FakeAsyncOpenAI:
        captured_client_kwargs.update(kwargs)
        client = FakeAsyncOpenAI()
        client.responses = fake_responses
        return client

    dummy_settings = SimpleNamespace(
        openai_api_key="",
        openai_request_timeout_seconds=30,
        openai_base_url="https://relay.example.com/v1",
    )
    auth = ResolvedOpenAIAuth(
        mode="codex_oauth",
        token="oauth-token",
        base_url="https://chatgpt.com/backend-api/codex",
        default_headers={"OpenAI-Beta": "responses=experimental"},
    )

    monkeypatch.setattr("haindy.models.openai_client.AsyncOpenAI", fake_make_client)
    monkeypatch.setattr(
        "haindy.models.openai_client.get_settings", lambda: dummy_settings
    )

    client = OpenAIClient(
        model="gpt-6.2-sol",
        auth_manager=StubAuthManager(auth),
    )

    await client._call_responses_api(
        final_messages=[{"role": "user", "content": "Hello"}],
        temperature=0.0,
        max_tokens=None,
        response_format=None,
        reasoning_level=None,
        system_prompt=None,
    )

    assert captured_client_kwargs["base_url"] == "https://chatgpt.com/backend-api/codex"
