"""Anthropic Computer Use regression tests."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

import haindy.agents.computer_use.session as cu_session_module
from haindy.agents.computer_use import ComputerUseExecutionError
from haindy.core.enhanced_types import ComputerToolTurn
from tests.computer_use_session_support import (
    DummyResponse,
    anthropic_member_call,
    make_anthropic_client,
    make_session,
)

pytest_plugins = ("tests.computer_use_session_support",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"]
)
async def test_computer_use_session_anthropic_provider_executes_action(
    mock_client, mock_browser, session_settings, model
):
    session_settings.anthropic_cu_model = model
    session_settings.cu_provider = "anthropic"
    session_settings.anthropic_api_key = "test-key"

    initial_response = DummyResponse(
        {
            "id": "msg_1",
            "content": [
                anthropic_member_call(
                    "toolu_1", "left_click", {"coordinate": [250, 180]}
                )
            ],
        }
    )
    final_response = DummyResponse(
        {
            "id": "msg_2",
            "content": [{"type": "text", "text": "Action completed successfully."}],
        }
    )
    create = AsyncMock(side_effect=[initial_response, final_response])
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=make_anthropic_client(create),
    )
    result = await session.run(
        goal="Click the primary action button.",
        initial_screenshot=b"initial_png_bytes",
        metadata={"step_number": 1},
    )

    assert len(result.actions) == 1
    assert result.actions[0].action_type == "click"
    assert result.actions[0].status == "executed"
    assert result.final_output == "Action completed successfully."
    mock_browser.click.assert_awaited_once_with(250, 180, button="left", click_count=1)
    assert create.await_count == 2

    expected_toolset = {
        "type": "computer_toolset_20260801",
        "configs": {
            "zoom": {"enabled": False},
            "cursor_position": {"enabled": False},
        },
    }
    initial_payload = create.await_args_list[0].kwargs
    follow_up_payload = create.await_args_list[1].kwargs
    for payload in (initial_payload, follow_up_payload):
        assert payload["model"] == model
        assert payload["tools"] == [expected_toolset]
        assert "betas" not in payload
    tool_result = follow_up_payload["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "toolu_1"
    assert tool_result["toolset_name"] == "computer"
    assert tool_result["content"][0]["type"] == "image"


@pytest.mark.asyncio
async def test_anthropic_batch_stops_at_first_failure_and_halts_remaining_calls(
    mock_client, mock_browser, session_settings
):
    session_settings.cu_provider = "anthropic"
    session_settings.anthropic_api_key = "test-key"

    batch_response = DummyResponse(
        {
            "id": "msg_1",
            "content": [
                anthropic_member_call(
                    "toolu_click", "left_click", {"coordinate": [10, 20]}
                ),
                anthropic_member_call(
                    "toolu_move", "mouse_move", {"coordinate": [5, 5]}
                ),
                anthropic_member_call("toolu_zoom", "zoom", {"region": [0, 0, 5, 5]}),
                anthropic_member_call("toolu_type", "type", {"text": "hello"}),
            ],
        }
    )
    final_response = DummyResponse(
        {"id": "msg_2", "content": [{"type": "text", "text": "Done."}]}
    )
    create = AsyncMock(side_effect=[batch_response, final_response])
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=make_anthropic_client(create),
    )

    result = await session.run(
        goal="Search for hello.",
        initial_screenshot=b"initial_png_bytes",
        metadata={"step_number": 1},
    )

    assert [turn.call_id for turn in result.actions] == [
        "toolu_click",
        "toolu_move",
        "toolu_zoom",
    ]
    assert result.actions[2].status == "failed"
    mock_browser.type_text.assert_not_awaited()

    tool_results = create.await_args_list[1].kwargs["messages"][-1]["content"][:4]
    assert [block["tool_use_id"] for block in tool_results] == [
        "toolu_click",
        "toolu_move",
        "toolu_zoom",
        "toolu_type",
    ]
    assert all(block["toolset_name"] == "computer" for block in tool_results)
    assert tool_results[0]["content"] == [{"type": "text", "text": "OK"}]
    assert tool_results[1]["content"][0]["type"] == "image"
    assert tool_results[2]["is_error"] is True
    assert tool_results[3]["is_error"] is True
    assert tool_results[3]["content"] == [
        {
            "type": "text",
            "text": "Not executed: an earlier computer action in this turn failed.",
        }
    ]


@pytest.mark.asyncio
async def test_computer_use_session_anthropic_failure_does_not_fallback_to_openai(
    mock_client, mock_browser, session_settings
):
    session_settings.cu_provider = "anthropic"
    session_settings.anthropic_api_key = "test-key"
    create = AsyncMock(side_effect=RuntimeError("anthropic failed"))

    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=make_anthropic_client(create),
    )
    session._run_openai = AsyncMock()  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="anthropic failed"):
        await session.run(
            goal="Do something",
            initial_screenshot=b"initial",
            metadata={"step_number": 1},
        )

    session._run_openai.assert_not_awaited()  # type: ignore[attr-defined]


def test_computer_use_session_anthropic_client_uses_api_key(
    mock_client, mock_browser, session_settings, monkeypatch
):
    session_settings.cu_provider = "anthropic"
    session_settings.anthropic_api_key = "anthropic-key"

    client_factory = MagicMock(return_value=object())
    monkeypatch.setattr(cu_session_module, "_AsyncAnthropic", client_factory)

    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
    )
    session._ensure_anthropic_client()

    client_factory.assert_called_once_with(api_key="anthropic-key")


@pytest.mark.asyncio
async def test_computer_use_session_anthropic_requires_api_key(
    mock_client, mock_browser, session_settings, monkeypatch
):
    session_settings.cu_provider = "anthropic"
    session_settings.anthropic_api_key = ""
    monkeypatch.setattr(cu_session_module, "_AsyncAnthropic", MagicMock())

    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
    )

    with pytest.raises(
        ComputerUseExecutionError,
        match="Anthropic CU provider requires HAINDY_ANTHROPIC_API_KEY",
    ):
        await session.run(
            goal="Observe",
            initial_screenshot=b"initial_png_bytes",
            metadata={"step_number": 1},
        )


@pytest.mark.asyncio
async def test_anthropic_error_tool_result_uses_text_only_content(
    mock_client, mock_browser, session_settings
):
    session_settings.cu_provider = "anthropic"
    session_settings.anthropic_api_key = "test-key"

    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )

    failed_turn = ComputerToolTurn(
        call_id="toolu_error_1",
        action_type="click",
        parameters={"type": "click"},
        response_id="msg_1",
        pending_safety_checks=[],
        status="failed",
        error_message="click failed",
    )

    payload, _, _, _ = await session._build_anthropic_follow_up_request(
        history_messages=[
            {"role": "user", "content": [{"type": "text", "text": "go"}]}
        ],
        previous_response={"content": []},
        turns=[failed_turn],
        metadata={},
        model="claude-sonnet-5-5",
    )

    tool_result = payload["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result.get("is_error") is True
    assert all(part.get("type") == "text" for part in tool_result["content"])
    assert payload["max_tokens"] == 16384


@pytest.mark.asyncio
async def test_anthropic_follow_up_adds_shared_grounding_text_and_preserves_turn_snapshot(
    mock_client, mock_browser, session_settings
):
    session_settings.cu_provider = "anthropic"
    session_settings.anthropic_api_key = "test-key"

    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )

    successful_turn = ComputerToolTurn(
        call_id="toolu_success_1",
        action_type="click",
        parameters={"type": "click"},
        response_id="msg_1",
        pending_safety_checks=[],
        status="executed",
        metadata={
            "screenshot_base64": "stored_snapshot",
            "current_url": "https://stale.example.com",
            "x": 11,
            "y": 22,
        },
    )

    payload, screenshot_bytes, _, _ = await session._build_anthropic_follow_up_request(
        history_messages=[
            {"role": "user", "content": [{"type": "text", "text": "go"}]}
        ],
        previous_response={"content": []},
        turns=[successful_turn],
        metadata={"interaction_mode": "observe_only"},
        model="claude-sonnet-5-5",
    )

    content = payload["messages"][-1]["content"]
    assert content[0]["type"] == "tool_result"
    assert content[0]["content"][0]["type"] == "image"
    assert content[0]["content"][0]["source"]["data"] == "ZmFrZV9wbmdfYnl0ZXM="
    assert content[1]["text"].startswith('current_url="https://example.com"\n')
    assert (
        'call_id="toolu_success_1" action_index=1 action="click" status="executed" x=11 y=22'
        in (content[1]["text"])
    )
    assert "Observe-only mode is active" in content[2]["text"]
    assert successful_turn.metadata["screenshot_base64"] == "stored_snapshot"
    assert successful_turn.metadata["current_url"] == "https://stale.example.com"
    assert screenshot_bytes == b"fake_png_bytes"


@pytest.mark.asyncio
async def test_anthropic_computer_use_calls_do_not_pass_request_timeout(
    mock_client, mock_browser, session_settings
):
    create = AsyncMock(return_value=DummyResponse({"id": "msg_1", "content": []}))
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=make_anthropic_client(create),
    )

    payload = {"model": "claude-sonnet-5-5", "messages": []}
    await session._create_anthropic_response(payload)

    create.assert_awaited_once_with(**payload)


@pytest.mark.asyncio
async def test_anthropic_computer_use_logs_failed_request_attempt(
    mock_client, mock_browser, session_settings
):
    session_settings.cu_provider = "anthropic"
    session_settings.anthropic_api_key = "test-key"
    create = AsyncMock(side_effect=RuntimeError("anthropic request failed"))

    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=make_anthropic_client(create),
    )

    with pytest.raises(RuntimeError, match="anthropic request failed"):
        await session._create_anthropic_response(
            {"model": "claude-sonnet-5-5", "messages": []},
            agent="computer_use.anthropic.initial",
            prompt="Open the app",
            request_payload_for_log={"request": "sanitized"},
            metadata={"environment": "desktop"},
        )

    entry = json.loads(
        session_settings.model_log_path.read_text(encoding="utf-8").strip()
    )
    assert entry["outcome"] == "failure"
    assert entry["agent"] == "computer_use.anthropic.initial"
    assert entry["metadata"]["provider"] == "anthropic"


def test_translate_anthropic_action_left_mouse_down(
    mock_client, mock_browser, session_settings
):
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )
    result = session._translate_anthropic_action(
        {"action": "left_mouse_down", "coordinate": [100, 200]}
    )
    assert result["type"] == "click"
    assert result["x"] == 100
    assert result["y"] == 200


def test_translate_anthropic_action_left_mouse_up(
    mock_client, mock_browser, session_settings
):
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )
    result = session._translate_anthropic_action({"action": "left_mouse_up"})
    assert result["type"] == "screenshot"


def test_translate_anthropic_action_left_click_drag_uses_start_coordinate(
    mock_client, mock_browser, session_settings
):
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )
    result = session._translate_anthropic_action(
        {
            "action": "left_click_drag",
            "start_coordinate": [400, 275],
            "coordinate": [50, 275],
        }
    )
    assert result["type"] == "drag"
    assert result["start_x"] == 400
    assert result["start_y"] == 275
    assert result["end_x"] == 50
    assert result["end_y"] == 275


def test_translate_anthropic_action_left_click_drag_falls_back_to_pointer(
    mock_client, mock_browser, session_settings
):
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )
    session._last_pointer_position = (100, 200)
    result = session._translate_anthropic_action(
        {"action": "left_click_drag", "coordinate": [300, 200]}
    )
    assert result["type"] == "drag"
    assert result["start_x"] == 100
    assert result["start_y"] == 200
    assert result["end_x"] == 300
    assert result["end_y"] == 200


def test_translate_anthropic_action_key_honors_repeat(
    mock_client, mock_browser, session_settings
):
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )
    result = session._translate_anthropic_action(
        {"action": "key", "text": "Down", "repeat": 3}
    )
    assert result == {"type": "keypress", "key": "Down", "keys": ["Down"] * 3}


def test_translate_anthropic_action_wait_duration_is_seconds(
    mock_client, mock_browser, session_settings
):
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )
    result = session._translate_anthropic_action({"action": "wait", "duration": 2})
    assert result == {"type": "wait", "seconds": 2}


def test_translate_anthropic_action_hold_key(
    mock_client, mock_browser, session_settings
):
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider="anthropic",
        anthropic_client=object(),
    )
    result = session._translate_anthropic_action(
        {"action": "hold_key", "key": "Return"}
    )
    assert result["type"] == "keypress"
    assert result["key"] == "Return"
