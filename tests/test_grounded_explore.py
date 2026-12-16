"""Model-to-device boundaries for grounded exploration."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from haindy.agents.action_agent import ActionAgent
from haindy.agents.awareness_agent import AwarenessAgent
from haindy.agents.computer_use.grounded import GroundedInput, GroundedStep, eligible
from haindy.config.settings import DEFAULT_GOOGLE_MODEL, load_settings
from haindy.config.settings_file import flatten_settings_dict
from haindy.tool_call_mode.models import ExploreTaskStatus, ToolCallRequest
from tests.test_local_observation import TINY, A, B
from tests.test_tool_call_mode_runtime import _make_runtime

pytest_plugins = ("tests.computer_use_session_support",)


def answer(kind="click", *, terminal=False):
    return {
        "content": {
            "decision": "goal_reached" if terminal else "continue",
            "response": "Checked visible screen",
            "current_focus": None if terminal else "Visible target",
            "observations": ["Visible UI"],
            "todo": [] if terminal else [{"action": kind, "status": "in_progress"}],
            "input": {"kind": kind, "x": 500, "y": 500, "end_x": 500, "end_y": 100},
        }
    }


@pytest.fixture
def settings(tmp_path):
    return load_settings(
        {"HAINDY_CU_PROVIDER": "google", "HAINDY_AGENT_PROVIDER": "google"}
    ).model_copy(
        update={
            "actions_computer_tool_stabilization_wait_ms": 0,
            "mobile_coordinate_cache_path": tmp_path / "mobile.json",
            "linux_coordinate_cache_path": tmp_path / "desktop.json",
        }
    )


def test_eligibility(settings):
    assert eligible(settings, "mobile_adb", DEFAULT_GOOGLE_MODEL)
    assert not eligible(settings, "mobile_adb", "other-model")
    assert not eligible(settings, "desktop", DEFAULT_GOOGLE_MODEL)
    assert not eligible(settings, "mobile_ios", DEFAULT_GOOGLE_MODEL)
    for update in (
        {"agent_provider": "openai-codex"},
        {"cu_safety_policy": "error"},
        {"actions_computer_tool_allowed_domains": ["local"]},
        {"actions_computer_tool_blocked_domains": ["local"]},
        {"cu_grounded_explore": "disabled"},
        {"actions_computer_tool_max_turns": 0},
    ):
        assert not eligible(
            settings.model_copy(update=update), "mobile_adb", DEFAULT_GOOGLE_MODEL
        )
    assert flatten_settings_dict(
        {"computer_use": {"grounded_explore": "disabled"}}
    ) == {"cu_grounded_explore": "disabled"}
    assert (
        load_settings({"HAINDY_CU_GROUNDED_EXPLORE": "enabled"}).cu_grounded_explore
        == "enabled"
    )


@pytest.mark.parametrize(
    "override",
    [{"kind": "shell"}, {"x": -1}, {"end_y": 1001}, {"x": True}, {"keys": ["enter"]}],
)
def test_bad_input_rejected(override):
    data = answer()
    data["content"]["input"].update(override)
    with pytest.raises(ValidationError):
        AwarenessAgent._parse_response(data, grounded=True)


def test_swipe_geometry():
    drag = GroundedInput(kind="drag", x=501, y=800, end_x=500, end_y=20)
    for surface in ("mobile_adb", "mobile_ios"):
        action = drag.action(surface, (1001, 2001))
        assert action["start_y"] - action["end_y"] == 600
        assert action["steps"] == 40
        row = drag.model_copy(update={"end_y": 799}).action(surface, (1001, 2001))
        assert row["end_y"] == row["start_y"] and row["end_x"] == 500
    with pytest.raises(ValueError):
        drag.action("desktop", (640, 480))
    with pytest.raises(ValueError):
        drag.model_copy(update={"kind": "back"}).action("mobile_ios", (640, 480))


@pytest.fixture
def setup(settings, monkeypatch, tmp_path, mock_browser):
    runtime = _make_runtime(monkeypatch, tmp_path)
    runtime.backend = "mobile_adb"
    runtime.settings = settings
    mock_browser.get_viewport_size.return_value = (640, 480)
    mock_browser.screenshot.return_value = B
    monkeypatch.setattr("haindy.agents.action_agent.get_settings", lambda: settings)
    runtime.action_agent = ActionAgent(automation_driver=mock_browser)
    runtime.awareness_agent = AwarenessAgent(model=DEFAULT_GOOGLE_MODEL)
    runtime.awareness_agent.call_model = AsyncMock()
    runtime._take_screenshot_bytes = AsyncMock(return_value=A)
    return runtime


async def run(runtime, answers):
    runtime.awareness_agent.call_model.side_effect = answers
    await runtime.handle_request(
        ToolCallRequest(command="explore", instruction="Inspect current target")
    )
    await runtime._background_task
    return await runtime.handle_request(ToolCallRequest(command="explore_status"))


@pytest.mark.parametrize("backend", ["desktop", "mobile_adb", "mobile_ios"])
async def test_two_assessments_one_input(setup, mock_browser, backend):
    setup.backend = backend
    setup.settings.cu_grounded_explore = "enabled"
    mock_browser.screenshot.side_effect = [A, B]
    result = await run(setup, [answer(), answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.click.assert_awaited_once_with(320, 240, button="left", click_count=1)
    assert setup.awareness_agent.call_model.await_count == 2
    assert mock_browser.screenshot.await_count == 2
    assert result.screenshot_path


@pytest.mark.parametrize("fresh", [TINY, B])
async def test_stale_plan_is_reassessed_without_click(setup, mock_browser, fresh):
    mock_browser.screenshot.return_value = fresh
    result = await run(setup, [answer(), answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.click.assert_not_awaited()


@pytest.mark.parametrize("post", [A, B])
async def test_no_blind_second_back(setup, mock_browser, post):
    mock_browser.screenshot.side_effect = [A, post]
    result = await run(setup, [answer("back"), answer("back")])
    assert result.explore_status == ExploreTaskStatus.STUCK, result.response
    mock_browser.press_key.assert_awaited_once_with("back")
    assert result.screenshot_path


async def test_already_visible(setup, mock_browser):
    result = await run(setup, [answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED
    mock_browser.click.assert_not_awaited()
    mock_browser.drag_mouse.assert_not_awaited()


async def test_list_end(setup, mock_browser):
    mock_browser.screenshot.return_value = A
    result = await run(setup, [answer("drag")] * 3)
    assert result.explore_status == ExploreTaskStatus.STUCK, result.response
    assert mock_browser.drag_mouse.await_count == 2


@pytest.mark.parametrize("failure", ["capture", "dispatch"])
async def test_uncertain_input_never_retried(setup, mock_browser, failure):
    mock_browser.screenshot.side_effect = [A, OSError() if failure == "capture" else B]
    if failure == "dispatch":
        mock_browser.press_key.side_effect = OSError()
    result = await run(setup, [answer("back")])
    assert result.explore_status == ExploreTaskStatus.ERROR
    mock_browser.press_key.assert_awaited_once()
    assert setup.awareness_agent.call_model.await_count == 1


async def test_cancel_before_dispatch(setup, mock_browser):
    cmd = GroundedInput.model_validate(answer()["content"]["input"])
    mock_browser.screenshot.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await setup.action_agent.execute_tool_instruction(
            "Tap",
            test_context=setup._tool_context("explore"),
            grounded=GroundedStep(cmd, A, "mobile_adb", DEFAULT_GOOGLE_MODEL),
        )
    mock_browser.click.assert_not_awaited()


async def test_swipe_replay_keeps_duration(setup, mock_browser):
    from haindy.core.driver_actions import replay_driver_actions

    cmd = GroundedInput.model_validate(answer("drag")["content"]["input"])
    mock_browser.screenshot.side_effect = [A, B]
    result = await setup.action_agent.execute_tool_instruction(
        "Scroll the visible list",
        test_context=setup._tool_context("explore"),
        grounded=GroundedStep(cmd, A, "mobile_adb", DEFAULT_GOOGLE_MODEL),
    )
    assert result.overall_success
    assert result.driver_actions[0]["steps"] == 40
    original = mock_browser.drag_mouse.call_args
    await replay_driver_actions(
        mock_browser, result.driver_actions, stabilization_wait_ms=0
    )
    assert mock_browser.drag_mouse.call_args == original
    assert mock_browser.drag_mouse.await_count == 2


async def test_delegate_cannot_bypass_back_guard(setup, mock_browser):
    from haindy.core.enhanced_types import ComputerToolTurn

    session = setup.action_agent._new_computer_use_session(None, "mobile_adb")
    for action in ({"type": "go_back"}, {"type": "keypress", "keys": ["back"]}):
        turn = ComputerToolTurn(
            call_id="call", action_type=action["type"], parameters=action
        )
        await session._execute_tool_action(
            turn, {"grounded_explore": True}, 1, environment="mobile_adb"
        )
        assert turn.status == "failed"
        assert "fresh exploration" in turn.error_message
    mock_browser.press_key.assert_not_awaited()


async def test_repeated_layout_changes_are_bounded(setup, mock_browser):
    mock_browser.screenshot.side_effect = [B, A, B]
    result = await run(setup, [answer()] * 4)
    assert result.explore_status == ExploreTaskStatus.STUCK
    mock_browser.click.assert_not_awaited()
    assert result.screenshot_path


@pytest.mark.parametrize("provider", ["google", "anthropic", "openai"])
async def test_opt_in_matches_provider(setup, mock_browser, provider):
    setup.settings.cu_grounded_explore = "enabled"
    setup.settings.agent_provider = provider
    setup.settings.cu_provider = provider
    setup.awareness_agent.model = setup.settings.get_provider_model(
        provider, computer_use=True
    )
    mock_browser.screenshot.side_effect = [A, B]
    result = await run(setup, [answer(), answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.click.assert_awaited_once()


async def test_prevent_same_tap_on_unresponsive_control(setup, mock_browser):
    mock_browser.screenshot.return_value = A
    shifted = answer()
    shifted["content"]["input"]["x"] = 503
    result = await run(setup, [answer(), shifted, answer()])
    assert result.explore_status == ExploreTaskStatus.STUCK
    assert mock_browser.click.await_count == 2


async def test_distinct_back_contexts_are_allowed(setup, mock_browser):
    mock_browser.screenshot.side_effect = [A, B, B, A, A, B]
    result = await run(
        setup, [answer("back"), answer(), answer("back"), answer(terminal=True)]
    )
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED
    assert mock_browser.press_key.await_count == 2
    mock_browser.click.assert_awaited_once()


async def test_forbidden_scroll_is_never_sent(setup, mock_browser):
    mock_browser.screenshot.return_value = A
    command = answer("drag")
    command["content"]["todo"][0]["action"] = "Do not scroll"
    result = await run(setup, [command])
    assert result.explore_status == ExploreTaskStatus.ERROR
    mock_browser.drag_mouse.assert_not_awaited()
