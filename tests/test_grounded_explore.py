"""Model-to-device boundaries for grounded exploration."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from haindy.agents.action_agent import ActionAgent
from haindy.agents.awareness_agent import AwarenessAgent
from haindy.agents.computer_use.grounded import GroundedInput, GroundedStep, eligible
from haindy.config.settings import DEFAULT_GOOGLE_MODEL, load_settings
from haindy.config.settings_file import flatten_settings_dict
from haindy.tool_call_mode.models import ExploreTaskStatus, ToolCallRequest
from tests.test_local_observation import TINY, A, B, Clock, png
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


@pytest.mark.parametrize("provider", ["google", "openai", "anthropic"])
@pytest.mark.parametrize(
    "platform,backend,automatic",
    [
        ("linux", "desktop", {"google", "openai", "anthropic"}),
        ("darwin", "desktop", set()),
        ("win32", "desktop", set()),
        ("linux", "mobile_adb", {"google", "openai", "anthropic"}),
        ("darwin", "mobile_ios", set()),
    ],
)
def test_rollout_matrix(settings, monkeypatch, platform, backend, automatic, provider):
    settings.agent_provider = settings.cu_provider = provider
    model = settings.get_provider_model(provider)
    monkeypatch.setattr("sys.platform", platform)
    assert eligible(settings, backend, model) is (provider in automatic)
    settings.cu_grounded_explore = "disabled"
    assert not eligible(settings, backend, model)
    settings.cu_grounded_explore = "enabled"
    assert eligible(settings, backend, model)
    assert not eligible(settings, "unknown", model)
    settings.cu_safety_policy = "error"
    assert not eligible(settings, backend, model)


def test_matching_unmeasured_model_is_opt_in(settings):
    settings.agent_provider = settings.cu_provider = "openai"
    settings.openai_model = settings.computer_use_model = "gpt-6.2-astra"
    assert not eligible(settings, "mobile_adb", settings.openai_model)
    settings.cu_grounded_explore = "enabled"
    assert eligible(settings, "mobile_adb", settings.openai_model)
    settings.computer_use_model = "gpt-6.2-sol"
    assert not eligible(settings, "mobile_adb", settings.openai_model)


def test_eligibility(settings):
    assert eligible(settings, "mobile_adb", DEFAULT_GOOGLE_MODEL)
    assert not eligible(settings, "mobile_adb", "other-model")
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
    mock_browser.input_focus = Mock(return_value=None)
    mock_browser.screenshot.return_value = B
    monkeypatch.setattr("haindy.agents.action_agent.get_settings", lambda: settings)
    runtime.action_agent = ActionAgent(automation_driver=mock_browser)
    runtime.awareness_agent = AwarenessAgent(model=DEFAULT_GOOGLE_MODEL)
    runtime.awareness_agent.call_model = AsyncMock()
    runtime._take_screenshot_bytes = AsyncMock(return_value=A)
    return runtime


async def run(runtime, answers, goal="Inspect current target"):
    runtime.awareness_agent.call_model.side_effect = answers
    await runtime.handle_request(ToolCallRequest(command="explore", instruction=goal))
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


# A moving strip is large enough to trip the ordinary whole-frame guard.
EDGE = png(rect=(18, 80, 21, 340))


@pytest.mark.parametrize("backend", ["desktop", "mobile_adb"])
async def test_stationary_target_on_animated_border(setup, mock_browser, backend):
    setup.backend = backend
    setup.settings.cu_grounded_explore = "enabled"
    mock_browser.screenshot.side_effect = [EDGE, B]
    result = await run(setup, [answer(), answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.click.assert_awaited_once_with(320, 240, button="left", click_count=1)
    assert setup.awareness_agent.call_model.await_count == 2
    assert mock_browser.screenshot.await_count == 2


async def test_animated_border_with_local_observation(setup, mock_browser):
    clock = Clock()
    after = png("green", rect=(18, 90, 21, 350))

    def frame(ms):
        if not mock_browser.click.await_count:
            return EDGE
        return after if ms % 200 else B

    mock_browser.screenshot.return_value = A
    mock_browser.observation = clock.owner(frame)
    result = await run(setup, [answer(), answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.click.assert_awaited_once()
    assert 400 <= clock.ms <= 510


async def test_animated_border_is_not_progress(setup, mock_browser):
    mock_browser.screenshot.side_effect = [A, EDGE, EDGE, A]
    result = await run(setup, [answer()] * 3)
    assert result.explore_status == ExploreTaskStatus.STUCK
    assert mock_browser.click.await_count == 2


@pytest.mark.parametrize("kind", ["back", "drag", "click", "scroll_down", "press_tab"])
def test_edge_motion_only_for_stationary_clicks(kind):
    cmd = GroundedInput.model_validate(answer(kind)["content"]["input"])
    backend = "desktop" if kind in {"scroll_down", "press_tab"} else "mobile_adb"
    step = GroundedStep(cmd, A, backend, DEFAULT_GOOGLE_MODEL)
    assert (step.current_action(EDGE, (640, 480)) is not None) == (kind == "click")


@pytest.mark.parametrize(
    "unsafe",
    [
        TINY,  # Native target changed below thumbnail resolution.
        png(size=(480, 640)),
        png(rect=(18, 80, 70, 120)),  # Small solid panel near an edge.
        png(rect=(180, 90, 183, 350)),  # Thin motion in the center.
        png(rect=(0, 0, 100, 479)),  # Drawer covering the left edge.
    ],
)
def test_edge_motion_does_not_hide_stale_input(unsafe):
    cmd = GroundedInput.model_validate(answer()["content"]["input"])
    step = GroundedStep(cmd, EDGE, "mobile_adb", DEFAULT_GOOGLE_MODEL)
    assert step.current_action(unsafe, (640, 480)) is None


def test_click_target_in_animated_edge_is_stale():
    cmd = GroundedInput.model_validate(answer()["content"]["input"]).model_copy(
        update={"x": 32}
    )
    step = GroundedStep(cmd, A, "mobile_adb", DEFAULT_GOOGLE_MODEL)
    assert step.current_action(EDGE, (640, 480)) is None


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
    cmd = answer()
    if provider == "anthropic":
        cmd["content"]["input"].update(x=320, y=240, end_x=0, end_y=0)
    result = await run(setup, [cmd, answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.click.assert_awaited_once_with(320, 240, button="left", click_count=1)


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


@pytest.mark.parametrize(
    "backend,kind",
    [("mobile_adb", "drag"), ("desktop", "scroll_down"), ("desktop", "drag")],
)
async def test_forbidden_scroll_is_never_sent(setup, mock_browser, backend, kind):
    setup.backend = backend
    setup.settings.cu_grounded_explore = "enabled"
    mock_browser.screenshot.return_value = A
    command = answer(kind)
    command["content"]["response"] = "Do not scroll"
    command["content"]["todo"][0]["action"] = "Do not scroll"
    result = await run(setup, [command])
    assert result.explore_status == ExploreTaskStatus.ERROR
    mock_browser.drag_mouse.assert_not_awaited()
    mock_browser.scroll.assert_not_awaited()
    mock_browser.move_mouse.assert_not_awaited()


@pytest.fixture
def desktop(setup):
    setup.backend = "desktop"
    setup.settings.cu_grounded_explore = "enabled"
    return setup


@pytest.mark.parametrize("kind", ["scroll_down", "scroll_up"])
async def test_desktop_scroll_targets_pane_and_records_clamped_replay(
    desktop, mock_browser, kind
):
    desktop.settings.scroll_max_magnitude = 180
    mock_browser.screenshot.side_effect = [A, B]
    command = GroundedInput.model_validate(answer(kind)["content"]["input"])
    result = await desktop.action_agent.execute_tool_instruction(
        "Scroll the panel",
        test_context=desktop._tool_context("explore"),
        grounded=GroundedStep(command, A, "desktop", DEFAULT_GOOGLE_MODEL),
    )
    assert result.overall_success
    direction = kind.removeprefix("scroll_")
    mock_browser.move_mouse.assert_awaited_once_with(320, 240, steps=1)
    mock_browser.scroll.assert_awaited_once_with(direction, 180, origin=(320, 240))
    assert result.driver_actions == [
        {"type": "move", "x": 320, "y": 240},
        {"type": "scroll_by_pixels", "x": 0, "y": 180 if direction == "down" else -180},
    ]


@pytest.mark.parametrize(
    "kind", ["press_tab", "press_left", "press_right", "press_up", "press_down"]
)
async def test_single_desktop_key(desktop, mock_browser, kind):
    mock_browser.input_focus.return_value = (12,)
    mock_browser.screenshot.side_effect = [A, B]
    result = await run(desktop, [answer(kind), answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    key = kind.removeprefix("press_").title()
    mock_browser.press_key.assert_awaited_once_with(
        "Tab" if key == "Tab" else f"Arrow{key}"
    )


@pytest.mark.parametrize("focus", [[None], [(12,), None], [(12,), (31,)]])
async def test_unverified_or_changed_focus_blocks_key(desktop, mock_browser, focus):
    mock_browser.input_focus.side_effect = focus
    mock_browser.screenshot.return_value = A
    result = await run(desktop, [answer("press_tab")])
    assert result.explore_status == ExploreTaskStatus.ERROR
    mock_browser.press_key.assert_not_awaited()


@pytest.mark.parametrize("kind", ["press_tab", "scroll_down"])
async def test_desktop_navigation_limit(desktop, mock_browser, kind):
    mock_browser.input_focus.return_value = (12,)
    mock_browser.screenshot.return_value = A
    result = await run(desktop, [answer(kind) for _ in range(3)])
    assert result.explore_status == ExploreTaskStatus.STUCK, result.response
    assert mock_browser.press_key.await_count + mock_browser.scroll.await_count == 2


async def test_desktop_drag_preserves_drop_coordinates(desktop, mock_browser):
    mock_browser.screenshot.side_effect = [A, B]
    cmd = answer("drag")
    cmd["content"]["input"].update(end_x=700)
    result = await run(desktop, [cmd, answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.drag_mouse.assert_awaited_once_with(320, 240, 447, 48, steps=20)


@pytest.mark.parametrize(
    "kind,frame",
    [("drag", png(rect=(320, 48, 321, 49))), ("drag", TINY), ("scroll_up", TINY)],
)
async def test_check_pane_and_both_drag_endpoints(desktop, mock_browser, kind, frame):
    mock_browser.screenshot.return_value = frame
    result = await run(desktop, [answer(kind), answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.drag_mouse.assert_not_awaited()
    mock_browser.scroll.assert_not_awaited()
    mock_browser.move_mouse.assert_not_awaited()


@pytest.mark.parametrize("kind", ["press_tab", "scroll_down"])
@pytest.mark.parametrize("backend", ["mobile_adb", "mobile_ios"])
def test_desktop_only_actions_rejected_on_mobile(backend, kind):
    with pytest.raises(ValueError):
        GroundedInput.model_validate(answer(kind)["content"]["input"]).action(
            backend, (600, 900)
        )


def test_no_arbitrary_shortcut_or_empty_drag():
    for kind in ("press_enter", "press_ctrl+w", "press_escape", "press_delete"):
        with pytest.raises(ValidationError):
            GroundedInput.model_validate(answer(kind)["content"]["input"])
    with pytest.raises(ValueError):
        GroundedInput(kind="drag", x=0, y=0, end_x=0, end_y=0).action(
            "desktop", (640, 480)
        )


@pytest.mark.parametrize(
    "backend,keyboard",
    [
        ("mobile_adb", False),
        ("mobile_ios", False),
        ("desktop", False),
        ("desktop", True),
    ],
)
async def test_expose_only_supported_inputs(setup, mock_browser, backend, keyboard):
    setup.backend = backend
    setup.settings.cu_grounded_explore = "enabled"
    if keyboard:
        mock_browser.input_focus.return_value = (99,)
    await run(setup, [answer(terminal=True)])
    schema = setup.awareness_agent.call_model.call_args.kwargs["response_format"][
        "json_schema"
    ]["schema"]
    kinds = schema["properties"]["input"]["properties"]["kind"]["enum"]
    assert ("scroll_down" in kinds) == (backend == "desktop")
    assert ("back" in kinds) == (backend == "mobile_adb")
    assert ("press_tab" in kinds) == keyboard
    for kind in kinds:
        GroundedInput.model_validate(answer(kind)["content"]["input"])


@pytest.mark.parametrize(
    "size,point", [((1440, 900), (937, 560)), ((1200, 2640), (290, 1088))]
)
async def test_anthropic_uses_pixels_of_sent_image_and_checks_native_frame(
    setup, mock_browser, size, point
):
    import base64
    import io

    from PIL import Image

    from haindy.config.settings import DEFAULT_ANTHROPIC_MODEL

    setup.backend = "desktop" if size[0] > size[1] else "mobile_adb"
    setup.settings.cu_grounded_explore = "enabled"
    setup.settings.agent_provider = setup.settings.cu_provider = "anthropic"
    setup.awareness_agent.model = DEFAULT_ANTHROPIC_MODEL
    full = png(size=size)
    setup._take_screenshot_bytes.return_value = full
    mock_browser.get_viewport_size.return_value = size
    mock_browser.screenshot.side_effect = [full, png("green", size)]
    command = answer()
    command["content"]["input"].update(x=point[0], y=point[1], end_x=0, end_y=0)
    result = await run(setup, [command, answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    request = setup.awareness_agent.call_model.await_args_list[0].kwargs["messages"][0][
        "content"
    ]
    encoded = request[1]["image_url"].split(",")[1]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as sent:
        assert sent.size == ((1280, 800) if setup.backend == "desktop" else (582, 1280))
        assert f"{sent.width} by {sent.height}" in request[0]["text"]
        mock_browser.click.assert_awaited_once()
        for value, source, dest, actual in zip(
            point, sent.size, size, mock_browser.click.await_args.args, strict=True
        ):
            assert abs(value * (dest - 1) / (source - 1) - actual) <= 1.5


@pytest.mark.parametrize(
    "invalid",
    [{"x": 582}, {"y": 1280}, {"end_x": 582}, {"end_y": -1}, {"x": False}, {"y": 2.5}],
)
def test_anthropic_requires_in_frame_integer_pixels(invalid):
    cmd = answer()["content"]["input"]
    with pytest.raises(ValueError):
        GroundedInput.from_assessment(cmd | invalid, (582, 1280))


def test_anthropic_scales_both_ends_of_mobile_drag():
    raw = {"kind": "drag", "x": 290, "y": 1080, "end_x": 291, "end_y": 800}
    command = GroundedInput.from_assessment(raw, (582, 1280))
    action = command.action("mobile_adb", (1200, 2640))
    assert action["start_x"] == action["end_x"]
    assert abs(action["start_y"] - 2228) < 3
    assert abs(action["end_y"] - 1651) < 3
    assert raw["y"] == 1080


def text_decision(value="Old", desired="Field day"):
    step = answer("replace_text")
    step["content"]["input"]["text"] = desired
    step["content"]["focused_value"] = value
    return step


@pytest.mark.parametrize("old", ["Old", ""])
async def test_grounded_replace_and_verify(setup, mock_browser, old):
    mock_browser.screenshot.side_effect = [A, B, B, A]
    done = answer(terminal=True)
    done["content"]["focused_value"] = "Field day"
    done["content"]["observations"] = ["Saved name"]
    result = await run(
        setup, [answer(), text_decision(old), done], "Set the field to 'Field day'"
    )
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    assert result.observations == ["Visible UI", "Saved name"]
    if old:
        mock_browser.press_key.assert_awaited_once_with(
            "end+backspace+backspace+backspace"
        )
    else:
        mock_browser.press_key.assert_not_awaited()
    mock_browser.type_text.assert_awaited_once_with("Field day")
    mock_browser.click.assert_awaited_once()
    calls = setup.awareness_agent.call_model.await_args_list
    assert len(calls) == 3
    formats = [
        c.kwargs["response_format"]["json_schema"]["schema"]["properties"]
        for c in calls
    ]
    assert all("todo" not in f for f in formats)
    assert [
        "replace_text" in f["input"]["properties"]["kind"]["enum"] for f in formats
    ] == [False, True, False]


@pytest.mark.parametrize("reading", [None, "Field", "Field day "])
@pytest.mark.parametrize("terminal", [True, False])
async def test_replacement_blocks_save_and_false_pass(
    setup, mock_browser, reading, terminal
):
    mock_browser.screenshot.side_effect = [A, B, B, A]
    follow = answer(terminal=terminal)
    follow["content"]["focused_value"] = reading
    result = await run(
        setup, [answer(), text_decision(), follow], "Set name to 'Field day' and save"
    )
    assert result.explore_status == ExploreTaskStatus.STUCK
    assert "Cannot verify" in result.response
    mock_browser.click.assert_awaited_once()
    mock_browser.type_text.assert_awaited_once()
    assert result.screenshot_path


@pytest.mark.parametrize(
    "goal", ["Replace 'Field day' password", "Replace 'Other'", "Set text"]
)
async def test_replacement_requires_literal_from_nonsecret_goal(
    setup, mock_browser, goal
):
    mock_browser.screenshot.side_effect = [A, B]
    result = await run(setup, [answer(), text_decision()], goal)
    assert result.explore_status in {ExploreTaskStatus.STUCK, ExploreTaskStatus.ERROR}
    mock_browser.press_key.assert_not_awaited()
    mock_browser.type_text.assert_not_awaited()


async def test_reversal_cannot_turn_into_row_swipe(setup, mock_browser):
    up = answer("drag")
    down = answer("drag")
    down["content"]["input"].update(end_y=850, end_x=700)
    mock_browser.screenshot.side_effect = [A, B, B, A, A, B]
    result = await run(setup, [up, down, up, down])
    assert result.explore_status == ExploreTaskStatus.STUCK
    assert "reversals" in result.response
    assert mock_browser.drag_mouse.await_count == 3
    for call in mock_browser.drag_mouse.await_args_list[1:]:
        assert call.args[0] == call.args[2]
        assert abs(call.args[3] - call.args[1]) <= 39


@pytest.mark.parametrize("old", [None, "Field day"])
async def test_no_rewrite_when_focus_uncertain_or_already_correct(
    setup, mock_browser, old
):
    mock_browser.screenshot.side_effect = [A, B]
    result = await run(setup, [answer(), text_decision(old)], "Set to 'Field day'")
    assert result.explore_status == ExploreTaskStatus.STUCK
    mock_browser.press_key.assert_not_awaited()
    mock_browser.type_text.assert_not_awaited()


async def test_focus_change_after_planning_prevents_text(setup, mock_browser):
    mock_browser.screenshot.side_effect = [A, B, A]
    result = await run(
        setup, [answer(), text_decision(), answer(terminal=True)], "Set to 'Field day'"
    )
    assert result.explore_status == ExploreTaskStatus.STUCK
    assert "field changed" in result.response
    mock_browser.press_key.assert_not_awaited()
    mock_browser.type_text.assert_not_awaited()


async def test_replace_failure_never_repeats_or_saves(setup, mock_browser):
    mock_browser.screenshot.side_effect = [A, B, B, A]
    mock_browser.type_text.side_effect = OSError("partial input")
    result = await run(
        setup, [answer(), text_decision(), answer()], "Set to 'Field day', save"
    )
    assert result.explore_status == ExploreTaskStatus.ERROR
    mock_browser.type_text.assert_awaited_once()
    mock_browser.click.assert_awaited_once()
    assert setup.awareness_agent.call_model.await_count == 2


async def test_quoted_secret_never_offered_for_replacement(setup, mock_browser):
    setup.variables.set("CODE", "Field day", secret=True)
    mock_browser.screenshot.side_effect = [A, B]
    await run(setup, [answer(), answer(terminal=True)], "Set to '{{CODE}}'")
    args = setup.awareness_agent.call_model.call_args.kwargs
    assert "replace_text" not in str(args["response_format"])


async def test_cancel_after_clear_never_types(setup, mock_browser):
    mock_browser.press_key.side_effect = asyncio.CancelledError
    mock_browser.screenshot.return_value = A
    command = GroundedInput.model_validate(text_decision()["content"]["input"])
    with pytest.raises(asyncio.CancelledError):
        await setup.action_agent.execute_tool_instruction(
            "Replace with 'Field day'",
            test_context=setup._tool_context("explore"),
            grounded=GroundedStep(
                command, A, "mobile_adb", DEFAULT_GOOGLE_MODEL, focused_value="Old"
            ),
        )
    mock_browser.press_key.assert_awaited_once_with("end+backspace+backspace+backspace")
    mock_browser.type_text.assert_not_awaited()


async def test_replay_preserves_clear_before_typing(setup, mock_browser):
    from haindy.core.driver_actions import replay_driver_actions

    cmd = GroundedInput.model_validate(text_decision()["content"]["input"])
    mock_browser.screenshot.side_effect = [A, B]
    result = await setup.action_agent.execute_tool_instruction(
        "Replace with 'Field day'",
        test_context=setup._tool_context("explore"),
        grounded=GroundedStep(
            cmd, A, "mobile_adb", DEFAULT_GOOGLE_MODEL, focused_value="Old"
        ),
    )
    assert result.overall_success
    assert result.driver_actions == [
        {"type": "press_key", "keys": "end+backspace+backspace+backspace"},
        {"type": "type_text", "text": "Field day"},
    ]
    await replay_driver_actions(
        mock_browser, result.driver_actions, stabilization_wait_ms=0
    )
    assert mock_browser.press_key.await_count == 2
    assert mock_browser.type_text.await_count == 2


@pytest.mark.parametrize("point", [(500, 720), (80, 500)])
async def test_replacement_does_not_follow_moved_focus(setup, mock_browser, point):
    mock_browser.screenshot.side_effect = [A, B]
    replace = text_decision()
    replace["content"]["input"].update(x=point[0], y=point[1])
    result = await run(setup, [answer(), replace], "Set to 'Field day'")
    assert result.explore_status == ExploreTaskStatus.STUCK
    mock_browser.press_key.assert_not_awaited()
    mock_browser.type_text.assert_not_awaited()


async def test_scroll_reversal_handles_small_diagonal_without_reversing_row_swipes(
    setup, mock_browser
):
    forward = answer("drag")
    reverse = answer("drag")
    reverse["content"]["input"].update(end_y=850, end_x=700)
    row = answer("drag")
    row["content"]["input"].update(end_y=500, end_x=100)
    mock_browser.screenshot.side_effect = [A, B, B, A, A, B]
    result = await run(setup, [forward, reverse, row, answer(terminal=True)])
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED
    assert mock_browser.drag_mouse.call_args.args == (320, 240, 64, 240)
    assert mock_browser.drag_mouse.call_args.kwargs["steps"] == 18


@pytest.mark.parametrize("returns", [True, False])
async def test_caret_requires_exact_match_before_typing(setup, mock_browser, returns):
    blink = png(rect=(319, 219, 322, 261))
    frames = [blink, A, B] if returns else [blink, blink, blink]
    mock_browser.screenshot.side_effect = frames
    cmd = GroundedInput.model_validate(text_decision()["content"]["input"])
    result = await setup.action_agent.execute_tool_instruction(
        "Replace with 'Field day'",
        test_context=setup._tool_context("explore"),
        grounded=GroundedStep(
            cmd, A, "mobile_adb", DEFAULT_GOOGLE_MODEL, focused_value="Old"
        ),
    )
    assert mock_browser.screenshot.await_count == 3
    if returns:
        assert result.overall_success
        mock_browser.type_text.assert_awaited_once_with("Field day")
    else:
        assert result.terminal_failure_code == "stale_target"
        mock_browser.press_key.assert_not_awaited()
        mock_browser.type_text.assert_not_awaited()


async def test_new_viewport_keeps_month_context_and_stops_at_target(
    setup, mock_browser
):
    november = answer("drag")
    november["content"].update(
        observations=["November 20, 2026"], response="Scroll toward December"
    )
    december = answer("none", terminal=True)
    december["content"].update(
        observations=["December 20, 2026"], response="December 20 is visible"
    )
    mock_browser.screenshot.side_effect = [A, B]
    result = await run(setup, [november, december], "Find December 20, 2026")
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED
    assert result.observations == ["November 20, 2026", "December 20, 2026"]
    mock_browser.drag_mouse.assert_awaited_once()
    mock_browser.click.assert_not_awaited()
    prompt = setup.awareness_agent.call_model.call_args.kwargs["messages"][0][
        "content"
    ][0]["text"]
    assert "November 20, 2026" in prompt
    assert "Scroll toward December" in prompt


async def test_lost_provider_after_replace_never_retypes_or_saves(setup, mock_browser):
    mock_browser.screenshot.side_effect = [A, B, B, A]
    result = await run(
        setup,
        [answer(), text_decision(), ConnectionError("readback unavailable")],
        "Set to 'Field day', save",
    )
    assert result.explore_status == ExploreTaskStatus.ERROR
    mock_browser.type_text.assert_awaited_once_with("Field day")
    mock_browser.click.assert_awaited_once()


@pytest.mark.parametrize("provider", ["google", "openai", "anthropic"])
@pytest.mark.parametrize(
    "platform,backend,mode",
    [
        ("linux", "desktop", "auto"),
        ("linux", "mobile_adb", "auto"),
        ("linux", "desktop", "enabled"),
        ("darwin", "desktop", "enabled"),
        ("win32", "desktop", "enabled"),
        ("linux", "mobile_adb", "enabled"),
        ("darwin", "mobile_ios", "enabled"),
    ],
)
async def test_compact_replacement_across_surfaces(
    setup, mock_browser, monkeypatch, platform, backend, mode, provider
):
    """Use the provider's coordinate convention, then assert real driver calls."""
    monkeypatch.setattr("sys.platform", platform)
    setup.backend = backend
    setup.settings.cu_grounded_explore = mode
    setup.settings.agent_provider = setup.settings.cu_provider = provider
    setup.awareness_agent.model = setup.settings.get_provider_model(provider)
    mock_browser.input_focus.return_value = (42,)
    mock_browser.screenshot.side_effect = [A, B, B, A]
    tap = answer()
    replace = text_decision("Old name")
    done = answer("none", terminal=True)
    done["content"]["focused_value"] = "Field day"
    steps = [tap, replace, done]
    for step in steps:
        content = step["content"]
        del content["todo"], content["current_focus"]
        if provider == "anthropic":
            content["input"].update(x=320, y=240, end_x=0, end_y=0)
    result = await run(setup, steps, "Set name to 'Field day'")
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED, result.response
    mock_browser.type_text.assert_awaited_once_with("Field day")
    if backend == "desktop":
        mock_browser.press_key.assert_awaited_once_with(
            "cmd+a" if platform == "darwin" else "ctrl+a"
        )
    elif backend == "mobile_ios":
        mock_browser.press_key.assert_not_awaited()
        assert mock_browser.click.await_count == 2
        mock_browser.click.assert_awaited_with(320, 240, button="left", click_count=3)
    else:
        mock_browser.press_key.assert_awaited_once_with("end" + "+backspace" * 8)
    calls = setup.awareness_agent.call_model.await_args_list
    assert len(calls) == 3
    prompt = calls[1].kwargs["messages"][0]["content"][0]["text"]
    assert ("640 by 480" in prompt) == (provider == "anthropic")
    assert ("visible keyboard" in prompt) == (backend != "desktop")
    assert ("Use back only" in prompt) == (backend == "mobile_adb")
    assert ("scroll_down" in prompt) == (backend == "desktop")
    schemas = [
        c.kwargs["response_format"]["json_schema"]["schema"]["properties"]
        for c in calls
    ]
    assert all("todo" not in p for p in schemas)
    assert [
        "replace_text" in p["input"]["properties"]["kind"]["enum"] for p in schemas
    ] == [False, True, False]
    assert "focused_value" in schemas[-1]


@pytest.mark.parametrize(
    "focus,selected,typed",
    [
        ([None, None], False, False),
        ([(1,), (1,), (2,)], False, False),
        ([(1,), (1,), (1,), (2,)], True, False),
        ([(1,), (1,), (1,), (1,), (2,)], True, True),
    ],
)
async def test_desktop_replacement_requires_continuous_focus(
    desktop, mock_browser, focus, selected, typed
):
    mock_browser.input_focus.side_effect = focus
    mock_browser.screenshot.side_effect = [A, B, B, A]
    follow = answer()
    follow["content"]["focused_value"] = "Field day"
    result = await run(
        desktop, [answer(), text_decision(), follow], "Set to 'Field day' and save"
    )
    assert result.explore_status in {ExploreTaskStatus.STUCK, ExploreTaskStatus.ERROR}
    assert mock_browser.press_key.await_count == int(selected)
    assert mock_browser.type_text.await_count == int(typed)
    mock_browser.click.assert_awaited_once()
    if not focus[1]:
        assert "replace_text" not in str(
            desktop.awareness_agent.call_model.await_args_list[1].kwargs[
                "response_format"
            ]
        )


async def test_wheel_correction_stops_oscillation(desktop, mock_browser):
    mock_browser.screenshot.side_effect = [A, B, B, A, A, B]
    commands = [answer(name) for name in ("scroll_down", "scroll_up") * 2]
    result = await run(desktop, commands)
    assert result.explore_status == ExploreTaskStatus.STUCK
    assert "reversals" in result.response
    assert [c.args for c in mock_browser.scroll.await_args_list] == [
        ("down", 240),
        ("up", 120),
        ("down", 120),
    ]


async def test_desktop_drags_are_not_swipe_corrections(desktop, mock_browser):
    mock_browser.screenshot.side_effect = [A, B, B, A]
    reverse = answer("drag")
    reverse["content"]["input"].update(end_y=900, end_x=700)
    result = await run(
        desktop, [answer("drag"), reverse, answer("none", terminal=True)]
    )
    assert result.explore_status == ExploreTaskStatus.GOAL_REACHED
    assert mock_browser.drag_mouse.call_args.args == (320, 240, 447, 431)


def test_windows_focus_requires_unmodified_foreground_window(monkeypatch):
    import ctypes

    from haindy.windows.driver import WindowsDriver

    user = Mock()
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=user), raising=False)
    monkeypatch.setattr("sys.platform", "win32")
    user.GetAsyncKeyState.return_value = 0
    user.GetForegroundWindow.return_value = 0x123456789
    driver = WindowsDriver.__new__(WindowsDriver)
    assert driver.input_focus(False) == (0x123456789,)
    assert driver.input_focus(True) is None
    user.GetAsyncKeyState.side_effect = lambda key: 0x8000 if key == 17 else 0
    assert driver.input_focus(False) is None
    user.GetAsyncKeyState.side_effect = None
    user.GetForegroundWindow.return_value = 0
    assert driver.input_focus(False) is None


def test_mac_focus_matches_frontmost_app_and_window(monkeypatch):
    import sys

    from haindy.macos.driver import MacOSDriver

    appkit = Mock()
    appkit.NSWorkspace.sharedWorkspace.return_value.frontmostApplication.return_value.processIdentifier.return_value = 73
    quartz = Mock(
        kCGWindowLayer="layer",
        kCGWindowOwnerPID="pid",
        kCGWindowNumber="window",
        kCGEventFlagMaskShift=1,
        kCGEventFlagMaskControl=2,
        kCGEventFlagMaskAlternate=4,
        kCGEventFlagMaskCommand=8,
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=2,
    )
    quartz.CGEventSourceFlagsState.return_value = 0
    quartz.CGEventSourceButtonState.return_value = False
    quartz.CGWindowListCopyWindowInfo.return_value = [
        {"layer": 1},
        {"layer": 0, "pid": 73, "window": 120},
    ]
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    driver = MacOSDriver.__new__(MacOSDriver)
    assert driver.input_focus(False) == (73, 120)
    assert driver.input_focus(True) is None
    quartz.CGEventSourceFlagsState.return_value = 8
    assert driver.input_focus(False) is None
    quartz.CGEventSourceFlagsState.return_value = 0
    quartz.CGWindowListCopyWindowInfo.return_value = [
        {"layer": 0, "pid": 11, "window": 120}
    ]
    assert driver.input_focus(False) is None


@pytest.mark.parametrize("platform", ["macos", "windows"])
async def test_interrupting_select_all_releases_chord(platform, monkeypatch):
    from haindy.macos.input_handler import MacOSInputHandler
    from haindy.windows.input_handler import WindowsInputHandler

    handler_type, part = (
        (MacOSInputHandler, "cmd")
        if platform == "macos"
        else (WindowsInputHandler, "ctrl")
    )
    handler = handler_type.__new__(handler_type)
    handler.key_delay_ms = 5
    handler._keyboard = Mock()
    handler._resolve_key = lambda k: k
    monkeypatch.setattr(
        asyncio, "sleep", AsyncMock(side_effect=[None, asyncio.CancelledError])
    )
    with pytest.raises(asyncio.CancelledError):
        await handler.press_key(part + "+a")
    assert [c.args for c in handler._keyboard.release.call_args_list] == [
        ("a",),
        (part,),
    ]


async def test_ios_replay_selects_the_same_line_before_typing(setup, mock_browser):
    from haindy.core.driver_actions import replay_driver_actions

    setup.backend = "mobile_ios"
    setup.settings.cu_grounded_explore = "enabled"
    command = GroundedInput.model_validate(text_decision()["content"]["input"])
    mock_browser.screenshot.side_effect = [A, B]
    result = await setup.action_agent.execute_tool_instruction(
        "Replace with 'Field day'",
        test_context=setup._tool_context("explore"),
        grounded=GroundedStep(
            command, A, setup.backend, DEFAULT_GOOGLE_MODEL, focused_value="Old"
        ),
    )
    assert result.overall_success
    assert result.driver_actions == [
        {"type": "click", "x": 320, "y": 240, "button": "left", "click_count": 3},
        {"type": "wait", "duration_ms": 300},
        {"type": "type_text", "text": "Field day"},
    ]
    await replay_driver_actions(
        mock_browser, result.driver_actions, stabilization_wait_ms=0
    )
    assert mock_browser.click.await_count == 2
    assert mock_browser.type_text.await_count == 2
    mock_browser.press_key.assert_not_awaited()


async def test_ios_selection_failure_prevents_typing(setup, mock_browser):
    setup.backend = "mobile_ios"
    setup.settings.cu_grounded_explore = "enabled"
    mock_browser.screenshot.side_effect = [A, B, B, A]
    mock_browser.click.side_effect = [None, OSError("tap interrupted")]
    result = await run(
        setup, [answer(), text_decision(), answer()], "Set to 'Field day' then save"
    )
    assert result.explore_status == ExploreTaskStatus.ERROR
    mock_browser.type_text.assert_not_awaited()
    assert mock_browser.click.await_count == 2


@pytest.mark.parametrize("backend", ["desktop", "mobile_ios"])
async def test_compact_replacement_stops_on_partial_readback(
    setup, mock_browser, backend
):
    setup.backend = backend
    setup.settings.cu_grounded_explore = "enabled"
    mock_browser.input_focus.return_value = (1,)
    mock_browser.screenshot.side_effect = [A, B, B, A]
    save = answer()
    save["content"]["focused_value"] = "Old Field day"
    result = await run(
        setup, [answer(), text_decision(), save], "Set to 'Field day' then save"
    )
    assert result.explore_status == ExploreTaskStatus.STUCK
    assert "Cannot verify" in result.response
    mock_browser.type_text.assert_awaited_once_with("Field day")
    assert mock_browser.click.await_count == (1 if backend == "desktop" else 2)


@pytest.mark.parametrize("provider", ["google", "openai", "anthropic"])
def test_compact_opt_in_never_weakens_policy_or_mixed_roles(settings, provider):
    settings.agent_provider = settings.cu_provider = provider
    settings.cu_grounded_explore = "enabled"
    model = settings.get_provider_model(provider)
    assert eligible(settings, "mobile_ios", model)
    for update in (
        {"cu_grounded_explore": "disabled"},
        {"agent_provider": "openai-codex"},
        {"cu_safety_policy": "error"},
        {"actions_computer_tool_allowed_domains": ["local"]},
        {"actions_computer_tool_blocked_domains": ["local"]},
        {"actions_computer_tool_max_turns": 0},
    ):
        assert not eligible(settings.model_copy(update=update), "mobile_ios", model)
    assert not eligible(settings, "desktop", "another-model")
