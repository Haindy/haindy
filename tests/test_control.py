"""Direct navigation, interrupted provider responses and input ownership."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from haindy.agents.action_agent import ActionAgent
from haindy.agents.computer_use import ComputerUseExecutionError
from haindy.agents.computer_use.primitives import authorize, parse_primitive
from haindy.agents.computer_use.transports import (
    OpenAIResponsesWebSocketTransport,
    ResponseStreamError,
)
from haindy.config.settings import load_settings
from haindy.config.settings_file import flatten_settings_dict
from haindy.linux.driver import DesktopDriver
from haindy.linux.virtual_input import VirtualInput
from haindy.monitoring import loop_timing
from tests.benchmark_computer_use import exercise
from tests.computer_use_session_support import (
    DummyResponse,
    anthropic_member_call,
    make_anthropic_client,
    make_google_client,
    make_session,
    openai_computer_call,
    openai_response,
)
from tests.realtime_pilot import CONTEXT, META
from tests.test_local_observation import A, B, Clock

pytest_plugins = ("tests.computer_use_session_support",)


def test_settings_and_grammar():
    assert not load_settings({}).cu_local_primitives
    assert load_settings({"HAINDY_CU_LOCAL_PRIMITIVES": "true"}).cu_local_primitives
    assert flatten_settings_dict({"computer_use": {"local_primitives": True}}) == {
        "cu_local_primitives": True
    }
    assert parse_primitive("Press Tab", 500) == {"type": "keypress", "keys": ["tab"]}
    assert parse_primitive("Scroll up 500 pixels", 500)["direction"] == "up"


@pytest.mark.parametrize(
    "text",
    [
        "press",
        "press Enter",
        "press ctrl+tab",
        "press Shift",
        "press tab and save",
        "press tab in Editor",
        "press {{KEY}}",
        "press tab\n",
        "Press  tab",
        "scroll up",
        "scroll up 0 pixels",
        "scroll up 501 pixels",
        "scroll down 100px",
        "scroll down -1 pixels",
        "scroll down ２００ pixels",
        "type passphrase",
        "press tab if active",
    ],
)
def test_nonliteral_goals_are_planned(text):
    assert parse_primitive(text, 500) is None


@pytest.mark.parametrize(
    "scenario,secret_key",
    [("press-tab", False), ("scroll-down", False), ("press-tab", True)],
)
@pytest.mark.parametrize("local,adaptive", [(True, True), (True, False), (False, True)])
async def test_real_act_handler(
    scenario,
    secret_key,
    local,
    adaptive,
    tmp_path,
    monkeypatch,
    session_settings,
    mock_browser,
    mock_client,
):
    row = await exercise(
        "act",
        scenario,
        "openai",
        tmp_path,
        monkeypatch,
        session_settings,
        mock_browser,
        mock_client,
        adaptive=adaptive,
        local=local,
        secret_key=secret_key,
    )
    assert row["correct"] and row["inputs"] == 1 and row["image"] == "B"
    direct = local and adaptive and not secret_key
    assert row["cu_requests"] == (0 if direct else 1)
    if direct:
        assert row["route"] == "local" and row["images"] == 0


@pytest.fixture
def local_session(mock_browser, session_settings, mock_client):
    session_settings.cu_local_primitives = True
    session_settings.cu_local_observation = True
    clock = Clock()
    mock_browser.observation = clock.owner(lambda _: A)
    mock_browser.input_focus = Mock(return_value=(123,))
    return make_session(
        mock_browser=mock_browser,
        session_settings=session_settings,
        mock_client=mock_client,
    )


def test_restricted_context_stays_with_planner(
    local_session, mock_browser, session_settings
):
    for override in [
        {"literal_act": False},
        {"interaction_mode": "observe_only"},
        {"automation_backend": "mobile_adb"},
        {"tool_mode_command": "explore"},
    ]:
        assert (
            authorize(
                "press tab", mock_browser, session_settings, {**CONTEXT, **override}
            )
            is None
        )
    session_settings.cu_safety_policy = "auto_deny"
    assert authorize("press tab", mock_browser, session_settings, CONTEXT) is None
    session_settings.cu_safety_policy = "auto_approve"
    session_settings.actions_computer_tool_allowed_domains = ["example.com"]
    assert authorize("press tab", mock_browser, session_settings, CONTEXT) is None


@pytest.mark.parametrize(
    "risk", ["changed", "missing", "late", "policy", "screen", "deadline", "owner"]
)
async def test_local_checks_before_dispatch(
    risk, local_session, mock_browser, mock_client, session_settings
):
    if risk == "missing":
        mock_browser.input_focus.return_value = None
    cmd = authorize("press tab", mock_browser, session_settings, CONTEXT)
    meta = dict(META)
    if risk == "changed":
        mock_browser.input_focus.return_value = (888,)
    if risk == "late":
        mock_browser.input_focus.side_effect = [(123,), (888,)]
    if risk == "policy":
        meta["interaction_mode"] = "observe_only"
    if risk == "screen":
        mock_browser.observation.read = AsyncMock(return_value=B)
    if risk == "owner":
        mock_browser.observation = Clock().owner(lambda _: A)
    with loop_timing.Command("act"):
        if risk == "deadline":
            loop_timing.set_deadline(0)
        result = await local_session.run_primitive(cmd, A, meta)
    assert result.terminal_status == "failed"
    mock_browser.press_key.assert_not_awaited()
    mock_client.responses.create.assert_not_awaited()


async def test_local_missing_evidence_preserves_driver_record(
    local_session, mock_browser, mock_client, session_settings
):
    mock_browser.observation.read = AsyncMock(side_effect=[A, OSError()])
    cmd = authorize("press tab", mock_browser, session_settings, CONTEXT)
    result = await local_session.run_primitive(cmd, A, META)
    assert result.terminal_failure_code == "post_action_evidence_failed"
    assert result.final_artifact_frame is None
    assert ActionAgent._extract_driver_actions(result.actions) == [
        {"type": "press_key", "keys": "tab"}
    ]
    mock_browser.press_key.assert_awaited_once_with("Tab")
    mock_client.responses.create.assert_not_awaited()


@pytest.mark.parametrize(
    "risk",
    [
        "incomplete",
        "malformed",
        "duplicate",
        "failed",
        "changed",
        "disconnect",
        "delayed",
    ],
)
async def test_bad_stream_never_falls_back_to_input(
    risk, local_session, mock_client, mock_browser, session_settings
):
    session_settings.openai_cu_transport = "responses_websocket"
    transport = OpenAIResponsesWebSocketTransport(
        client=mock_client, timeout_seconds=0.1
    )
    first = openai_computer_call("tool", {"type": "click", "x": 10, "y": 20})
    opening = {"type": "response.created", "response": {"id": "a"}}
    item = {"type": "response.output_item.done", "item": first}
    final = {
        "type": "response.completed",
        "response": {"id": "a", "status": "completed", "output": [first]},
    }
    events = [opening, {"type": "response.output_item.added", "item": first}, item]
    if risk == "incomplete":
        final["response"]["status"] = "incomplete"
    elif risk == "changed":
        final["response"]["output"] = [
            openai_computer_call("tool", {"type": "keypress", "keys": ["tab"]})
        ]
    elif risk == "duplicate":
        events.append(item)
    elif risk == "failed":
        final = {"type": "response.failed"}
    elif risk == "delayed":
        final["response"]["id"] = "stale"
    socket = AsyncMock()
    socket.recv.side_effect = [json.dumps(e) for e in events] + [
        {"disconnect": ConnectionError(), "malformed": "{"}.get(risk, json.dumps(final))
    ]
    transport._socket = socket
    local_session._openai_transport = transport
    with pytest.raises(ResponseStreamError):
        await local_session.run("click", A, {})
    socket.close.assert_awaited_once()
    socket.send.assert_awaited_once()
    mock_client.responses.create.assert_not_awaited()
    mock_browser.click.assert_not_awaited()
    mock_browser.press_key.assert_not_awaited()


async def test_stream_cancellation_discards_partial_output(
    local_session, mock_client, mock_browser
):
    transport = OpenAIResponsesWebSocketTransport(client=mock_client, timeout_seconds=5)
    socket = AsyncMock()
    started = asyncio.Event()

    async def stalled():
        started.set()
        await asyncio.Event().wait()

    socket.recv.side_effect = stalled
    transport._socket = socket
    local_session._openai_transport = transport
    task = asyncio.create_task(local_session.run("click", A, {}))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    socket.close.assert_awaited_once()
    mock_browser.click.assert_not_awaited()
    assert transport._socket is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"type": "click", "x": 27},
        {"type": "type", "text": 5},
        {"type": "bogus"},
    ],
)
async def test_malformed_tail_stops_entire_batch(
    bad, local_session, mock_client, mock_browser
):
    call = openai_computer_call("id", [{"type": "click", "x": 1, "y": 2}, bad])
    mock_client.responses.create.return_value = openai_response("r", [call])
    result = await local_session.run("click", A, {})
    assert result.terminal_failure_code == "incomplete_computer_call"
    mock_browser.click.assert_not_awaited()


@pytest.mark.parametrize("problem", ["no_status", "ambiguous"])
async def test_invalid_call_cannot_deliver_input(
    problem, local_session, mock_client, mock_browser
):
    click = {"type": "click", "x": 1, "y": 2}
    call = openai_computer_call("id", click)
    if problem == "ambiguous":
        call.update(actions=[], action=click)
    else:
        call.pop("status")
    mock_client.responses.create.return_value = openai_response("r", [call])
    result = await local_session.run("click", A, {})
    assert result.terminal_failure_code == "incomplete_computer_call"
    mock_browser.click.assert_not_awaited()


async def test_repeated_id_cannot_deliver_second_input(
    local_session, mock_client, mock_browser
):
    call = openai_computer_call("same", {"type": "click", "x": 1, "y": 2})
    mock_client.responses.create.side_effect = [
        openai_response("r1", [call]),
        openai_response("r2", [call]),
    ]
    result = await local_session.run("click", A, {})
    assert result.terminal_failure_code == "incomplete_computer_call"
    mock_browser.click.assert_awaited_once()


async def test_mid_batch_stop_never_dispatches_tail(
    local_session, mock_client, mock_browser
):
    started = asyncio.Event()

    async def wait(_):
        started.set()
        await asyncio.Event().wait()

    mock_browser.observation.sleep = wait
    call = openai_computer_call(
        "id", [{"type": "keypress", "keys": ["tab"]}, {"type": "click", "x": 1, "y": 2}]
    )
    mock_client.responses.create.return_value = openai_response("r", [call])
    task = asyncio.create_task(local_session.run("click", A, {}))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    mock_browser.press_key.assert_awaited_once()
    mock_browser.click.assert_not_awaited()
    assert not mock_browser.observation.history


@pytest.mark.parametrize("action", ["drag", "click", "key"])
async def test_stop_releases_native_inputs(monkeypatch, action):
    pytest.importorskip("evdev")
    start = asyncio.Event()

    async def sleep(_):
        start.set()
        await asyncio.Event().wait()

    device = Mock()
    driver = VirtualInput(viewport=(1024, 768), uinput_device=device)
    monkeypatch.setattr(driver, "_interpolated_move", AsyncMock())
    monkeypatch.setattr(asyncio, "sleep", sleep)
    if action == "key":
        operation = driver.press_key("ctrl+Tab")
    elif action == "click":
        operation = driver.click(0, 0, modifiers=["ctrl"])
    else:
        operation = driver.drag((0, 0), (50, 50), steps=20)
    task = asyncio.create_task(operation)
    await asyncio.wait_for(start.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    keys = {}
    for call in device.write.call_args_list:
        event, code, value = call.args
        if event == 1:
            keys[code] = value
    assert keys and not any(keys.values())


@pytest.mark.parametrize("provider", ["google", "anthropic"])
@pytest.mark.parametrize("reason", ["duplicate", "malformed", "failed"])
async def test_other_provider_batch_fails_before_first_input(
    provider, reason, mock_client, mock_browser, session_settings
):
    session_settings.cu_provider = provider
    session_settings.vertex_api_key = "fixture"
    session_settings.anthropic_api_key = "fixture"
    second = "first" if reason == "duplicate" else "second"
    if provider == "google":
        calls = [
            {
                "type": "function_call",
                "id": name,
                "name": "click",
                "arguments": {"x": 12, "y": 24},
            }
            for name in ("first", second)
        ]
        if reason == "malformed":
            calls[1]["arguments"] = "{"
        reply = {
            "id": "a",
            "steps": calls,
            "status": "failed" if reason == "failed" else "requires_action",
        }
    else:
        calls = [
            anthropic_member_call(name, "left_click", {"coordinate": [12, 24]})
            for name in ("first", second)
        ]
        if reason == "malformed":
            calls[1]["input"] = "{"
        reply = DummyResponse(
            {
                "id": "a",
                "content": calls,
                "stop_reason": "max_tokens" if reason == "failed" else "tool_use",
            }
        )
    create = AsyncMock(return_value=reply)
    session = make_session(
        mock_browser=mock_browser,
        session_settings=session_settings,
        mock_client=mock_client,
        provider=provider,
        google_client=make_google_client(interactions_create_mock=create),
        anthropic_client=make_anthropic_client(create),
    )
    if reason == "malformed":
        with pytest.raises(ComputerUseExecutionError, match="Malformed"):
            await session.run("click", A, {})
    else:
        result = await session.run("click", A, {})
        assert result.terminal_failure_code == "incomplete_computer_call"
    mock_browser.click.assert_not_awaited()


@pytest.mark.parametrize(
    "args", [("mousemove", "--sync", "2", "2"), ("click", "--repeat", "6", "5")]
)
async def test_stop_reaps_blocked_xdotool(monkeypatch, args):
    started, exited = asyncio.Event(), asyncio.Event()

    async def communicate():
        started.set()
        await exited.wait()
        return b"", b""

    driver = VirtualInput(viewport=(1024, 768), uinput_device=Mock())
    driver._xdotool_binary = "xdotool"
    process = Mock(communicate=communicate, kill=exited.set)
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(return_value=process)
    )
    async with asyncio.timeout(2):
        task = asyncio.create_task(driver._run_xdotool(*args))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert exited.is_set()


def test_x11_focus_binds_keyboard_and_wheel_target(monkeypatch, tmp_path):
    display = pytest.importorskip("Xlib.display")
    x = pytest.importorskip("Xlib.X")
    monkeypatch.setenv("DISPLAY", ":fixture")
    driver = DesktopDriver(tmp_path, tmp_path / "cache.json")
    connection = Mock()
    monkeypatch.setattr(display, "Display", Mock(return_value=connection))
    root = connection.screen.return_value.root
    root.id = 1
    window = connection.get_input_focus.return_value.focus
    window.id = 42
    window.query_tree.return_value.parent = root
    window.get_geometry.return_value.width = 800
    window.get_geometry.return_value.height = 600
    pointer = root.query_pointer.return_value
    pointer.same_screen = True
    pointer.mask = x.LockMask | x.Mod2Mask
    pointer.child = window
    pointer.root_x = 10
    pointer.root_y = 20
    inside = window.query_pointer.return_value
    inside.win_x, inside.win_y = 10, 20
    inside.child.id = 7
    assert driver.input_focus(False) == (42,)
    assert driver.input_focus(True) == (42, 10, 20, 7)
    inside.win_x = 800
    assert driver.input_focus(True) is None
    inside.win_x = 10
    pointer.child = Mock()
    assert driver.input_focus(True) is None
    for bit in (x.ControlMask, x.ShiftMask, x.Mod1Mask, x.Button1Mask):
        pointer.mask = bit
        assert driver.input_focus(False) is None
    pointer.mask = 0
    connection.get_input_focus.return_value.focus = x.PointerRoot
    assert driver.input_focus(False) is None
    assert connection.close.call_count == 9
    monkeypatch.setenv("DISPLAY", ":other")
    assert driver.input_focus(False) is None
