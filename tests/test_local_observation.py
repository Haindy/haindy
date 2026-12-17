"""Clock-controlled freshness, readiness and cancellation checks."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from haindy.agents.computer_use.visual_state import encode_png
from haindy.config.settings import load_settings
from haindy.config.settings_file import flatten_settings_dict
from haindy.monitoring import loop_timing
from haindy.runtime.observation import Observation, ObsoleteFrame, activate, changed
from tests.benchmark_computer_use import exercise
from tests.computer_use_session_support import (
    make_session,
    openai_computer_call,
    openai_response,
)

pytest_plugins = ("tests.computer_use_session_support",)


def png(color="white", size=(640, 480), rect=None):
    image = Image.new("RGB", size, color)
    if rect:
        ImageDraw.Draw(image).rectangle(rect, fill="black")
    return encode_png(image)


A = png()
B = png("green")
TINY = png(rect=(317, 241, 318, 242))
POINT = (320, 240)


class Clock:
    def __init__(self):
        self.ms = 0

    def now(self):
        return self.ms / 1000

    async def sleep(self, seconds):
        self.ms += round(seconds * 1000)

    def owner(self, frame, **kwargs):
        async def read():
            return frame(self.ms)

        return Observation(
            read, surface=lambda: "local", clock=self.now, sleep=self.sleep, **kwargs
        )


def test_settings_and_pixel_filter():
    assert not load_settings({}).cu_local_observation
    settings = load_settings(
        {
            "HAINDY_CU_LOCAL_OBSERVATION": "true",
            "HAINDY_CU_OBSERVATION_TIMEOUT_MS": "3500",
        }
    )
    assert settings.cu_local_observation and settings.cu_observation_timeout_ms == 3500
    assert flatten_settings_dict(
        {"computer_use": {"local_observation": True, "observation_timeout_ms": 3500}}
    ) == {"cu_local_observation": True, "cu_observation_timeout_ms": 3500}
    assert changed(A, TINY, POINT)
    assert changed(A, png(size=(480, 640)))
    assert not changed(A, png(rect=(30, 180, 31, 200)), POINT)
    assert not changed(A, png(rect=(590, 4, 610, 10)), POINT)


@pytest.mark.parametrize(
    ("scenario", "outcome", "low", "high"),
    [
        ("instant", "stable", 400, 510),
        ("tiny", "stable", 400, 510),
        ("motion", "stable", 400, 510),
        ("dialog", "stable", 1000, 1200),
        ("late", "stable", 3900, 4300),
        ("loader", "timeout", 4900, 5000),
        ("same", "unchanged", 4900, 5000),
    ],
)
async def test_settling(scenario, outcome, low, high):
    clock = Clock()
    sent = False
    flash = png("orange")
    caret = png("green", rect=(8, 10, 9, 38))

    def frame(ms):
        if not sent or scenario == "same" or scenario == "late" and ms < 3500:
            return A
        if scenario == "tiny":
            return TINY
        if scenario == "motion" and ms % 200:
            return caret
        if scenario == "loader" or scenario == "dialog" and ms < 600:
            return flash if ms % 200 == 0 else A
        return B

    owner = clock.owner(frame)
    async with owner:
        before = await owner.sample()
        sent = True
        result = await owner.settle(before, POINT)
        assert result.outcome == outcome
        assert low <= clock.ms <= high
        assert result.frame.sequence > before.sequence
        assert all(f.sequence > before.sequence for f in owner.history)
        assert len(owner.history) <= 3
        if scenario == "late":
            assert result.frame.png == B
    assert not owner.history


async def test_edge_motion_tolerance_is_opt_in_and_never_ignores_target():
    edge = png(rect=(18, 80, 21, 340))
    owner = Clock().owner(lambda ms: edge)
    async with owner:
        _, stale = await owner.preflight(A, POINT)
        assert stale
        _, stale = await owner.preflight(A, POINT, allow_edge_motion=True)
        assert not stale
        _, stale = await owner.preflight(A, (20, 120), allow_edge_motion=True)
        assert stale


def test_distributed_edge_motion_has_a_total_area_limit():
    image = Image.new("RGB", (640, 480), "white")
    for x in range(10, 124, 30):
        ImageDraw.Draw(image).line((x, 0, x, 479), fill="black", width=5)
    assert changed(A, encode_png(image), POINT, allow_edge_motion=True)


async def test_late_capture_disconnect_and_new_owner():
    gate = asyncio.Event()
    started = asyncio.Event()
    device = "one"

    async def read():
        started.set()
        await gate.wait()
        return A

    release = Mock()
    owner = Observation(read, surface=lambda: device, release=release)
    for reason in ("invalidated", "disconnected"):
        started.clear()
        gate.clear()
        pending = asyncio.create_task(owner.fresh())
        await started.wait()
        if reason == "invalidated":
            owner.invalidate()
        else:
            device = "two"
        gate.set()
        with pytest.raises(ObsoleteFrame):
            await pending
        assert not owner.history
    assert release.call_count == 2
    await owner.close()
    with pytest.raises(ObsoleteFrame):
        await owner.fresh()
    new = Observation(read, surface=lambda: device)
    assert await new.fresh() == A


async def test_owner_rejects_foreign_frame_and_obsolete_orientation():
    clock = Clock()
    owner = clock.owner(lambda _: A)
    other = clock.owner(lambda _: A)
    async with owner, other:
        before = await owner.sample()
        await other.sample()
        with pytest.raises(ObsoleteFrame):
            await other.settle(before)
        owner.read = AsyncMock(return_value=png(size=(480, 640)))
        current, stale = await owner.preflight(A, POINT)
        assert stale and list(owner.history) == [current]


async def test_poll_cannot_steal_selected_frame():
    clock = Clock()
    source = AsyncMock(side_effect=[A, B, B, B, B, B, A])
    owner = Observation(
        source, surface=lambda: "desktop", clock=clock.now, sleep=clock.sleep
    )
    async with owner:
        before = await owner.sample()
        poll = asyncio.create_task(owner.fresh())
        await asyncio.sleep(0)
        assert not poll.done()
        with pytest.raises(ObsoleteFrame, match="pending"):
            await asyncio.create_task(owner.fresh())
        chosen = await owner.settle(before)
        assert chosen.frame.png == B
    assert await poll == A
    assert chosen.frame.png == B


async def test_close_cancels_wait_and_releases_worker():
    waiting = asyncio.Event()

    async def sleep(_):
        waiting.set()
        await asyncio.Event().wait()

    release = Mock()
    owner = Observation(
        AsyncMock(return_value=A), surface=lambda: "x11", sleep=sleep, release=release
    )

    async def run():
        async with owner:
            await owner.settle(await owner.sample())

    pending = asyncio.create_task(run())
    await waiting.wait()
    await owner.close()
    with pytest.raises(asyncio.CancelledError):
        await pending
    release.assert_called_once()
    assert not owner.history


async def test_failed_probe_falls_back_only_before_input():
    driver = SimpleNamespace(observation=None)
    release = Mock()
    owner = Observation(
        AsyncMock(side_effect=OSError("lost device")),
        surface=lambda: "test",
        release=release,
    )
    await activate(driver, owner)
    assert driver.observation is None
    release.assert_called_once()


async def test_command_deadline_bounds_mobile_sampling():
    clock = Clock()
    owner = clock.owner(lambda _: A, mobile=True)
    async with owner:
        before = await owner.sample()
        with loop_timing.Command("act"):
            loop_timing.set_deadline(1)
            result = await owner.settle(before)
        assert result.outcome == "unchanged"
        assert 890 <= clock.ms <= 900
        assert result.frame.sequence <= 4


@pytest.mark.parametrize("provider", ["google", "anthropic", "openai"])
async def test_provider_uses_only_selected_evidence(
    provider, tmp_path, monkeypatch, session_settings, mock_browser, mock_client
):
    row = await exercise(
        "act",
        "toggle",
        provider,
        tmp_path,
        monkeypatch,
        session_settings,
        mock_browser,
        mock_client,
        adaptive=True,
    )
    assert row["correct"] and row["observation"] == "stable"
    assert row["cu_requests"] == (2 if provider == "anthropic" else 1)
    assert row["images"] == {"google": 1, "anthropic": 3, "openai": 0}[provider]
    assert row["requested_ms"] < 1000
    assert row["inputs"] == 1


@pytest.mark.parametrize(
    ("mode", "scenario"),
    [
        ("act", "planning-change"),
        ("act", "late-load"),
        ("act", "modal"),
        ("batch", "failed-save"),
        ("explore", "observe-click"),
        ("test", "toggle"),
        ("replay", "warm"),
        ("replay", "cold"),
        ("replay", "capture-failure"),
        ("replay", "delayed-navigation"),
        ("act", "cancel"),
        ("act", "disconnect"),
        ("act", "capture-failure"),
    ],
)
async def test_observed_paths(
    mode, scenario, tmp_path, monkeypatch, session_settings, mock_browser, mock_client
):
    row = await exercise(
        mode,
        scenario,
        "openai",
        tmp_path,
        monkeypatch,
        session_settings,
        mock_browser,
        mock_client,
        adaptive=True,
    )
    assert row["duplicates"] == row["wrong_inputs"] == 0
    if scenario == "planning-change":
        assert row["observation"] == "stale_target"
        assert row["status"] == "failure" and row["inputs"] == 0
    else:
        assert row["correct"], row
    if scenario == "warm":
        assert row["requested_ms"] < 3000 and row["cu_requests"] == 0


async def test_observed_explicit_wait_and_pointer_move(
    mock_client, mock_browser, session_settings
):
    clock = Clock()
    mock_browser.observation = clock.owner(lambda _: A)
    mock_browser.screenshot.return_value = A
    session_settings.actions_computer_tool_stabilization_wait_ms = 2000
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
    )
    mock_client.responses.create.return_value = openai_response(
        "one",
        [
            openai_computer_call(
                "tool",
                [
                    {"type": "wait", "duration_ms": 1234},
                    {"type": "move", "x": 320, "y": 240},
                ],
            )
        ],
    )
    result = await session.run("wait then move", A, {}, stop_after_actions=True)
    mock_browser.wait.assert_awaited_once_with(1234)
    assert clock.ms == 0
    assert result.actions[-1].metadata["observation"] == "fresh"
    assert result.final_artifact_frame.image_bytes == A


@pytest.mark.parametrize("reason", ["resize", "different_device", "stale"])
async def test_preflight_halts_whole_batch_then_accepts_fresh_plan(
    reason, mock_client, mock_browser, session_settings
):
    clock = Clock()
    device = "one"
    current = (
        png(size=(480, 640)) if reason == "resize" else B if reason == "stale" else A
    )
    mock_browser.observation = Observation(
        AsyncMock(side_effect=lambda: current),
        surface=lambda: device,
        clock=clock.now,
        sleep=clock.sleep,
    )
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
    )
    clicks = [
        {"type": "click", "x": 100, "y": 100},
        {"type": "click", "x": 110, "y": 100},
    ]

    async def plan(**kwargs):
        nonlocal device
        if reason == "different_device":
            device = "two"
        return openai_response("one", [openai_computer_call("tool", clicks)])

    mock_client.responses.create.side_effect = plan
    result = await session.run("click", A, {}, stop_after_actions=True)
    if reason == "different_device":
        assert result.terminal_failure_code == "post_action_evidence_failed"
        assert result.final_artifact_frame is None
        mock_browser.observation.read.assert_not_awaited()
    else:
        assert result.terminal_failure_code == "stale_target"
        assert result.final_artifact_frame.image_bytes == current
    mock_browser.click.assert_not_awaited()
    mock_client.responses.create.side_effect = None
    mock_client.responses.create.return_value = openai_response(
        "two", [openai_computer_call("tool", {"type": "click", "x": 200, "y": 200})]
    )
    result = await session.run("new action", current, {}, stop_after_actions=True)
    assert result.terminal_failure_code is None
    mock_browser.click.assert_awaited_once()


@pytest.mark.parametrize("source", ["android", "ios"])
async def test_mobile_sampling_uses_only_stdout_and_adjusts_orientation(source):
    from haindy.mobile.driver import MobileDriver
    from haindy.mobile.ios_driver import IOSDriver

    portrait = png(size=(480, 640))
    read = AsyncMock(
        side_effect=[SimpleNamespace(stdout=A), SimpleNamespace(stdout=portrait)]
    )
    if source == "android":
        driver = MobileDriver()
        driver.adb.run_adb = read
    else:
        driver = IOSDriver(idb_client=SimpleNamespace(run_idb=read, udid="device"))
    driver._started = True
    driver.observation = Observation(
        driver.read_frame, surface=lambda: source, mobile=True
    )
    assert await driver.screenshot() == A
    assert await driver.screenshot() == portrait
    assert driver._last_screenshot_size == (480, 640)
    if source == "ios":
        read.assert_awaited_with("screenshot", "-")
    else:
        read.assert_awaited_with("exec-out", "screencap", "-p")
    await driver.stop()
    assert driver.observation is None


@pytest.mark.parametrize("name", ["adb", "idb"])
async def test_cancellation_reaps_mobile_capture(monkeypatch, name):
    from haindy.mobile.adb_client import ADBClient
    from haindy.mobile.idb_client import IDBClient

    started = asyncio.Event()
    calls = 0

    async def communicate():
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await asyncio.Event().wait()
        return b"", b""

    process = SimpleNamespace(returncode=None, kill=Mock(), communicate=communicate)
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(return_value=process)
    )
    client = ADBClient() if name == "adb" else IDBClient()
    pending = asyncio.create_task(client.run_command([name, "screenshot"]))
    await started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    process.kill.assert_called_once()
    assert calls == 2


async def test_x11_worker_released_on_success_and_failure(monkeypatch):
    import threading

    from haindy.linux.screen_capture import X11Source

    def grab():
        assert threading.current_thread().name.startswith("haindy-x11")
        return A

    source = X11Source(Mock())
    owner = Observation(source.read, surface=lambda: "display", release=source.close)
    monkeypatch.setattr(source, "_grab", grab)
    async with owner:
        for _ in range(8):
            await owner.sample()
        assert len(owner.history) == 3
    assert source._pool is None and not owner.history
    monkeypatch.setattr(source, "_grab", Mock(side_effect=RuntimeError("disconnected")))
    with pytest.raises(RuntimeError, match="disconnected"):
        await owner.fresh()
    assert source._pool is None and not owner.history
    assert not any(t.name.startswith("haindy-x11") for t in threading.enumerate())


@pytest.mark.parametrize("adaptive", [False, True])
async def test_replay_does_not_repeat_uncertain_click(
    monkeypatch, mock_browser, adaptive
):
    from haindy.core.types import StepResult, TestStatus
    from haindy.runtime.execution_replay_service import (
        ExecutionReplayService,
        ReplayExecutionRequest,
    )
    from tests.support_test_runner import _build_test_case

    _, case, step = _build_test_case()
    step.action = "Click"
    clock = Clock()
    if adaptive:
        mock_browser.observation = clock.owner(lambda _: A)
    mock_browser.click.side_effect = OSError("lost device")
    settings = SimpleNamespace(
        enable_execution_replay_cache=True,
        actions_computer_tool_action_timeout_seconds=1,
    )
    service = ExecutionReplayService(settings, mock_browser, Mock(), Mock())
    monkeypatch.setattr(
        service,
        "execution_replay_key",
        AsyncMock(return_value=SimpleNamespace(step="test")),
    )
    monkeypatch.setattr(
        service,
        "lookup",
        Mock(
            return_value=SimpleNamespace(
                actions=[{"type": "click", "x": 100, "y": 100}]
            )
        ),
    )
    request = ReplayExecutionRequest(
        step=step,
        test_case=case,
        step_result=StepResult.model_construct(
            status=TestStatus.IN_PROGRESS,
            actions_performed=[],
            screenshot_before="before",
        ),
        screenshot_before=A,
        execution_history=[],
        next_test_case=None,
        current_test_plan_name="demo",
        current_runtime_environment="desktop",
        plan_cache_key="key",
        plan_fingerprint="plan",
        capture_replay_screenshot=AsyncMock(),
        save_selected=Mock(),
        verify_expected_outcome=AsyncMock(),
        coerce_model_bool=bool,
    )
    result = await service.try_execution_replay(request)
    assert result and not result.fallback_to_cu
    assert result.actions_performed[0]["terminal_failure_code"] == "dispatch_uncertain"
    assert result.actions_performed[0]["driver_actions"] == []
    assert request.step_result.status == TestStatus.FAILED
    assert request.step_result.evidence_failed
    mock_browser.click.assert_awaited_once()
    request.verify_expected_outcome.assert_not_awaited()


@pytest.mark.parametrize("returns", [True, False])
async def test_caret_observation_rechecks_only_before_edit(returns):
    blink = png(rect=(319, 219, 322, 261))
    frames = iter([blink, blink, A if returns else blink, blink])
    owner = Clock().owner(lambda ms: next(frames))
    async with owner:
        _, stale = await owner.preflight(A, POINT)
        assert stale
        _, stale = await owner.preflight(A, POINT, recheck_caret=True)
        assert stale is not returns


async def test_desktop_caret_samples_span_a_blink_cycle():
    clock = Clock()
    blink = png(rect=(319, 219, 320, 244))
    owner = clock.owner(lambda ms: blink if ms < 500 else A)
    async with owner:
        _, stale = await owner.preflight(A, POINT, recheck_caret=True)
        assert not stale
        assert clock.ms == 500
