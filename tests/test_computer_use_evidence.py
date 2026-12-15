"""Cross-layer checks from real session execution through CLI evidence."""

import pytest

from tests.benchmark_computer_use import exercise

pytest_plugins = ("tests.computer_use_session_support",)


@pytest.mark.parametrize(
    ("mode", "scenario", "provider", "captures", "requests", "wait_ms"),
    [
        ("act", "observe-click", "openai", 3, 2, 2000),
        ("explore", "observe-click", "openai", 4, 2, 2000),
        ("act", "toggle", "openai", 2, 1, 2000),
        ("act", "toggle", "google", 2, 1, 2000),
        ("act", "toggle", "anthropic", 2, 2, 2000),
        ("act", "no-op", "openai", 2, 1, 2000),
        ("act", "text-save", "openai", 3, 1, 4000),
        ("act", "capture-failure", "openai", 3, 2, 2000),
        ("explore", "capture-failure", "openai", 4, 2, 2000),
        ("test", "capture-failure", "openai", 5, 2, 4000),
        ("batch", "capture-failure", "openai", 4, 2, 4000),
        ("replay", "capture-failure", "openai", 3, 0, 4000),
        ("batch", "failed-save", "openai", 3, 2, 4000),
        ("replay", "delayed-navigation", "openai", 4, 0, 6000),
        ("act", "cancel", "openai", 1, 1, 0),
        ("act", "disconnect", "openai", 1, 1, 0),
    ],
)
async def test_promoted_evidence(
    mode,
    scenario,
    provider,
    captures,
    requests,
    wait_ms,
    tmp_path,
    monkeypatch,
    session_settings,
    mock_browser,
    mock_client,
):
    row = await exercise(
        mode,
        scenario,
        provider,
        tmp_path,
        monkeypatch,
        session_settings,
        mock_browser,
        mock_client,
    )
    if scenario == "observe-click":
        assert row["last_turn_matches"]
        if mode == "explore":
            assert row["assessment_matches"]
        assert row["image"] == "B"
    assert row["correct"], row
    assert (row["captures"], row["cu_requests"], row["requested_ms"]) == (
        captures,
        requests,
        wait_ms,
    )


def test_evidence_settings() -> None:
    from haindy.config.settings import load_settings
    from haindy.config.settings_file import flatten_settings_dict

    defaults = load_settings({})
    assert defaults.actions_computer_tool_stabilization_wait_ms == 2000
    assert defaults.openai_cu_initial_screenshot is False
    overrides = load_settings(
        {
            "HAINDY_ACTIONS_COMPUTER_TOOL_STABILIZATION_WAIT_MS": "1000",
            "HAINDY_OPENAI_CU_INITIAL_SCREENSHOT": "true",
        }
    )
    assert overrides.actions_computer_tool_stabilization_wait_ms == 1000
    assert overrides.openai_cu_initial_screenshot
    assert flatten_settings_dict({"computer_use": {"openai_initial_screenshot": True}})[
        "openai_cu_initial_screenshot"
    ]


async def test_late_capture_cannot_replace_new_action(
    mock_client, mock_browser, session_settings
):
    import asyncio

    from haindy.core.enhanced_types import ComputerToolTurn
    from tests.computer_use_session_support import make_session

    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
    )
    started, release = asyncio.Event(), asyncio.Event()

    async def capture():
        if not started.is_set():
            started.set()
            await release.wait()
            return b"before"
        return b"after"

    mock_browser.screenshot.side_effect = capture
    old = ComputerToolTurn(call_id="batch", action_type="screenshot")
    current = ComputerToolTurn(
        call_id="batch", action_type="click", parameters={"x": 1, "y": 2}
    )
    pending = asyncio.create_task(session._execute_tool_action(old, {}, 1))
    await started.wait()
    await session._execute_tool_action(current, {}, 2)
    release.set()
    await pending
    assert "evidence_error" in old.metadata
    assert old.metadata["action_id"] != current.metadata["action_id"]
    assert session._turn_frame.image_bytes == b"after"
    batch = await session._build_follow_up_batch(
        call_groups=[[old, current]], metadata={}
    )
    assert batch.artifact_frame.image_bytes == b"after"
    assert mock_browser.screenshot.await_count == 2


async def test_failed_capture_stops_batch(mock_client, mock_browser, session_settings):
    from tests.computer_use_session_support import (
        make_session,
        openai_computer_call,
        openai_response,
    )

    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
    )
    mock_browser.screenshot.side_effect = OSError("private driver message")
    mock_client.responses.create.return_value = openai_response(
        "r",
        [
            openai_computer_call(
                "batch",
                [
                    {"type": "click", "x": 1, "y": 1},
                    {"type": "type", "text": "do not send"},
                ],
            )
        ],
    )
    result = await session.run("click then type", b"before", {})
    assert result.terminal_failure_code == "post_action_evidence_failed"
    assert result.final_artifact_frame is None
    assert result.actions[0].status == "executed"
    assert "Executed click" in result.terminal_failure_reason
    assert "private" not in result.terminal_failure_reason
    mock_browser.click.assert_awaited_once()
    mock_browser.type_text.assert_not_awaited()
    mock_client.responses.create.assert_awaited_once()


async def test_timing_correlates_background_evidence_without_content(
    caplog, tmp_path, monkeypatch, session_settings, mock_browser, mock_client
):
    import json

    caplog.set_level("INFO", logger="haindy.monitoring.loop_timing")
    await exercise(
        "explore",
        "observe-click",
        "openai",
        tmp_path,
        monkeypatch,
        session_settings,
        mock_browser,
        mock_client,
    )
    events = [r.loop_timing for r in caplog.records if hasattr(r, "loop_timing")]
    assert len({event["command_id"] for event in events}) == 1
    assert {event["session_id"] for event in events} == {"offline"}
    assert {event["task_run_id"] for event in events} == {"offline-0001-explore"}
    assert events[-1]["stage"] == "terminal"
    assert events[-1]["status"] == "goal_reached"
    captures = [e for e in events if e["stage"] == "capture"]
    assert len({e["capture_id"] for e in captures}) == 4
    assert events[-1]["capture_id"] == captures[-1]["capture_id"]
    assert events[-1]["action_id"] == captures[-1]["action_id"]
    providers = [e for e in events if e["stage"] == "provider"]
    assert [e["images"] for e in providers] == [0, 1]
    assert providers[-1]["model_turn_id"] == captures[-1]["model_turn_id"]
    assert providers[-1]["capture_id"] == captures[-2]["capture_id"]
    assert events[-1]["elapsed_ms"] >= max(e["offset_ms"] for e in events)
    serialized = json.dumps(events)
    assert all(
        value not in serialized
        for value in ["Click toggle", "base64", "fixture", "https://", "iVBOR"]
    )
