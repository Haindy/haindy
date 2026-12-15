"""Offline loop benchmark. Run with pytest explicitly, see docs/RUNBOOK.md."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from haindy.agents.action_agent import ActionAgent
from haindy.agents.awareness_agent import AwarenessAssessment, AwarenessTodoItem
from haindy.agents.computer_use.visual_state import encode_png
from haindy.core.types import TestState
from haindy.monitoring.debug_logger import DebugLogger, initialize_debug_logger
from haindy.tool_call_mode.models import ToolCallRequest
from haindy.tool_call_mode.paths import ensure_session_layout
from haindy.tool_call_mode.runtime import ToolCallSessionRuntime
from tests.computer_use_session_support import (
    DummyResponse,
    anthropic_member_call,
    make_anthropic_client,
    make_google_client,
    make_session,
    openai_computer_call,
    openai_message,
    openai_response,
)
from tests.support_test_runner import _build_test_case, runner_factory

pytest_plugins = ("tests.computer_use_session_support",)

CASES = [
    ("act", "toggle", "openai"),
    ("act", "toggle", "google"),
    ("act", "toggle", "anthropic"),
    ("act", "observe-click", "openai"),
    ("explore", "observe-click", "openai"),
    ("act", "no-op", "openai"),
    ("act", "text-save", "openai"),
    ("act", "modal", "openai"),
    ("act", "planning-change", "openai"),
    ("act", "cancel", "openai"),
    ("act", "disconnect", "openai"),
    ("act", "capture-failure", "openai"),
    ("test", "toggle", "openai"),
    ("batch", "failed-save", "openai"),
    ("batch", "toggle", "openai"),
    ("replay", "delayed-navigation", "openai"),
    ("act", "late-load", "openai"),
    ("replay", "cold", "openai"),
    ("replay", "warm", "openai"),
    ("act", "press-tab", "openai"),
    ("act", "scroll-down", "openai"),
]
CLICK = {"type": "click", "x": 512, "y": 384}


def transcript(provider, scenario):
    if provider == "google":
        return [
            {
                "id": "g1",
                "status": "requires_action",
                "steps": [
                    {
                        "type": "function_call",
                        "id": "c1",
                        "name": "click",
                        "arguments": {"x": 500, "y": 500},
                    }
                ],
            }
        ]
    if provider == "anthropic":
        return [
            DummyResponse(
                {
                    "id": "a1",
                    "content": [
                        anthropic_member_call(
                            "c1", "left_click", {"coordinate": [512, 384]}
                        )
                    ],
                }
            ),
            DummyResponse({"id": "a2", "content": [{"type": "text", "text": "Done"}]}),
        ]
    actions = [CLICK]
    if scenario == "press-tab":
        actions = [{"type": "keypress", "keys": ["tab"]}]
    if scenario == "scroll-down":
        actions = [{"type": "scroll", "direction": "down", "magnitude_in_pixels": 120}]
    if scenario == "text-save":
        actions.insert(0, {"type": "type", "text": "sample"})
    turns = [
        openai_response("r2", [openai_computer_call("click", actions)]),
        openai_response("r3", [openai_message("Done")]),
    ]
    if scenario in {"observe-click", "capture-failure"}:
        turns.insert(
            0,
            openai_response(
                "r1", [openai_computer_call("observe", {"type": "screenshot"})]
            ),
        )
    return turns


def image_sizes(value):
    """Count actual outbound images, including repeated conversation content."""
    if isinstance(value, list):
        for item in value:
            yield from image_sizes(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {"image_url", "data"} and isinstance(item, str):
                yield len(base64.b64decode(item.split(",")[-1]))
            else:
                yield from image_sizes(item)


async def exercise(
    mode,
    scenario,
    provider,
    tmp_path,
    monkeypatch,
    session_settings,
    mock_browser,
    mock_client,
    *,
    adaptive: bool = False,
    local: bool = False,
    secret_key: bool = False,
):
    """Run through the daemon or runner with deterministic model and driver edges."""
    monkeypatch.setenv("HAINDY_HOME", str(tmp_path))
    # Keep debug/run globals in this test, even when exercising a daemon command.
    monkeypatch.setattr("haindy.monitoring.debug_logger._debug_logger", None)
    monkeypatch.setattr("haindy.monitoring.logger._CURRENT_RUN_ID", "unknown")
    ensure_session_layout("offline")
    runtime = ToolCallSessionRuntime(
        session_id="offline", backend="desktop", idle_timeout_seconds=60
    )
    if secret_key:
        runtime.variables.set("KEY", "tab", secret=True)
    runtime.metadata.status = "ready"
    runtime.metadata.latest_screenshot_path = "stale.png" if mode == "act" else None
    runtime.controller = SimpleNamespace(driver=mock_browser)
    initialize_debug_logger(
        "offline", debug_dir=tmp_path / "images", reports_dir=tmp_path / "logs"
    )
    before, after, transient = [
        encode_png(Image.new("RGB", (1024, 768), color))
        for color in ("white", "green", "orange")
    ]
    state = before
    inputs = []
    input_times = []
    waits = []
    captures = []
    observed = []
    validated = []
    saved = {}
    turns = []
    clock = 0
    due = None

    async def capture():
        captures.append(state)
        if inputs and scenario == "capture-failure":
            raise OSError("offline capture unavailable")
        return state

    async def click(x, y, **kwargs):
        nonlocal state, due
        inputs.append(("click", x, y))
        input_times.append(time.perf_counter())
        if scenario in {"modal", "delayed-navigation"}:
            state = transient
            due = clock + (350 if scenario == "modal" else 3500)
        elif scenario == "late-load":
            due = clock + 3500
        elif scenario not in {"no-op", "failed-save"}:
            state = after

    async def type_text(text, **kwargs):
        nonlocal state
        inputs.append(("type", text))
        input_times.append(time.perf_counter())
        state = transient

    async def wait(ms):
        nonlocal clock, state
        waits.append(ms)
        clock += ms
        if due is not None and clock >= due:
            state = after

    async def sleep(seconds):
        await wait(round(seconds * 1000))

    if adaptive:
        from haindy.runtime.observation import Observation

        mock_browser.observation = Observation(
            capture, surface=lambda: "offline", clock=lambda: clock / 1000, sleep=sleep
        )

    async def navigate(*args, **kwargs):
        nonlocal state
        inputs.append(tuple(args))
        input_times.append(time.perf_counter())
        state = after

    mock_browser.press_key.side_effect = navigate
    mock_browser.scroll.side_effect = navigate
    mock_browser.input_focus = Mock(return_value=(123,))
    session_settings.cu_local_primitives = local
    session_settings.cu_local_observation = adaptive
    mock_browser.click.side_effect = click
    mock_browser.type_text.side_effect = type_text
    mock_browser.wait.side_effect = wait
    mock_browser.screenshot.side_effect = capture
    mock_browser.start_capture = Mock()
    mock_browser.stop_capture = Mock(return_value=[])
    del mock_browser.coordinate_cache
    monkeypatch.setattr(asyncio, "sleep", sleep)
    session_settings.actions_computer_tool_stabilization_wait_ms = 2000
    session_settings.cu_provider = provider
    session_settings.vertex_api_key = "fixture"
    session_settings.anthropic_api_key = "fixture"
    monkeypatch.setattr(
        "haindy.agents.action_agent.get_settings", lambda: session_settings
    )
    responses = iter(transcript(provider, scenario))

    async def respond(**kwargs):
        nonlocal state
        if scenario == "cancel":
            raise asyncio.CancelledError
        if scenario == "disconnect":
            raise ConnectionError("offline disconnect")
        if scenario == "planning-change" and not inputs:
            state = transient  # the intended target moved to (800, 600)
        return next(responses)

    create = AsyncMock(side_effect=respond)
    mock_client.responses.create = create
    agent = ActionAgent(automation_driver=mock_browser)
    session = make_session(
        mock_client=mock_client,
        mock_browser=mock_browser,
        session_settings=session_settings,
        provider=provider,
        google_client=make_google_client(interactions_create_mock=create),
        anthropic_client=make_anthropic_client(create),
    )
    monkeypatch.setattr(agent, "_new_computer_use_session", lambda *a, **k: session)
    runtime.action_agent = agent
    execute = agent.execute_action

    async def record(*args, **kwargs):
        result = await execute(*args, **kwargs)
        turns.extend(result.computer_actions)
        return result

    monkeypatch.setattr(agent, "execute_action", record)
    store = runtime._store_screenshot_bytes
    promote = runtime._promote_existing_screenshot

    def persist(fn, *args, **kwargs):
        path = fn(*args, **kwargs)
        saved[str(path)] = time.perf_counter()
        return path

    monkeypatch.setattr(
        runtime, "_store_screenshot_bytes", lambda data: persist(store, data)
    )
    monkeypatch.setattr(
        runtime, "_promote_existing_screenshot", lambda path: persist(promote, path)
    )

    async def assess(**kwargs):
        observed.append(kwargs["screenshot"])
        return AwarenessAssessment(
            "goal_reached" if observed[-1] == after else "stuck",
            "assessed",
            None,
            [],
            [],
        )

    runtime.awareness_agent = SimpleNamespace(
        bootstrap=AsyncMock(
            return_value=AwarenessAssessment(
                "continue",
                "check",
                None,
                [AwarenessTodoItem("Click toggle", "pending")],
                [],
            )
        ),
        assess=AsyncMock(side_effect=assess),
    )
    plan, _, step = _build_test_case()
    step.action = step.description = "Click save"
    step.expected_result = "Green screen"

    async def verify(**kwargs):
        data = kwargs["screenshot_after"]
        validated.append(data)
        return {
            "verdict": "PASS" if data == after else "FAIL",
            "actual_result": "checked",
            "reasoning": "expected green",
            "confidence": 1.0,
            "is_blocker": False,
            "request_additional_wait": data == transient,
            "recommended_wait_ms": 2000,
        }

    async def reflect(**kwargs):
        verdict = await verify(
            screenshot_after=runner._artifacts.latest_screenshot_bytes
        )
        return SimpleNamespace(
            verification=verdict, prompt="", raw_response="", response_ids=[]
        )

    if mode in {"batch", "test", "replay"}:
        runner = runner_factory(
            monkeypatch, tmp_path, automation_driver=mock_browser, action_agent=agent
        )
        runner._settings.actions_computer_tool_stabilization_wait_ms = 2000
        runner._settings.screenshots_dir = tmp_path
        runner._interpret_step = AsyncMock(
            return_value=([{"type": "click", "description": "Click save"}], False)
        )
        runner._verify_expected_outcome = AsyncMock(side_effect=verify)
        runner._create_bug_report_builder = Mock(
            return_value=SimpleNamespace(build_bug_report=AsyncMock(return_value=None))
        )
        agent.validate_step_with_session = AsyncMock(side_effect=reflect)
        if mode == "replay":
            runner._execution_replay_cache.lookup = Mock(
                return_value=None
                if scenario == "cold"
                else SimpleNamespace(actions=[CLICK])
            )
        runtime.test_runner = runner
        runtime.test_planner = SimpleNamespace(
            create_tool_mode_test_plan=AsyncMock(return_value=plan)
        )
        save = DebugLogger.save_screenshot
        monkeypatch.setattr(
            DebugLogger, "save_screenshot", lambda *a, **k: persist(save, *a, **k)
        )

    measure_memory = not tracemalloc.is_tracing()
    if measure_memory:
        tracemalloc.start()
    start = time.perf_counter()
    cpu = time.process_time()
    path = None
    status = ""
    try:
        if mode in {"batch", "replay"}:
            final = await runner.execute_test_plan(
                TestState(test_plan=plan, context={"automation_backend": "desktop"})
            )
            status = final.status.value
            path = final.test_report.test_cases[0].step_results[0].screenshot_after
        else:
            envelope = await runtime.handle_request(
                ToolCallRequest(
                    command=mode,
                    instruction={
                        "press-tab": "press {{KEY}}" if secret_key else "press tab",
                        "scroll-down": "scroll down 120 pixels",
                    }.get(scenario, "Click toggle"),
                )
            )
            if mode != "act":
                task = runtime._background_task
                await task
                envelope = await runtime.handle_request(
                    ToolCallRequest(command=mode + "_status")
                )
            status = (
                envelope.explore_status or envelope.test_status or envelope.status
            ).value
            path = envelope.screenshot_path
    except asyncio.CancelledError:
        status = "cancelled"
    except Exception as exc:
        if scenario not in {"disconnect", "capture-failure"}:
            raise
        status = type(exc).__name__
    finally:
        end = time.perf_counter()
        cpu_ms = (time.process_time() - cpu) * 1000
        peak = tracemalloc.get_traced_memory()[1]
        if measure_memory:
            tracemalloc.stop()

    expected = before if scenario in {"no-op", "failed-save"} else after
    target = (800, 600) if scenario == "planning-change" else (512, 384)
    if provider == "google":
        target = (513, 384)  # 500/999 in the full viewport
    planned = [("click", *target)]
    if scenario == "press-tab":
        planned = [("Tab",)]
    if scenario == "scroll-down":
        planned = [("down", 120)]
    if scenario == "text-save":
        planned.insert(0, ("type", "sample"))
    if scenario in {"cancel", "disconnect", "capture-failure"}:
        expected = None
        if scenario != "capture-failure":
            planned = []
    actual = Path(path).read_bytes() if path else None
    expected_status = {
        "test": "passed",
        "batch": "passed",
        "replay": "passed",
        "explore": "goal_reached",
    }.get(mode, "success")
    expected_status = {
        "cancel": "cancelled",
        "disconnect": "ComputerUseExecutionError",
        "capture-failure": {"explore": "error", "act": "failure"}.get(mode, "failed"),
        "failed-save": "failed",
    }.get(scenario, expected_status)
    last = (
        base64.b64decode(turns[-1].metadata.get("screenshot_base64", ""))
        if turns
        else None
    )
    sizes = [
        size for call in create.await_args_list for size in image_sizes(call.kwargs)
    ]
    valid = (
        actual == expected
        and inputs == planned
        and status == expected_status
        and (mode != "explore" or observed == ([] if expected is None else [expected]))
        and (
            mode not in {"test", "batch", "replay"}
            or (
                not validated
                if expected is None
                else validated and validated[-1] == expected
            )
        )
        and (
            scenario != "capture-failure"
            or (
                (mode == "replay" or bool(turns) and turns[-1].status == "executed")
                and runtime.metadata.latest_screenshot_path is None
            )
        )
    )
    return {
        "mode": mode,
        "scenario": scenario,
        "provider": provider,
        "model": session._model,
        "status": status,
        "correct": bool(valid),
        "adaptive": adaptive,
        "route": turns[-1].metadata.get("route", "model") if turns else None,
        "observation": turns[-1].metadata.get("observation") if turns else None,
        "image": "A"
        if actual == before
        else "B"
        if actual == after
        else "other"
        if actual
        else None,
        "last_turn_matches": last == expected if last else None,
        "assessment_matches": observed == [expected] if observed else None,
        "inputs": len(inputs),
        "wrong_inputs": sum(item not in planned for item in inputs),
        "duplicates": max(0, len(inputs) - len(planned)),
        "captures": len(captures),
        "cu_requests": create.await_count,
        "images": len(sizes),
        "image_bytes": sum(sizes),
        "requested_ms": sum(waits),
        "validations": len(validated),
        "first_input_ms": (input_times[0] - start) * 1000 if inputs else None,
        "evidence_ms": (saved[path] - start) * 1000 if path else None,
        "terminal_ms": (end - start) * 1000,
        "cpu_ms": cpu_ms,
        "peak_python_bytes": peak,
        "storage_bytes": sum(
            f.stat().st_size for f in tmp_path.rglob("*") if f.is_file()
        ),
        "tokens": None,
        "cost_usd": None,
    }


@pytest.mark.parametrize("repeat", range(5))
@pytest.mark.parametrize(("mode", "scenario", "provider"), CASES)
async def test_measure_loop(
    mode,
    scenario,
    provider,
    repeat,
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
        adaptive=os.environ.get("HAINDY_BENCH_OBSERVE") == "1",
        local=os.environ.get("HAINDY_BENCH_LOCAL") == "1",
    )
    with Path(os.environ["HAINDY_BENCH_OUTPUT"]).open("a") as out:
        print(json.dumps({"repeat": repeat, **row}), file=out)


def compare(baseline: Path, candidate: Path) -> None:
    """Compare matched successful attempts. Keep failures in load and quality."""
    from math import ceil
    from statistics import median

    def load(path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        indexed = {
            (r["mode"], r["scenario"], r["provider"], r["model"], r["repeat"]): r
            for r in rows
        }
        if len(indexed) != len(rows) or not indexed:
            raise ValueError(f"{path} needs one row per attempt")
        return indexed

    def distribution(rows, name):
        values = sorted(r[name] for r in rows if r[name] is not None)
        if not values:
            return "-"
        return f"{median(values):.1f}/{values[ceil(0.95 * len(values)) - 1]:.1f}"

    base, head = load(baseline), load(candidate)
    if base.keys() != head.keys():
        raise ValueError(
            "Both runs must contain the same scenarios, models and repeat IDs"
        )
    print(
        "Mock timings in ms (median/p95), requested sleeps excluded. Tokens and USD unknown."
    )
    print(
        "scenario | revision | correct/total | wrong/duplicate | captures/calls/images/image bytes/wait ms (mean) | paired n | first | evidence | terminal | CPU | peak Python bytes | storage bytes"
    )
    for mode, scenario, provider in CASES:
        keys = [k for k in base if k[:3] == (mode, scenario, provider)]
        if not keys:
            continue
        paired = [
            k
            for k in keys
            if all(
                run[k]["correct"]
                and run[k]["status"] in {"passed", "success", "goal_reached"}
                for run in (base, head)
            )
        ]
        for label, run in (("base", base), ("head", head)):
            rows = [run[k] for k in keys]
            successful = [run[k] for k in paired]
            load_fields = (
                "captures",
                "cu_requests",
                "images",
                "image_bytes",
                "requested_ms",
            )
            means = "/".join(
                f"{sum(r[field] for r in rows) / len(rows):g}" for field in load_fields
            )
            timings = [
                distribution(successful, field)
                for field in (
                    "first_input_ms",
                    "evidence_ms",
                    "terminal_ms",
                    "cpu_ms",
                    "peak_python_bytes",
                    "storage_bytes",
                )
            ]
            print(
                f"{provider} {mode} {scenario}",
                label,
                f"{sum(r['correct'] for r in rows)}/{len(rows)}",
                f"{sum(r['wrong_inputs'] for r in rows)}/{sum(r['duplicates'] for r in rows)}",
                means,
                len(paired),
                *timings,
                sep=" | ",
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=compare.__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate)
