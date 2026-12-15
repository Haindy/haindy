"""Time the act handler with a live model and an isolated panel. No OS driver."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from haindy.agents.action_agent import ActionAgent
from haindy.config.settings import get_settings
from haindy.tool_call_mode.models import ToolCallRequest
from haindy.tool_call_mode.paths import ensure_session_layout
from haindy.tool_call_mode.runtime import ToolCallSessionRuntime
from tests.realtime_pilot import Panel


class Metrics(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.events = []

    def emit(self, record: logging.LogRecord) -> None:
        if hasattr(record, "loop_timing"):
            self.events.append(record.loop_timing)


async def measure(repeat: int, mode: str, metrics: Metrics) -> None:
    settings = get_settings()
    with (
        tempfile.TemporaryDirectory() as home,
        patch.dict(os.environ, HAINDY_HOME=home),
    ):
        settings = settings.model_copy(
            update={
                "cu_provider": "openai",
                "computer_use_model": "gpt-6.2-sol",
                "openai_cu_transport": "responses_websocket",
                "openai_cu_initial_screenshot": False,
                "openai_cu_base_url": "",
                "openai_max_retries": 0,
                "actions_computer_tool_stabilization_wait_ms": 2000,
                "cu_local_primitives": mode == "local",
                "cu_local_observation": mode != "fixed",
                "model_log_path": Path(home) / "calls.jsonl",
                "linux_coordinate_cache_path": Path(home) / "cache.json",
            }
        )
        ensure_session_layout("fixture")
        runtime = ToolCallSessionRuntime(
            session_id="fixture",
            backend="desktop",
            idle_timeout_seconds=60,
            settings=settings,
        )
        panel = Panel()
        if mode == "fixed":
            panel.observation = None
        agent = ActionAgent(automation_driver=panel)
        agent.settings = settings
        agent._computer_use_model = settings.computer_use_model
        runtime.action_agent = agent
        runtime.controller = SimpleNamespace(driver=panel)
        runtime.metadata.status = "ready"
        metrics.events.clear()
        start = time.monotonic()
        row = {"repeat": repeat, "mode": mode, "correct": False}
        try:
            async with asyncio.timeout(45):
                result = await runtime.handle_request(
                    ToolCallRequest(command="act", instruction="press tab")
                )
            end = time.monotonic()
            row.update(
                status=result.status.value,
                correct=bool(
                    result.status.value == "success"
                    and panel.keys == ["Tab"]
                    and result.screenshot_path
                    and Path(result.screenshot_path).read_bytes() == await panel.read()
                ),
            )
        except Exception as exc:
            end = time.monotonic()
            row["error"] = type(exc).__name__
        finally:
            if agent._openai_client is not None:
                await agent._openai_client.close()
        events = metrics.events
        calls = [e for e in events if e["stage"] == "provider"]
        row.update(
            terminal_ms=round((end - start) * 1000, 2),
            first_ms=round((panel.last_input - start) * 1000, 2)
            if panel.last_input
            else None,
            inputs=len(panel.keys),
            calls=len(calls),
            captures=sum(e["stage"] == "capture" for e in events),
            **{
                name: sum(e.get(name, 0) or 0 for e in calls)
                for name in ("input_tokens", "output_tokens", "images", "image_bytes")
            },
        )
        print(json.dumps(row), flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Send only a fixed Tab command and generated screens to OpenAI",
    )
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    log = logging.getLogger("haindy.monitoring.loop_timing")
    metrics = Metrics()
    log.setLevel(logging.INFO)
    log.addHandler(metrics)
    for repeat in range(args.repeats):
        for mode in ("fixed", "observe", "local"):
            await measure(repeat, mode, metrics)


if __name__ == "__main__":
    asyncio.run(main())
