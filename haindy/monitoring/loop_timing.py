"""Content-free monotonic intervals in the existing command and run logs."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextvars import ContextVar, Token
from dataclasses import dataclass
from types import TracebackType
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass
class _Timeline:
    command: str
    command_id: str
    session_id: str | None
    run_id: str | None
    start: float
    deadline: float | None = None
    model_turn_id: str | None = None
    action_id: str | None = None
    capture_id: str | None = None


_current: ContextVar[_Timeline | None] = ContextVar("loop_timing", default=None)


class Command:
    """Background tasks inherit the command clock when the handler returns."""

    def __init__(
        self, name: str, *, session_id: str | None = None, run_id: str | None = None
    ) -> None:
        self.timeline = _Timeline(
            name, uuid4().hex, session_id, run_id, time.monotonic()
        )
        self.token: Token[_Timeline | None]

    def __enter__(self) -> None:
        self.token = _current.set(self.timeline)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if kind:
                finish("error", kind.__name__)
        finally:
            _current.reset(self.token)


def bind_run(run_id: str) -> None:
    timeline = _current.get()
    if timeline:
        timeline.run_id = run_id


def set_deadline(seconds: float) -> None:
    timeline = _current.get()
    if timeline:
        timeline.deadline = time.monotonic() + seconds


def remaining(limit: float) -> float:
    """Reserve time to persist the selected evidence before outer cancellation."""
    timeline = _current.get()
    if timeline and timeline.deadline is not None:
        return max(0.0, min(limit, timeline.deadline - time.monotonic() - 0.1))
    return limit


def begin_turn() -> None:
    timeline = _current.get()
    if timeline:
        timeline.model_turn_id = uuid4().hex


def begin_action() -> str:
    action_id = uuid4().hex
    timeline = _current.get()
    if timeline:
        timeline.action_id = action_id
    return action_id


def correlation() -> dict[str, Any]:
    timeline = _current.get()
    if not timeline:
        return {}
    return {
        "command": timeline.command,
        "command_id": timeline.command_id,
        "session_id": timeline.session_id,
        "task_run_id": timeline.run_id,
        "model_turn_id": timeline.model_turn_id,
        "action_id": timeline.action_id,
        "capture_id": timeline.capture_id,
    }


def _emit(stage: str, start: float, fields: dict[str, Any]) -> None:
    timeline = _current.get()
    if timeline:
        end = time.monotonic()
        logger.info(
            "Computer Use timing",
            extra={
                "loop_timing": {
                    **correlation(),
                    "stage": stage,
                    "offset_ms": round((start - timeline.start) * 1000, 3),
                    "elapsed_ms": round((end - start) * 1000, 3),
                    **fields,
                }
            },
        )


def action_failure(code: str) -> None:
    _emit("action_failure", time.monotonic(), {"reason": code})


def finish(status: str, reason: str | None = None, *, dispatched: bool = False) -> None:
    timeline = _current.get()
    if timeline:
        _emit(
            "accepted" if dispatched else "terminal",
            timeline.start,
            {"status": status, "reason": reason},
        )


class Phase:
    """Time even frozen exceptions without rewriting their tracebacks."""

    def __init__(self, stage: str, **fields: Any) -> None:
        self.stage = stage
        self.fields = fields

    def __enter__(self) -> dict[str, Any]:
        self.start = time.monotonic()
        return self.fields

    def __exit__(
        self,
        kind: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if kind:
            self.fields["error_type"] = kind.__name__
        _emit(self.stage, self.start, self.fields)


async def capture(driver: Any) -> bytes:
    timeline = _current.get()
    identifier = uuid4().hex
    action_id = timeline.action_id if timeline else None
    with Phase("capture", capture_id=identifier, action_id=action_id) as event:
        image: bytes = await driver.screenshot()
        event["image_bytes"] = len(image) if image else 0
        if timeline and image and action_id == timeline.action_id:
            timeline.capture_id = identifier
        return image


def _image_lengths(value: Any) -> Iterator[int]:
    """Measure encoded payloads without decoding images or copying base64."""
    if isinstance(value, list):
        for item in value:
            yield from _image_lengths(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, str) and (
                (key == "image_url" and item.startswith("data:image/"))
                or (key == "data" and value.get("type") in {"base64", "image"})
            ):
                prefix = item.find(",") + 1 if key == "image_url" else 0
                padding = 2 if item.endswith("==") else int(item.endswith("="))
                yield (len(item) - prefix) * 3 // 4 - padding
            elif isinstance(item, (list, dict)):
                yield from _image_lengths(item)


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def usage(response: Any) -> dict[str, int | float]:
    """Keep unknown prices and token counts absent, including on failed calls."""
    data = _field(response, "usage") or _field(response, "usage_metadata")
    result: dict[str, int | float] = {}
    for label, keys in (
        ("input_tokens", ("input_tokens", "total_input_tokens", "prompt_token_count")),
        (
            "output_tokens",
            ("output_tokens", "total_output_tokens", "candidates_token_count"),
        ),
        ("total_tokens", ("total_tokens", "total_token_count")),
        ("cost_usd", ("cost_usd",)),
    ):
        for key in keys:
            value = _field(data, key)
            if isinstance(value, (int, float)):
                result[label] = value
                break
    return result


def request(provider: str, payload: Any, attempt: int = 1) -> Phase:
    sizes = list(_image_lengths(payload)) if _current.get() else []
    return Phase(
        "provider",
        provider=provider,
        attempt=attempt,
        images=len(sizes),
        image_bytes=sum(sizes),
    )
