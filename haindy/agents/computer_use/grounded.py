"""One screenshot-bound model decision, scoped to an exploration step."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from haindy.config.settings import Settings
from haindy.core.enhanced_types import EnhancedActionResult
from haindy.runtime.observation import changed

# Pin the measured versions. Changing a provider's default model must not
# opt a new model into automatic execution without another benchmark.
_AUTO_MODELS = {
    ("mobile_adb", "google"): "gemini-4-hydrogen",
    ("mobile_adb", "openai"): "gpt-6.2-sol",
    ("mobile_adb", "anthropic"): "claude-sonnet-5-5",
    ("linux", "google"): "gemini-4-hydrogen",
    ("linux", "anthropic"): "claude-sonnet-5-5",
}


def eligible(settings: Settings, backend: str, model: str) -> bool:
    """Never silently substitute a different model, provider or access policy."""
    mode = settings.cu_grounded_explore
    provider = settings.cu_provider
    surface = sys.platform if backend == "desktop" else backend
    return (
        mode != "disabled"
        and backend in {"desktop", "mobile_adb", "mobile_ios"}
        and provider == settings.agent_provider
        and provider in {"google", "openai", "anthropic"}
        and model == settings.get_provider_model(provider, computer_use=True)
        and (mode == "enabled" or _AUTO_MODELS.get((surface, provider)) == model)
        and settings.cu_safety_policy == "auto_approve"
        and not settings.actions_computer_tool_allowed_domains
        and not settings.actions_computer_tool_blocked_domains
        and settings.actions_computer_tool_max_turns > 0
    )


# A compact decision is a separate rollout from the original combined planner.
# Only add pairs with verified, faster runs against the released default.
_COMPACT_AUTO = {("mobile_adb", "google")}


def compact_eligible(settings: Settings, backend: str, model: str) -> bool:
    surface = sys.platform if backend == "desktop" else backend
    return eligible(settings, backend, model) and (
        settings.cu_grounded_explore == "enabled"
        or (surface, settings.cu_provider) in _COMPACT_AUTO
    )


def keyboard_focus(driver: Any) -> tuple[int, ...] | None:
    """Only drivers able to verify native focus can receive a grounded key."""
    read = getattr(driver, "input_focus", None)
    if not callable(read):
        return None
    focus = read(False)
    return focus if isinstance(focus, tuple) and focus else None


class GroundedInput(BaseModel):
    """Normalized start and end points on the full frame. No arbitrary tool arguments."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    kind: Literal[
        "click",
        "replace_text",
        "drag",
        "back",
        "delegate",
        "none",
        "scroll_up",
        "scroll_down",
        "press_tab",
        "press_up",
        "press_down",
        "press_left",
        "press_right",
    ]
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    end_x: int = Field(ge=0, le=1000)
    end_y: int = Field(ge=0, le=1000)
    text: str = Field(default="", max_length=80)

    @classmethod
    def from_assessment(
        cls, payload: Any, image_size: tuple[int, int] | None
    ) -> GroundedInput:
        """Convert explicit image pixels once, never infer units from the values."""
        if image_size is not None and isinstance(payload, dict):
            payload = dict(payload)
            width, height = image_size
            for name, extent in (
                ("x", width),
                ("y", height),
                ("end_x", width),
                ("end_y", height),
            ):
                value = payload.get(name)
                if type(value) is not int or not 0 <= value < extent:
                    raise ValueError(f"Invalid {name} for the supplied screenshot.")
                payload[name] = round(value * 1000 / max(1, extent - 1))
        return cls.model_validate(payload)

    @property
    def is_scroll(self) -> bool:
        return self.kind in {"scroll_up", "scroll_down", "drag"}

    @property
    def is_key(self) -> bool:
        return self.kind.startswith("press_")

    def action(self, backend: str, size: tuple[int, int]) -> dict[str, Any]:
        width, height = size
        x, y = round(self.x * (width - 1) / 1000), round(self.y * (height - 1) / 1000)
        if (
            self.kind == "replace_text"
            and backend in {"mobile_adb", "mobile_ios", "desktop"}
            and self.text
        ):
            return {
                "type": "type",
                "x": x,
                "y": y,
                "text": self.text,
                "press_enter": False,
            }
        if self.kind == "click":
            return {"type": "click", "x": x, "y": y}
        if backend == "desktop":
            if self.is_key:
                return {"type": "keypress", "keys": [self.kind.removeprefix("press_")]}
            if self.kind in {"scroll_up", "scroll_down"}:
                return {
                    "type": "scroll_at",
                    "x": x,
                    "y": y,
                    "direction": self.kind.removeprefix("scroll_"),
                    "magnitude": max(1, min(360, height // 2)),
                }
            if self.kind == "drag":
                # Never shorten a drag to a different drop target.
                if max(abs(self.x - self.end_x), abs(self.y - self.end_y)) > 500:
                    raise ValueError("Desktop drag exceeds half the viewport.")
                end_x = round(self.end_x * (width - 1) / 1000)
                end_y = round(self.end_y * (height - 1) / 1000)
                if (x, y) == (end_x, end_y):
                    raise ValueError("Desktop drag needs a distinct destination.")
                return {
                    "type": "drag",
                    "start_x": x,
                    "start_y": y,
                    "end_x": end_x,
                    "end_y": end_y,
                    "steps": 20,
                }
        if self.kind == "back" and backend == "mobile_adb":
            return {"type": "go_back"}
        if self.kind != "drag" or backend not in {"mobile_adb", "mobile_ios"}:
            raise ValueError("Unsupported grounded input on this surface.")
        dx, dy = self.end_x - self.x, self.end_y - self.y
        if not dx and not dy:
            raise ValueError("Swipe needs a destination.")
        # Constrain the dominant axis. Keep the start on the chosen list or row.
        vertical = abs(dy) > abs(dx)
        if vertical:
            dx = 0
            dy = max(-300, min(300, dy))
        else:
            dy = 0
        return {
            "type": "drag",
            "start_x": x,
            "start_y": y,
            "end_x": round((self.x + dx) * (width - 1) / 1000),
            "end_y": round((self.y + dy) * (height - 1) / 1000),
            "steps": 40 if vertical else 18,
        }


@dataclass(frozen=True)
class GroundedStep:
    command: GroundedInput
    frame: bytes
    backend: str
    model: str
    focus: tuple[int, ...] | None = None
    focused_value: str | None = None
    fine_scroll: bool = False

    @property
    def needs_focus(self) -> bool:
        return self.command.is_key or (
            self.backend == "desktop" and self.command.kind == "replace_text"
        )

    def current_action(
        self, fresh: bytes, size: tuple[int, int]
    ) -> dict[str, Any] | None:
        action = self.command.action(self.backend, size)
        if self.fine_scroll and action["type"] == "scroll_at":
            action["magnitude"] = min(120, action["magnitude"])
        if self.command.kind == "replace_text":
            if self.focused_value is None or len(self.focused_value) > 80:
                return None
            if self.focused_value:
                if self.backend == "mobile_adb":
                    # The tap may have put the caret in the middle of the value.
                    action["clear_keys"] = "end" + "+backspace" * len(
                        self.focused_value
                    )
                elif self.backend == "mobile_ios":
                    action["select_line"] = True
                else:
                    action["clear_keys"] = (
                        "cmd+a" if sys.platform == "darwin" else "ctrl+a"
                    )
        point = None
        if self.command.kind in {"click", "replace_text", "scroll_up", "scroll_down"}:
            point = (action["x"], action["y"])
        elif self.command.kind == "drag":
            point = (action["start_x"], action["start_y"])
            if self.backend == "desktop" and changed(
                self.frame, fresh, (action["end_x"], action["end_y"])
            ):
                return None
        if changed(
            self.frame, fresh, point, allow_edge_motion=self.command.kind == "click"
        ):
            return None
        return action


@dataclass
class ExplorationProgress:
    """Bound retries independently of the wording of the model's TODO item."""

    frame: bytes
    previous_back: bool = False
    consecutive_swipes: int = 0
    stationary_swipes: int = 0
    stale: int = 0
    stationary_keys: int = 0
    stationary_clicks: int = 0
    last_click: tuple[int, int] | None = None

    def stop_reason(self, command: GroundedInput) -> str | None:
        if self.stale >= 3:
            return "The screen kept changing during planning. No queued input was sent."
        if command.kind == "back" and self.previous_back:
            return "Stopped before repeating Android Back. Check the visible screen."
        if command.is_key and self.stationary_keys >= 2:
            return "Stopped before pressing another key without visible progress."
        if command.is_scroll and (
            self.stationary_swipes >= 2 or self.consecutive_swipes >= 12
        ):
            return "Scroll limit reached. Could not confirm the requested target."
        if (
            command.kind == "click"
            and self.stationary_clicks >= 2
            and self.same_click(command)
        ):
            return "Stopped before repeating a tap that produced no visible change."
        return None

    def same_click(self, command: GroundedInput) -> bool:
        if self.last_click is None:
            return False
        x, y = self.last_click
        return abs(command.x - x) <= 10 and abs(command.y - y) <= 10

    def update(
        self, command: GroundedInput, result: EnhancedActionResult, fresh: bytes
    ) -> dict[str, Any]:
        if result.terminal_failure_code == "stale_target":
            self.stale += 1
        else:
            self.stale = 0
            inputs = {
                turn.action_type
                for turn in result.computer_actions
                if turn.status == "executed"
            }
            swiped = bool(inputs & {"drag", "scroll", "scroll_at"})
            self.consecutive_swipes = self.consecutive_swipes + 1 if swiped else 0
            self.stationary_swipes = (
                self.stationary_swipes + 1
                if swiped and not changed(self.frame, fresh)
                else 0
            )
            self.stationary_keys = (
                self.stationary_keys + 1
                if "keypress" in inputs and not changed(self.frame, fresh)
                else 0
            )
            if "go_back" in inputs:
                self.previous_back = True
            elif inputs - {"wait", "wait_5_seconds", "screenshot"}:
                self.previous_back = False
            if command.kind == "click" and not changed(
                self.frame, fresh, allow_edge_motion=True
            ):
                self.stationary_clicks = (
                    self.stationary_clicks + 1 if self.same_click(command) else 1
                )
                self.last_click = command.x, command.y
            else:
                self.stationary_clicks = 0
                self.last_click = None
        self.frame = fresh
        return {
            "previous_back": self.previous_back,
            "keys_without_visible_change": self.stationary_keys,
            "consecutive_swipes": self.consecutive_swipes,
            "swipes_without_visible_change": self.stationary_swipes,
            "taps_without_visible_change": self.stationary_clicks,
        }
