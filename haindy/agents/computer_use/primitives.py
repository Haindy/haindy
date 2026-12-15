"""An opt-in grammar for literal, single-target navigation instructions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from haindy.runtime.observation import Observation, observer_for


def parse_primitive(text: str, max_scroll: int) -> dict[str, Any] | None:
    key = re.fullmatch(r"press (tab|up|down|left|right)", text, re.I | re.ASCII)
    if key:
        return {"type": "keypress", "keys": [key[1].lower()]}
    scroll = re.fullmatch(
        r"scroll (up|down) ([1-9][0-9]{0,2}) pixels", text, re.I | re.ASCII
    )
    if scroll and int(scroll[2]) <= max_scroll:
        return {
            "type": "scroll",
            "direction": scroll[1].lower(),
            "magnitude_in_pixels": int(scroll[2]),
        }
    return None


@dataclass(frozen=True)
class Primitive:
    instruction: str
    owner: Observation
    surface: str
    focus: tuple[int, ...] | None
    call_id: str

    def current(self, driver: Any) -> bool:
        return (
            self.focus is not None
            and observer_for(driver) is self.owner
            and self.owner.surface() == self.surface
            and driver.input_focus(self.instruction.startswith("scroll ")) == self.focus
        )


def authorize(
    instruction: str,
    driver: Any,
    settings: Any,
    context: dict[str, Any],
    *,
    call_id: str | None = None,
) -> Primitive | None:
    """Bind the literal user request to the focused surface before capture."""
    if (
        not getattr(settings, "cu_local_primitives", False)
        or not getattr(settings, "cu_local_observation", False)
        or context.get("tool_mode_command") != "act"
        or context.get("automation_backend") != "desktop"
        or context.get("literal_act") is not True
        or context.get("interaction_mode", "execute") != "execute"
        or settings.cu_safety_policy != "auto_approve"
        or settings.actions_computer_tool_allowed_domains
        or settings.actions_computer_tool_blocked_domains
        or settings.actions_computer_tool_max_turns < 1
        or not parse_primitive(instruction, settings.scroll_max_magnitude)
    ):
        return None
    owner = observer_for(driver)
    if owner is None or not callable(getattr(driver, "input_focus", None)):
        return None
    normalized = instruction.lower()
    focus = driver.input_focus(normalized.startswith("scroll "))
    return Primitive(
        normalized, owner, owner.surface(), focus, call_id or f"local-{uuid4().hex}"
    )
