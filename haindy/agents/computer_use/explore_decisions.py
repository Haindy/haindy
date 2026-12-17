"""State shared by compact exploration decisions. Never queue a second input."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from haindy.agents.computer_use.grounded import GroundedInput
from haindy.runtime.observation import changed

# Only simple, explicitly quoted text that every driver can type.
_LITERAL = re.compile(r"""(?<!\w)(['"])([A-Za-z0-9][A-Za-z0-9 .,_-]{0,79})\1(?!\w)""")
_SENSITIVE = re.compile(
    r"password|passcode|sign[ -]?in|log[ -]?in|secret|token|\bpin\b|\botp\b|credit card|@|credential",
    re.I,
)


def replacement_options(goal: str) -> tuple[str, ...]:
    if _SENSITIVE.search(goal):
        return ()
    return tuple(dict.fromkeys(match[2] for match in _LITERAL.finditer(goal)))


@dataclass
class ExploreDecisions:
    """Bind corrections and text edits to the last confirmed dispatch."""

    backend: str
    literals: tuple[str, ...] = ()
    focus_tap: tuple[int, int] | None = None
    pending_text: str | None = None
    previous_vertical: int = 0
    reversals: int = 0
    recent: list[str] = field(default_factory=list)

    @property
    def choices(self) -> tuple[str, ...]:
        return self.literals if self.focus_tap is not None else ()

    def stop_reason(
        self, command: GroundedInput, focused_value: str | None
    ) -> str | None:
        if self.reversals >= 2 and self.vertical(command):
            return "Stopped after repeated scroll reversals. Check the visible list."
        if command.kind != "replace_text":
            return None
        if not self.focus_tap or command.text not in self.choices:
            return "Text was not authorized by the goal and a focus tap."
        x, y = self.focus_tap
        if (
            not isinstance(focused_value, str)
            or not re.fullmatch(r"[A-Za-z0-9 .,_-]{0,80}", focused_value)
            or abs(command.x - x) > 200
            or abs(command.y - y) > 55
        ):
            return "Cannot confirm the tapped field still has focus."
        if focused_value == command.text:
            return "The field already holds the requested value. No text was sent."
        return None

    def reversing(self, command: GroundedInput) -> bool:
        return self.vertical(command) * self.previous_vertical < 0

    def prepare(self, command: GroundedInput) -> GroundedInput:
        if self.backend != "desktop" and self.reversing(command):
            dy = self.vertical(command)
            # When the target was passed, never undo the entire previous swipe.
            limit = max(1, min(80, abs(self.previous_vertical) // 2))
            return command.model_copy(
                update={
                    "end_x": command.x,
                    "end_y": command.y + max(-limit, min(limit, dy)),
                }
            )
        return command

    def vertical(self, command: GroundedInput) -> int:
        # Positive is toward earlier rows. A desktop drag has a fixed drop point.
        if self.backend == "desktop":
            return {"scroll_up": 1, "scroll_down": -1}.get(command.kind, 0)
        dy = command.end_y - command.y
        return (
            dy
            if command.kind == "drag" and abs(dy) > abs(command.end_x - command.x)
            else 0
        )

    def observe(
        self, command: GroundedInput, before: bytes, after: bytes, instruction: str
    ) -> None:
        self.recent = [*self.recent[-5:], instruction[:140]]
        self.focus_tap = None
        if (
            self.literals
            and command.kind == "click"
            and changed(before, after, allow_edge_motion=True)
        ):
            self.focus_tap = command.x, command.y
        if command.kind == "replace_text":
            self.pending_text = command.text
        dy = self.vertical(command)
        if dy * self.previous_vertical < 0:
            self.reversals += 1
        else:
            self.reversals = 0
        self.previous_vertical = max(-300, min(300, dy))
