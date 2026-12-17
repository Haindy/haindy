# mypy: disable-error-code=misc
"""Action execution helpers for Computer Use sessions."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from haindy.core.enhanced_types import ComputerToolTurn
from haindy.monitoring import loop_timing
from haindy.runtime.observation import (
    Frame,
    ObsoleteFrame,
    Point,
    Selection,
    observer_for,
)

from .common import (
    encode_png_base64,
    normalize_coordinates,
    normalize_key_sequence,
)
from .grounded import keyboard_focus
from .primitives import Primitive
from .types import ComputerUseExecutionError, ComputerUseSessionResult
from .visual_state import VisualFrame, build_keyframe

logger = logging.getLogger("haindy.agents.computer_use.session")

if TYPE_CHECKING:
    from .session import ComputerUseSession as _ComputerUseSession


class ComputerUseActionMixin:
    """Action execution helpers for provider loops."""

    # Only the active turn on this driver can publish a full frame. A call
    # ID can span multiple actions and a content hash can repeat across them.
    _active_turn: ComputerToolTurn | None = None
    _turn_frame: VisualFrame | None = None

    async def _observation_target(
        self: _ComputerUseSession,
        turn: ComputerToolTurn,
        normalized_coords: bool,
        cache_label: str | None,
        cache_action: str,
        use_cache: bool,
    ) -> Point:
        """Resolve the native target in the same coordinate system as dispatch."""
        point = None
        width, height = await self._automation_driver.get_viewport_size()
        params = turn.parameters
        if "x" in params and "y" in params:
            point = self._resolve_coordinates(
                params, width, height, normalized=normalized_coords
            )
        elif "start_x" in params and "start_y" in params:
            point = self._resolve_coordinates(
                params,
                width,
                height,
                normalized=normalized_coords,
                prefix="start_",
            )
        if (
            cache_label
            and use_cache
            and self._action_matches_cache(turn.action_type, cache_action)
        ):
            hit = self._coordinate_cache.lookup(
                cache_label, cache_action, (width, height)
            )
            if hit:
                point = (int(hit.x), int(hit.y))
        return point

    async def _execute_tool_action(
        self: _ComputerUseSession,
        turn: ComputerToolTurn,
        metadata: dict[str, Any],
        turn_index: int,
        normalized_coords: bool = False,
        allow_unknown: bool = False,
        environment: str = "browser",
        cache_label: str | None = None,
        cache_action: str = "click",
        use_cache: bool = True,
        primitive: Primitive | None = None,
        key_focus: tuple[int, ...] | None = None,
    ) -> None:
        """Dispatch once and publish evidence only after dispatch returns."""
        driver = self._automation_driver
        self._active_turn = turn
        self._turn_frame = None
        turn.metadata["action_id"] = loop_timing.begin_action()
        turn.metadata["model_turn_id"] = loop_timing.correlation().get("model_turn_id")
        observer = observer_for(driver)
        observe_input = observer and turn.action_type not in {
            "screenshot",
            "wait",
            "wait_5_seconds",
            "read_clipboard",
        }
        try:
            if self._planning_surface is not None and (
                observer is None
                or self._planning_surface != (observer, observer.surface())
            ):
                raise ObsoleteFrame("The planning session or device changed")
            async with observer if observe_input and observer else nullcontext():
                before: Frame | None = None
                point: Point = None
                allow_edge_motion = False
                if observer and observe_input:
                    point = await self._observation_target(
                        turn, normalized_coords, cache_label, cache_action, use_cache
                    )
                    allow_edge_motion = (
                        turn.action_type == "click"
                        and turn.metadata.get("route") == "grounded"
                        and point is not None
                    )
                    before, stale = await observer.preflight(
                        self._planning_png,
                        point,
                        allow_edge_motion=allow_edge_motion,
                        recheck_caret=(
                            turn.metadata.get("route") == "grounded"
                            and turn.action_type == "type"
                        ),
                    )
                    if self._planning_surface != (observer, before.surface):
                        raise ObsoleteFrame("The planning session or device changed")
                    if stale or (
                        self._last_visual_frame
                        and self._last_visual_frame.screen_size != before.size
                    ):
                        turn.status = "failed"
                        turn.metadata["observation"] = "stale_target"
                        turn.error_message = "The screen changed during planning. Stopped before sending queued input. Reassess the current screen."
                        await self._record_turn_snapshot(
                            turn, metadata, turn_index, Selection(before, "fresh")
                        )
                        return

                start = time.perf_counter()
                capture_clipboard = False
                try:
                    with loop_timing.Phase("dispatch") as event:
                        capture_clipboard = await self._dispatch_tool_action(
                            turn,
                            metadata,
                            normalized_coords,
                            allow_unknown,
                            environment,
                            cache_label,
                            cache_action,
                            use_cache,
                            primitive,
                            key_focus,
                        )
                        event["status"] = turn.status
                        event["observation_only"] = turn.action_type == "screenshot"
                        event["viewport"] = turn.metadata.get("resolution")
                except Exception as exc:
                    turn.status = "failed"
                    turn.error_message = str(exc)
                    if observe_input:
                        turn.metadata["observation"] = "dispatch_uncertain"
                    logger.exception("Computer Use action execution failed")
                turn.latency_ms = (time.perf_counter() - start) * 1000

                selected = None
                if turn.status == "executed":
                    if observer and before:
                        if turn.action_type in {"move", "move_mouse", "hover_at"}:
                            selected = Selection(await observer.sample(), "fresh")
                        else:
                            selected = await observer.settle(
                                before, point, allow_edge_motion=allow_edge_motion
                            )
                        turn.metadata["observation"] = selected.outcome
                    elif not observer and turn.action_type != "screenshot":
                        await self._post_action_wait()
                    if capture_clipboard:
                        clipboard_text = await self._maybe_read_clipboard(turn)
                        if clipboard_text is not None:
                            turn.metadata["clipboard_text"] = clipboard_text
                elif observer and before:
                    selected = Selection(await observer.sample(), "fresh")
                if (
                    self._automation_driver is not driver
                    or self._active_turn is not turn
                ):
                    raise ComputerUseExecutionError(
                        "Action or surface changed during dispatch"
                    )
                await self._record_turn_snapshot(turn, metadata, turn_index, selected)
        except Exception as exc:
            turn.metadata["evidence_error"] = type(exc).__name__
            if turn.status == "pending":
                turn.status = "failed"
            if self._active_turn is turn:
                self._turn_frame = None

    def _record_action_result(
        self: _ComputerUseSession,
        result: ComputerUseSessionResult,
        turn: ComputerToolTurn,
    ) -> bool:
        """Return whether the provider may continue after this action."""
        result.actions.append(turn)
        result.final_visual_frame = None
        result.final_artifact_frame = None
        if (
            self._active_turn is turn
            and self._turn_frame is not None
            and "evidence_error" not in turn.metadata
        ):
            result.final_artifact_frame = self._turn_frame
            outcome = turn.metadata.get("observation")
            if outcome in {"stale_target", "timeout", "dispatch_uncertain"}:
                reasons = {
                    "stale_target": turn.error_message
                    or "Screen changed during planning.",
                    "timeout": f"Executed {turn.action_type}. Timed out waiting for the screen to settle. Verify the last image before continuing.",
                    "dispatch_uncertain": "Could not confirm input delivery. Stopped without retrying.",
                }
                self._mark_terminal_failure(
                    result=result,
                    code="observation_timeout" if outcome == "timeout" else outcome,
                    reason=reasons[outcome],
                )
                return False
            return True

        executed = [
            item.action_type
            for item in result.actions
            if item.status == "executed" and item.action_type != "screenshot"
        ]
        summary = (
            "Executed " + ", ".join(executed) if executed else "No input confirmed"
        )
        self._mark_terminal_failure(
            result=result,
            code="post_action_evidence_failed",
            reason=f"{summary}. Could not capture the current screen to verify the result. Stopped without retrying.",
        )
        return False

    async def _dispatch_tool_action(
        self: _ComputerUseSession,
        turn: ComputerToolTurn,
        metadata: dict[str, Any],
        normalized_coords: bool = False,
        allow_unknown: bool = False,
        environment: str = "browser",
        cache_label: str | None = None,
        cache_action: str = "click",
        use_cache: bool = True,
        primitive: Primitive | None = None,
        key_focus: tuple[int, ...] | None = None,
    ) -> bool:
        """Execute a single Computer Use tool action via the automation driver."""
        action = turn.parameters or {}
        raw_action_type = action.get("type") or turn.action_type
        action_type = self._canonicalize_action_type(raw_action_type)
        if action_type and action_type != raw_action_type:
            turn.metadata["normalized_action_type"] = action_type
            turn.action_type = action_type

        (
            viewport_width,
            viewport_height,
        ) = await self._automation_driver.get_viewport_size()
        turn.metadata["resolution"] = (viewport_width, viewport_height)
        turn.metadata["normalized_coords"] = bool(normalized_coords)
        allow_action, deny_reason = self._is_action_allowed(action_type)
        disallowed_reason = self._disallowed_action_reason(action_type, environment)
        capture_clipboard_after_action = False
        cached = None
        cache_allowed = False
        cache_hit = False

        if cache_label and self._action_matches_cache(action_type, cache_action):
            cache_allowed = True
            if use_cache:
                cached = self._coordinate_cache.lookup(
                    cache_label, cache_action, (viewport_width, viewport_height)
                )
            cache_hit = cached is not None if use_cache else False
            turn.metadata.update(
                {
                    "cache_label": cache_label,
                    "cache_action": cache_action,
                    "cache_hit": cache_hit,
                    "cache_lookup_allowed": use_cache,
                }
            )

        try:
            if not allow_action:
                turn.status = "failed"
                turn.error_message = deny_reason or "Action blocked by policy."
                turn.metadata["policy"] = "observe_only"
            elif disallowed_reason:
                turn.status = "ignored"
                turn.error_message = disallowed_reason
                turn.metadata["ignored"] = True
            else:
                implicit_modifier: str | None = None
                if action_type == "ctrl_click":
                    action_type = "click_at"
                    implicit_modifier = "ctrl"
                elif action_type == "shift_click":
                    action_type = "click_at"
                    implicit_modifier = "shift"

                await self._enforce_domain_policy(action_type)
                task = asyncio.current_task()
                if task and task.cancelling():
                    raise asyncio.CancelledError
                if loop_timing.remaining(1) <= 0:
                    raise ComputerUseExecutionError(
                        "Command deadline expired before input."
                    )
                if (
                    environment == "mobile_adb"
                    and metadata.get("grounded_explore")
                    and turn.metadata.get("route") != "grounded"
                    and action_type in {"go_back", "keypress", "key_combination"}
                ):
                    requested_keys = "+".join(
                        self._resolve_key_sequence(action, metadata)
                    ).lower()
                    if (
                        action_type == "go_back"
                        or "back" in requested_keys.split("+")
                        or requested_keys in {"alt+left", "alt+arrowleft"}
                    ):
                        raise ComputerUseExecutionError(
                            "Android Back requires a fresh exploration decision."
                        )
                if (primitive and not primitive.current(self._automation_driver)) or (
                    key_focus is not None
                    and keyboard_focus(self._automation_driver) != key_focus
                ):
                    turn.metadata["observation"] = "stale_target"
                    raise ComputerUseExecutionError(
                        "Input focus changed. Stopped before dispatch."
                    )

                if (
                    self._interaction_constraints.disallow_scroll
                    and self._is_scroll_action(action_type)
                ):
                    raise ComputerUseExecutionError(
                        "Step context prohibits scrolling for this action."
                    )

                if self._pending_context_menu_selection and action_type not in {
                    "click",
                    "click_at",
                    "double_click",
                    "right_click",
                }:
                    self._pending_context_menu_selection = False

                if action_type in {"click", "click_at", "move_mouse_and_click"}:
                    if cached:
                        x, y = int(cached.x), int(cached.y)
                    else:
                        x, y = self._resolve_coordinates(
                            action,
                            viewport_width,
                            viewport_height,
                            normalized=normalized_coords,
                            turn=turn,
                        )
                    button = (action.get("button", "left") or "left").lower()
                    click_count = int(action.get("click_count", 1))
                    raw_modifiers = action.get("modifiers") or []
                    if isinstance(raw_modifiers, str):
                        raw_modifiers = [raw_modifiers]
                    modifiers = [str(m).lower() for m in raw_modifiers if m]
                    if implicit_modifier and implicit_modifier not in modifiers:
                        modifiers = [implicit_modifier] + modifiers
                    logger.debug(
                        "Dispatching click to automation driver",
                        extra={
                            "x": x,
                            "y": y,
                            "button": button,
                            "click_count": click_count,
                            "modifiers": modifiers,
                            "call_id": turn.call_id,
                        },
                    )
                    await asyncio.wait_for(
                        self._automation_driver.click(
                            x,
                            y,
                            button=button,
                            click_count=click_count,
                        ),
                        timeout=self._action_timeout_seconds,
                    )
                    turn.metadata.update({"x": x, "y": y})
                    if modifiers:
                        turn.metadata["modifiers"] = modifiers
                        turn.metadata["modifiers_applied"] = False
                    turn.status = "executed"
                    if button == "right":
                        self._pending_context_menu_selection = True
                    elif self._pending_context_menu_selection and click_count == 1:
                        capture_clipboard_after_action = True
                        self._pending_context_menu_selection = False
                    else:
                        self._pending_context_menu_selection = False
                elif action_type in {
                    "double_click",
                    "triple_click",
                    "middle_click",
                    "right_click",
                }:
                    if cached:
                        x, y = int(cached.x), int(cached.y)
                    else:
                        x, y = self._resolve_coordinates(
                            action,
                            viewport_width,
                            viewport_height,
                            normalized=normalized_coords,
                            turn=turn,
                        )
                    button = "middle" if action_type == "middle_click" else "left"
                    if action_type == "right_click":
                        button = "right"
                    click_count = {
                        "double_click": 2,
                        "triple_click": 3,
                    }.get(action_type, 1)
                    await asyncio.wait_for(
                        self._automation_driver.click(
                            x, y, button=button, click_count=click_count
                        ),
                        timeout=self._action_timeout_seconds,
                    )
                    turn.metadata.update({"x": x, "y": y})
                    turn.status = "executed"
                    if button == "right":
                        self._pending_context_menu_selection = True
                elif action_type in {"mouse_down", "mouse_up"}:
                    raise ComputerUseExecutionError(
                        f"{action_type} cannot be executed safely because the "
                        "automation driver does not expose independent mouse-button "
                        "press and release operations."
                    )
                elif action_type in {"move", "hover_at"}:
                    if cached:
                        x, y = int(cached.x), int(cached.y)
                    else:
                        x, y = self._resolve_coordinates(
                            action,
                            viewport_width,
                            viewport_height,
                            normalized=normalized_coords,
                            turn=turn,
                        )
                    raw_steps = action.get("steps") or action.get("step_count")
                    steps = 1
                    if raw_steps is not None:
                        try:
                            steps = int(float(raw_steps))
                        except (TypeError, ValueError):
                            steps = 1
                    if steps <= 0:
                        steps = 1
                    logger.debug(
                        "Dispatching move/hover to automation driver",
                        extra={
                            "x": x,
                            "y": y,
                            "steps": steps,
                            "call_id": turn.call_id,
                        },
                    )
                    await asyncio.wait_for(
                        self._automation_driver.move_mouse(x, y, steps=steps),
                        timeout=self._action_timeout_seconds,
                    )
                    turn.metadata.update({"x": x, "y": y})
                    turn.status = "executed"
                elif action_type == "drag":

                    def _coerce_float(value: Any) -> float | None:
                        if value is None:
                            return None
                        try:
                            return float(value)
                        except (TypeError, ValueError):
                            return None

                    def _first_numeric(*keys: str) -> float | None:
                        for key in keys:
                            if key not in action:
                                continue
                            numeric = _coerce_float(action.get(key))
                            if numeric is not None:
                                return numeric
                        return None

                    start_x_raw = _first_numeric("start_x", "from_x", "x")
                    start_y_raw = _first_numeric("start_y", "from_y", "y")
                    end_x_raw = _first_numeric(
                        "end_x",
                        "to_x",
                        "destination_x",
                        "target_x",
                    )
                    end_y_raw = _first_numeric(
                        "end_y",
                        "to_y",
                        "destination_y",
                        "target_y",
                    )

                    path_points = action.get("path") or action.get("points")
                    if isinstance(path_points, list) and len(path_points) >= 2:
                        first_point = path_points[0]
                        last_point = path_points[-1]
                        if isinstance(first_point, dict):
                            if start_x_raw is None:
                                start_x_raw = _coerce_float(first_point.get("x"))
                            if start_y_raw is None:
                                start_y_raw = _coerce_float(first_point.get("y"))
                        if isinstance(last_point, dict):
                            if end_x_raw is None:
                                end_x_raw = _coerce_float(last_point.get("x"))
                            if end_y_raw is None:
                                end_y_raw = _coerce_float(last_point.get("y"))

                    if start_x_raw is None or start_y_raw is None:
                        raise ComputerUseExecutionError(
                            "Drag action missing start coordinates."
                        )

                    delta_x_raw = _first_numeric("dx", "delta_x")
                    delta_y_raw = _first_numeric("dy", "delta_y")
                    if end_x_raw is None and delta_x_raw is not None:
                        end_x_raw = start_x_raw + delta_x_raw
                    if end_y_raw is None and delta_y_raw is not None:
                        end_y_raw = start_y_raw + delta_y_raw
                    if end_x_raw is None or end_y_raw is None:
                        raise ComputerUseExecutionError(
                            "Drag action missing destination coordinates."
                        )

                    if normalized_coords:
                        start_x, start_y = (
                            self._denormalize_coordinates_for_active_frame(
                                start_x_raw,
                                start_y_raw,
                                viewport_width,
                                viewport_height,
                                turn=turn,
                                prefix="start_",
                            )
                        )
                        end_x, end_y = self._denormalize_coordinates_for_active_frame(
                            end_x_raw,
                            end_y_raw,
                            viewport_width,
                            viewport_height,
                            turn=turn,
                            prefix="end_",
                        )
                    else:
                        start_x, start_y = normalize_coordinates(
                            start_x_raw, start_y_raw, viewport_width, viewport_height
                        )
                        end_x, end_y = normalize_coordinates(
                            end_x_raw, end_y_raw, viewport_width, viewport_height
                        )

                    raw_steps = action.get("steps") or action.get("step_count")
                    steps = 1
                    if raw_steps is not None:
                        try:
                            steps = int(float(raw_steps))
                        except (TypeError, ValueError):
                            steps = 1
                    elif isinstance(path_points, list) and len(path_points) >= 2:
                        steps = max(1, len(path_points) - 1)
                    if steps <= 0:
                        steps = 1

                    await asyncio.wait_for(
                        self._automation_driver.drag_mouse(
                            start_x, start_y, end_x, end_y, steps=steps
                        ),
                        timeout=self._action_timeout_seconds,
                    )
                    turn.metadata.update(
                        {
                            "start_x": start_x,
                            "start_y": start_y,
                            "end_x": end_x,
                            "end_y": end_y,
                        }
                    )
                    turn.status = "executed"
                elif action_type == "scroll":
                    direction = str(action.get("direction") or "").strip().lower()
                    uses_direction_schema = bool(direction) or (
                        "magnitude_in_pixels" in action
                    )
                    if uses_direction_schema:
                        if direction not in {"up", "down", "left", "right"}:
                            raise ComputerUseExecutionError(
                                "Scroll action requires direction to be one of up, "
                                "down, left, or right."
                            )
                        magnitude_raw = action.get("magnitude_in_pixels")
                        if magnitude_raw is None:
                            magnitude_raw = action.get("magnitude")
                        if magnitude_raw is None:
                            magnitude_raw = self._settings.scroll_default_magnitude
                        try:
                            magnitude = abs(int(float(magnitude_raw)))
                        except (TypeError, ValueError) as exc:
                            raise ComputerUseExecutionError(
                                "Scroll action has an invalid magnitude_in_pixels."
                            ) from exc
                        if magnitude <= 0:
                            raise ComputerUseExecutionError(
                                "Scroll action requires a positive magnitude_in_pixels."
                            )
                        magnitude = min(
                            magnitude,
                            int(self._settings.scroll_max_magnitude),
                        )

                        origin: tuple[int, int] | None = None
                        has_x = action.get("x") is not None
                        has_y = action.get("y") is not None
                        if has_x != has_y:
                            raise ComputerUseExecutionError(
                                "Scroll action must provide both x and y coordinates."
                            )
                        if has_x and has_y:
                            origin = self._resolve_coordinates(
                                action,
                                viewport_width,
                                viewport_height,
                                normalized=normalized_coords,
                                turn=turn,
                            )
                            turn.metadata.update({"x": origin[0], "y": origin[1]})

                        await asyncio.wait_for(
                            self._automation_driver.scroll(
                                direction,
                                magnitude,
                                origin=origin,
                            ),
                            timeout=self._action_timeout_seconds,
                        )
                        turn.metadata["scroll_direction"] = direction
                        turn.metadata["scroll_magnitude"] = magnitude
                    else:
                        scroll_x = int(action.get("scroll_x", 0))
                        scroll_y = int(action.get("scroll_y", 0))
                        max_pixels = int(self._settings.scroll_max_magnitude)
                        scroll_x = max(-max_pixels, min(scroll_x, max_pixels))
                        scroll_y = max(-max_pixels, min(scroll_y, max_pixels))
                        turn.metadata["scroll_x"] = scroll_x
                        turn.metadata["scroll_y"] = scroll_y
                        await asyncio.wait_for(
                            self._automation_driver.scroll_by_pixels(
                                x=scroll_x, y=scroll_y, smooth=False
                            ),
                            timeout=self._action_timeout_seconds,
                        )
                    turn.status = "executed"
                elif action_type == "scroll_document":
                    direction = (action.get("direction") or "").lower()
                    if direction not in {"up", "down", "left", "right"}:
                        raise ComputerUseExecutionError(
                            "scroll_document action missing direction."
                        )
                    magnitude_raw = action.get("magnitude")
                    magnitude = (
                        abs(int(magnitude_raw))
                        if magnitude_raw is not None
                        else int(self._settings.scroll_default_magnitude)
                    )
                    magnitude = min(magnitude, int(self._settings.scroll_max_magnitude))
                    turn.metadata["scroll_direction"] = direction
                    turn.metadata["scroll_magnitude"] = magnitude
                    await self._automation_driver.scroll(direction, magnitude)
                    turn.status = "executed"
                elif action_type == "scroll_at":
                    direction = (action.get("direction") or "").lower()
                    if direction not in {"up", "down", "left", "right"}:
                        raise ComputerUseExecutionError(
                            "scroll_at action missing direction."
                        )
                    magnitude_raw = action.get("magnitude")
                    magnitude = (
                        abs(int(magnitude_raw))
                        if magnitude_raw is not None
                        else int(self._settings.scroll_default_magnitude)
                    )
                    magnitude = min(magnitude, int(self._settings.scroll_max_magnitude))
                    if cached:
                        x, y = int(cached.x), int(cached.y)
                    else:
                        x, y = self._resolve_coordinates(
                            action,
                            viewport_width,
                            viewport_height,
                            normalized=normalized_coords,
                            turn=turn,
                        )
                    turn.metadata["scroll_direction"] = direction
                    turn.metadata["scroll_magnitude"] = magnitude
                    await self._automation_driver.move_mouse(x, y, steps=1)
                    await self._automation_driver.scroll(
                        direction, magnitude, origin=(x, y)
                    )
                    turn.metadata.update({"x": x, "y": y})
                    turn.status = "executed"
                elif action_type == "type":
                    text_payload = action.get("text")
                    if not text_payload:
                        text_payload = (
                            action.get("value")
                            or action.get("input")
                            or metadata.get("value")
                        )
                        if text_payload:
                            turn.metadata["synthetic_text_payload"] = text_payload
                    if not text_payload:
                        raise ComputerUseExecutionError(
                            "Type action missing text payload."
                        )
                    if turn.metadata.get("route") == "grounded":
                        if environment == "mobile_ios" and action.get("select_line"):
                            # idb has no simultaneous key chords. Select the verified
                            # single line using the same gesture as IOSDriver.
                            x, y = action["x"], action["y"]
                            await self._automation_driver.click(
                                x, y, button="left", click_count=3
                            )
                            turn.metadata.update(select_line=True, x=x, y=y)
                            await asyncio.sleep(0.3)
                        elif action.get("clear_keys"):
                            await self._automation_driver.press_key(
                                action["clear_keys"]
                            )
                            turn.metadata["clear_keys"] = action["clear_keys"]
                        if (
                            loop_timing.remaining(1) <= 0
                            or (task and task.cancelling())
                            or (
                                key_focus is not None
                                and keyboard_focus(self._automation_driver) != key_focus
                            )
                        ):
                            raise ComputerUseExecutionError(
                                "Stopped before entering replacement text."
                            )
                    await self._automation_driver.type_text(str(text_payload))
                    press_enter = bool(action.get("press_enter", False))
                    if press_enter:
                        await self._automation_driver.press_key("enter")
                    turn.metadata["press_enter"] = press_enter
                    turn.status = "executed"
                elif action_type in {"type_text_at", "append_text_at"}:
                    clear_before = action_type == "type_text_at"
                    text_payload = action.get("text")
                    if text_payload is None:
                        raise ComputerUseExecutionError(
                            f"{action_type} action missing text."
                        )
                    press_enter_default = not normalized_coords
                    press_enter = bool(action.get("press_enter", press_enter_default))
                    if cached:
                        x, y = int(cached.x), int(cached.y)
                    else:
                        x, y = self._resolve_coordinates(
                            action,
                            viewport_width,
                            viewport_height,
                            normalized=normalized_coords,
                            turn=turn,
                        )
                    if clear_before and environment == "mobile_ios":
                        clear_and_type = getattr(
                            self._automation_driver, "clear_and_type", None
                        )
                        if callable(clear_and_type):
                            await clear_and_type(x, y, str(text_payload))
                            if press_enter:
                                await self._automation_driver.press_key("enter")
                            turn.metadata.update({"x": x, "y": y})
                            turn.status = "executed"
                            return False
                    tap_count = (
                        3 if (clear_before and environment == "mobile_adb") else 1
                    )
                    await self._automation_driver.click(
                        x, y, button="left", click_count=tap_count
                    )
                    if clear_before:
                        if environment == "mobile_adb":
                            pass
                        else:
                            await self._automation_driver.press_key("ctrl+a")
                            await self._automation_driver.press_key("backspace")
                    await self._automation_driver.type_text(str(text_payload))
                    if press_enter:
                        await self._automation_driver.press_key("enter")
                    turn.metadata.update({"x": x, "y": y})
                    turn.status = "executed"
                elif action_type == "long_press_at":
                    seconds_raw = action.get("seconds")
                    if seconds_raw is not None:
                        try:
                            duration_ms = int(round(float(seconds_raw) * 1000))
                        except (TypeError, ValueError) as exc:
                            raise ComputerUseExecutionError(
                                "Long press action has an invalid seconds value."
                            ) from exc
                    else:
                        default_duration_ms = (
                            2000
                            if str(raw_action_type).strip().lower() == "long_press"
                            else 500
                        )
                        try:
                            duration_ms = int(
                                action.get("duration_ms") or default_duration_ms
                            )
                        except (TypeError, ValueError) as exc:
                            raise ComputerUseExecutionError(
                                "Long press action has an invalid duration_ms value."
                            ) from exc
                    if duration_ms <= 0:
                        raise ComputerUseExecutionError(
                            "Long press action requires a positive duration."
                        )
                    if cached:
                        x, y = int(cached.x), int(cached.y)
                    else:
                        x, y = self._resolve_coordinates(
                            action,
                            viewport_width,
                            viewport_height,
                            normalized=normalized_coords,
                            turn=turn,
                        )
                    steps = max(int(round(duration_ms / 16.0)), 8)
                    await self._automation_driver.drag_mouse(x, y, x, y, steps=steps)
                    turn.metadata.update(
                        {"x": x, "y": y, "duration_ms": duration_ms, "steps": steps}
                    )
                    turn.status = "executed"
                elif action_type == "go_home":
                    await self._automation_driver.press_key("home")
                    turn.metadata["key"] = "home"
                    turn.status = "executed"
                elif action_type == "press_android_key":
                    key_value = action.get("key") or action.get("keys")
                    if isinstance(key_value, (list, tuple)):
                        key_tokens = [
                            str(token).strip().lower()
                            for token in key_value
                            if str(token).strip()
                        ]
                    elif isinstance(key_value, str):
                        key_tokens = [key_value.strip().lower()]
                    else:
                        key_tokens = []
                    if len(key_tokens) != 1:
                        raise ComputerUseExecutionError(
                            "press_android_key action requires exactly one key."
                        )
                    await self._automation_driver.press_key(key_tokens[0])
                    turn.metadata["key"] = key_tokens[0]
                    turn.status = "executed"
                elif action_type == "open_app":
                    launch_app = getattr(self._automation_driver, "launch_app", None)
                    navigate = getattr(self._automation_driver, "navigate", None)
                    app_name = str(action.get("app_name") or "").strip()
                    intent = str(action.get("intent") or "").strip()
                    app_package = str(
                        action.get("app_package")
                        or action.get("package")
                        or metadata.get("app_package")
                        or ""
                    ).strip()
                    app_activity_raw = str(
                        action.get("app_activity")
                        or action.get("activity")
                        or metadata.get("app_activity")
                        or ""
                    ).strip()
                    if callable(launch_app) and app_package:
                        await launch_app(app_package, app_activity_raw or None)
                    elif intent and callable(navigate):
                        await navigate(intent)
                    else:
                        raise ComputerUseExecutionError(
                            "open_app requires configured app_package metadata or a supported intent."
                        )
                    if app_name:
                        turn.metadata["app_name"] = app_name
                    if intent:
                        turn.metadata["intent"] = intent
                    if app_package:
                        turn.metadata["app_package"] = app_package
                    if app_activity_raw:
                        turn.metadata["app_activity"] = app_activity_raw
                    turn.status = "executed"
                elif action_type == "list_apps":
                    raise ComputerUseExecutionError(
                        "list_apps is not supported because the automation driver "
                        "does not expose an installed-application inventory."
                    )
                elif action_type in {"keypress", "key_combination"}:
                    if action_type == "keypress":
                        key_sequence = self._resolve_key_sequence(action, metadata)
                        if not key_sequence:
                            raise ComputerUseExecutionError(
                                "Key press action missing key payload."
                            )
                        if not action.get("keys"):
                            turn.metadata["synthetic_key_sequence"] = key_sequence
                        for key in key_sequence:
                            normalized = normalize_key_sequence(key)
                            await self._automation_driver.press_key(normalized)
                            if self._should_capture_clipboard_after_key_combo(
                                normalized
                            ):
                                capture_clipboard_after_action = True
                    else:
                        keys = action.get("keys")
                        if not keys:
                            raise ComputerUseExecutionError(
                                "Key combination action missing keys."
                            )
                        if isinstance(keys, (list, tuple)):
                            key_parts = [
                                str(key).strip() for key in keys if str(key).strip()
                            ]
                            if not key_parts:
                                raise ComputerUseExecutionError(
                                    "Key combination action requires at least one key."
                                )
                            key_value = "+".join(key_parts)
                        else:
                            key_value = str(keys)
                        normalized = normalize_key_sequence(key_value)
                        await self._automation_driver.press_key(normalized)
                        if self._should_capture_clipboard_after_key_combo(normalized):
                            capture_clipboard_after_action = True
                    turn.status = "executed"
                elif action_type in {"key_down", "key_up"}:
                    raise ComputerUseExecutionError(
                        f"{action_type} cannot be executed safely because the "
                        "automation driver does not expose independent key press "
                        "and release operations."
                    )
                elif action_type == "read_clipboard":
                    clipboard_text = await self._maybe_read_clipboard(turn)
                    if clipboard_text is not None:
                        turn.metadata["clipboard_text"] = clipboard_text
                    turn.status = "executed"
                elif action_type == "wait":
                    seconds_raw = action.get("seconds")
                    if seconds_raw is not None:
                        try:
                            duration = int(round(float(seconds_raw) * 1000))
                        except (TypeError, ValueError) as exc:
                            raise ComputerUseExecutionError(
                                "Wait action has an invalid seconds value."
                            ) from exc
                    else:
                        duration_raw = action.get("duration_ms")
                        if duration_raw is None:
                            duration_raw = 1000
                        try:
                            duration = int(duration_raw)
                        except (TypeError, ValueError) as exc:
                            raise ComputerUseExecutionError(
                                "Wait action has an invalid duration_ms value."
                            ) from exc
                    if duration <= 0:
                        raise ComputerUseExecutionError(
                            "Wait action requires a positive duration."
                        )
                    with loop_timing.Phase("explicit_wait", requested_ms=duration):
                        await self._automation_driver.wait(duration)
                    turn.metadata["duration_ms"] = duration
                    turn.status = "executed"
                elif action_type == "wait_5_seconds":
                    with loop_timing.Phase("explicit_wait", requested_ms=5000):
                        await self._automation_driver.wait(5000)
                    turn.metadata["duration_ms"] = 5000
                    turn.status = "executed"
                elif action_type == "go_back":
                    if environment == "mobile_adb":
                        await self._automation_driver.press_key("back")
                    else:
                        await self._automation_driver.press_key("alt+left")
                    turn.status = "executed"
                elif action_type == "go_forward":
                    await self._automation_driver.press_key("alt+right")
                    turn.status = "executed"
                elif action_type == "search":
                    await self._navigate_via_address_bar("https://www.google.com/")
                    turn.status = "executed"
                elif action_type == "navigate":
                    url = action.get("url")
                    if not url:
                        raise ComputerUseExecutionError("Navigate action missing url.")
                    await self._navigate_via_address_bar(str(url))
                    turn.status = "executed"
                elif action_type == "screenshot":
                    logger.debug(
                        "Computer Use requested screenshot action; no automation_driver operation executed."
                    )
                    turn.status = "executed"
                else:
                    if allow_unknown:
                        turn.status = "ignored"
                        turn.error_message = f"unsupported action: {action_type}"
                        turn.metadata["ignored"] = True
                    else:
                        raise ComputerUseExecutionError(
                            f"Unsupported computer action type: {action_type}"
                        )

        except ComputerUseExecutionError as policy_error:
            turn.status = "failed"
            turn.error_message = str(policy_error)
            turn.metadata["policy"] = "rejected"
            logger.warning(
                "Computer Use action rejected",
                extra={
                    "call_id": turn.call_id,
                    "action_type": action_type,
                    "raw_action_type": raw_action_type,
                    "action_keys": sorted(action.keys()),
                    "reason": turn.error_message,
                },
            )
            if cache_allowed and cache_hit:
                try:
                    self._coordinate_cache.invalidate(
                        cache_label or "",
                        cache_action,
                        (viewport_width, viewport_height),
                    )
                except Exception:
                    logger.debug("Failed to invalidate coordinate cache", exc_info=True)
        except Exception:
            if cache_allowed and cache_hit:
                try:
                    self._coordinate_cache.invalidate(
                        cache_label or "",
                        cache_action,
                        (viewport_width, viewport_height),
                    )
                except Exception:
                    logger.debug("Failed to invalidate coordinate cache", exc_info=True)
            raise
        return capture_clipboard_after_action

    async def _record_turn_snapshot(
        self: _ComputerUseSession,
        turn: ComputerToolTurn,
        metadata: dict[str, Any],
        turn_index: int,
        selected: Selection | None = None,
    ) -> None:
        """Capture screenshot and update metadata after action execution."""
        driver = self._automation_driver
        if selected:
            screenshot_bytes = selected.frame.png
            started = int(selected.frame.started * 1e9)
            turn.metadata["frame_sequence"] = selected.frame.sequence
        else:
            started = time.monotonic_ns()
            screenshot_bytes = await loop_timing.capture(driver)
        if not screenshot_bytes:
            raise ComputerUseExecutionError("Empty screenshot")
        with loop_timing.Phase("full_frame") as event:
            frame = build_keyframe(screenshot_bytes, source="turn_capture")
            event["image_size"] = frame.screen_size
        current_url = await self._maybe_get_current_url()
        if self._active_turn is not turn or self._automation_driver is not driver:
            raise ComputerUseExecutionError(
                "Capture superseded by another action or surface"
            )
        self._turn_frame = frame
        turn.screenshot_path = self._save_turn_screenshot(
            screenshot_bytes,
            suffix=f"{turn.action_type}_{turn_index}",
            step_number=metadata.get("step_number"),
        )

        turn.metadata.update(
            {
                "screenshot_base64": encode_png_base64(screenshot_bytes),
                "current_url": current_url,
                "capture_started_ns": started,
                "capture_id": loop_timing.correlation().get("capture_id"),
                "image_size": frame.screen_size,
                "frame_id": frame.frame_id,
            }
        )

    async def _execute_click(
        self: _ComputerUseSession,
        action: dict[str, Any],
        viewport_width: int,
        viewport_height: int,
    ) -> None:
        """Execute a primary click event."""
        x, y = normalize_coordinates(
            action.get("x"), action.get("y"), viewport_width, viewport_height
        )
        button = action.get("button", "left")
        click_count = int(action.get("click_count", 1))
        await asyncio.wait_for(
            self._automation_driver.click(x, y, button=button, click_count=click_count),
            timeout=self._action_timeout_seconds,
        )

    async def _execute_special_click(
        self: _ComputerUseSession,
        action: dict[str, Any],
        viewport_width: int,
        viewport_height: int,
    ) -> None:
        """Execute double or right click events."""
        x, y = normalize_coordinates(
            action.get("x"), action.get("y"), viewport_width, viewport_height
        )
        action_type = action.get("type")
        if action_type == "double_click":
            await asyncio.wait_for(
                self._automation_driver.click(x, y, button="left", click_count=2),
                timeout=self._action_timeout_seconds,
            )
        elif action_type == "right_click":
            await asyncio.wait_for(
                self._automation_driver.click(x, y, button="right", click_count=1),
                timeout=self._action_timeout_seconds,
            )

    async def _execute_scroll(
        self: _ComputerUseSession, action: dict[str, Any]
    ) -> None:
        """Execute a scroll event via pixel deltas."""
        scroll_x = int(action.get("scroll_x", 0))
        scroll_y = int(action.get("scroll_y", 0))
        await asyncio.wait_for(
            self._automation_driver.scroll_by_pixels(
                x=scroll_x, y=scroll_y, smooth=False
            ),
            timeout=self._action_timeout_seconds,
        )
