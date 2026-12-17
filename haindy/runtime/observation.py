"""One serialized, demand-driven observation burst per input or fresh read."""

from __future__ import annotations

import asyncio
import io
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal, Self

from PIL import Image, ImageChops, ImageFilter, ImageOps

from haindy.monitoring import loop_timing

Point = tuple[int, int] | None
Outcome = Literal["stable", "unchanged", "timeout", "fresh"]
MAX_PIXELS = 16_777_216
MIN_CHANNEL_DELTA = 12
# Fast desktop captures can all land within the same half-second caret phase.
DESKTOP_CARET_INTERVAL = 0.25


@dataclass(frozen=True)
class Frame:
    surface: str
    size: tuple[int, int]
    sequence: int
    started: float
    png: bytes


@dataclass(frozen=True)
class Selection:
    frame: Frame
    outcome: Outcome


class ObsoleteFrame(RuntimeError):
    """The device or geometry no longer matches an action's source."""


def observer_for(driver: Any) -> Observation | None:
    owner = getattr(driver, "observation", None)
    return owner if isinstance(owner, Observation) else None


def _open(data: bytes) -> Image.Image:
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("Observation exceeds the encoded byte limit")
    image = Image.open(io.BytesIO(data), formats=["PNG"])
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("Observation exceeds the capture limit")
    return image


def _signature(image: Image.Image, target: Point) -> tuple[Image.Image, bytes]:
    # Preserve the exact color of tiny controls near the input. Reduce distant
    # regions so isolated cursor and status-bar updates do not reset settling.
    roi = b""
    if target is not None:
        x, y = target
        roi = image.crop((x - 48, y - 48, x + 49, y + 49)).convert("RGB").tobytes()
    image.thumbnail((192, 144), Image.Resampling.BOX)
    return image.convert("RGB"), roi


def _sparse_edge_motion(
    red: Image.Image, green: Image.Image, blue: Image.Image
) -> bool:
    """Recognize thin peripheral animation on the reduced frame only."""
    peak = ImageChops.lighter(red, ImageChops.lighter(green, blue))
    mask = peak.point(lambda value: 255 if value >= MIN_CHANNEL_DELTA else 0)
    width, height = mask.size
    # Require an unchanged central 60% on each axis and at most 3% motion.
    x, y = width // 5, height // 5
    if mask.crop((x, y, width - x, height - y)).getbbox():
        return False
    if mask.histogram()[255] * 100 > 3 * width * height:
        return False
    # Even small panels can fit this budget. Reject clusters occupying more
    # than half a 7x7 window. Zero padding avoids replicating the outer pixel.
    density = ImageOps.expand(mask, 3).filter(ImageFilter.BoxBlur(3))
    return not any(density.histogram()[128:])


def changed(
    before: bytes,
    after: bytes,
    target: Point = None,
    *,
    allow_edge_motion: bool = False,
) -> bool:
    """Compare visible layout and the native-resolution target neighborhood."""
    if before == after:
        return False
    with _open(before) as a, _open(after) as b:
        if a.size != b.size:
            return True
        small_a, roi_a = _signature(a, target)
        small_b, roi_b = _signature(b, target)
        if roi_a != roi_b:
            return True
        diff = ImageChops.difference(small_a, small_b)
        channels = diff.split()
        if (
            sum(sum(channel.histogram()[MIN_CHANNEL_DELTA:]) for channel in channels)
            < 96
        ):
            return False
        return not allow_edge_motion or not _sparse_edge_motion(*channels)


def possible_caret(before: bytes, after: bytes, target: Point) -> bool:
    """A narrow local difference permits another sample, never an input."""
    if target is None or before == after:
        return False
    x, y = target
    region = (x - 48, y - 48, x + 49, y + 49)
    with _open(before) as a, _open(after) as b:
        if a.size != b.size:
            return False
        box = ImageChops.difference(
            a.crop(region).convert("RGB"), b.crop(region).convert("RGB")
        ).getbbox()
    if not box:
        return False
    width, height = box[2] - box[0], box[3] - box[1]
    return width <= 10 and height >= max(8, 4 * width) and not changed(before, after)


class Observation:
    """No autonomous producer. Only the lock holder may request a frame."""

    def __init__(
        self,
        read: Callable[[], Awaitable[bytes]],
        *,
        surface: Callable[[], str],
        release: Callable[[], None] | None = None,
        budget_ms: int = 5000,
        mobile: bool = False,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.read = read
        self.surface = surface
        self.release = release
        self.budget = budget_ms / 1000
        self.mobile = mobile
        self.clock = clock
        self.sleep = sleep
        self.history: deque[Frame] = deque(maxlen=3)
        self._lock = asyncio.Lock()
        self._sequence = 0
        self._epoch = 0
        self._closed = False
        self._owner: asyncio.Task[Any] | None = None
        self._surface = ""
        self._pending = False

    async def __aenter__(self) -> Self:
        # A concurrent screenshot can wait behind a running input, but
        # additional clients cannot build an unbounded queue of old requests.
        if self._pending or self._owner is asyncio.current_task():
            raise ObsoleteFrame("Capture already pending")
        self._pending = True
        try:
            await self._lock.acquire()
        finally:
            self._pending = False
        try:
            if self._closed:
                raise ObsoleteFrame("Observation owner closed")
            self._surface = self.surface()
            self._owner = asyncio.current_task()
            return self
        except BaseException:
            self._lock.release()
            raise

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.invalidate()
        self._owner = None
        try:
            if self.release:
                self.release()
        finally:
            self._lock.release()

    def invalidate(self) -> None:
        self._epoch += 1
        self.history.clear()

    async def close(self) -> None:
        self._closed = True
        self.invalidate()
        if self._owner and self._owner is not asyncio.current_task():
            self._owner.cancel()
            async with self._lock:
                pass

    async def fresh(self) -> bytes:
        async with self:
            return (await self.sample(timed=False)).png

    async def screenshot(self) -> bytes:
        """Read a transient frame without going through driver retention."""
        return await self.read()

    async def sample(self, *, timed: bool = True) -> Frame:
        if self._owner is not asyncio.current_task() or self._closed:
            raise ObsoleteFrame("No active capture burst")
        epoch = self._epoch
        started = self.clock()
        data = await loop_timing.capture(self) if timed else await self.read()
        if epoch != self._epoch or self._surface != self.surface():
            raise ObsoleteFrame("Capture superseded or target disconnected")
        with _open(data) as image:
            size = image.size
            image.verify()
        if self.history and self.history[-1].size != size:
            self.history.clear()
        self._sequence += 1
        frame = Frame(self._surface, size, self._sequence, started, data)
        self.history.append(frame)
        return frame

    async def preflight(
        self,
        planned: bytes | None,
        target: Point,
        *,
        allow_edge_motion: bool = False,
        recheck_caret: bool = False,
    ) -> tuple[Frame, bool]:
        """Check the model's full planning image immediately before input."""
        current = await self.sample()
        if recheck_caret and planned:
            for _ in range(2):
                if not possible_caret(planned, current.png, target):
                    break
                if not self.mobile:
                    await self.sleep(DESKTOP_CARET_INTERVAL)
                current = await self.sample()
        with loop_timing.Phase("revalidate") as event:
            stale = planned is None or changed(
                planned, current.png, target, allow_edge_motion=allow_edge_motion
            )
            event["stale"] = stale
        return current, stale

    async def settle(
        self, before: Frame, target: Point = None, *, allow_edge_motion: bool = False
    ) -> Selection:
        """Select only a full frame whose capture began after dispatch."""
        if not self.history or self.history[-1] is not before:
            raise ObsoleteFrame("Input belongs to another capture burst")
        self.invalidate()
        start = self.clock()
        end = start + loop_timing.remaining(self.budget)
        previous = before
        quiet_since = start
        moved = False
        with loop_timing.Phase("observe") as event:
            limit = 12 if self.mobile else 50
            for index in range(limit):
                remaining = end - self.clock()
                if remaining <= 0:
                    break
                deadline = asyncio.timeout(remaining)
                try:
                    async with deadline:
                        frame = await self.sample()
                except TimeoutError:
                    if not deadline.expired():
                        raise
                    break
                if frame.started < start or frame.surface != before.surface:
                    raise ObsoleteFrame("Capture predates input or changed device")
                if changed(
                    previous.png, frame.png, target, allow_edge_motion=allow_edge_motion
                ):
                    moved = True
                    quiet_since = frame.started
                elif moved and frame.started - quiet_since >= 0.4:
                    event.update(outcome="stable", probes=index + 1)
                    return Selection(frame, "stable")
                previous = frame
                # Back off while waiting for the first reaction. A still
                # initial screen can precede a late navigation.
                interval = (
                    0.4 if self.mobile else (0.10 if moved or index < 3 else 0.25)
                )
                delay = min(max(interval, self.budget / limit), end - self.clock())
                if delay <= 0:
                    break
                await self.sleep(delay)
            if previous is before:
                raise TimeoutError("No post-dispatch frame before the deadline")
            outcome: Outcome = "timeout" if moved else "unchanged"
            event.update(outcome=outcome, probes=previous.sequence - before.sequence)
            return Selection(previous, outcome)


async def activate(driver: Any, owner: Observation) -> None:
    """Probe the optional source before input. Only startup may fall back."""
    try:
        await owner.fresh()
    except Exception as exc:
        await owner.close()
        logging.getLogger(__name__).warning(
            "Local observation unavailable, using fixed waits",
            extra={"reason": type(exc).__name__},
        )
        return
    driver.observation = owner
