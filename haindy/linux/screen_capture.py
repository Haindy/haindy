"""Single-shot desktop capture and in-memory X11 observation."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from PIL import Image

from haindy.linux.resolution_manager import ResolutionManager
from haindy.runtime.evidence import EvidenceManager
from haindy.runtime.observation import MAX_PIXELS

if TYPE_CHECKING:
    from mss import MSS

logger = logging.getLogger(__name__)


class ScreenCapture:
    """Capture full-screen images using ffmpeg."""

    def __init__(
        self,
        resolution_manager: ResolutionManager,
        screenshot_dir: Path,
        display: str | None = None,
        max_screenshots: int | None = None,
    ) -> None:
        self.resolution_manager = resolution_manager
        self.screenshot_dir = screenshot_dir
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self.display = display or os.environ.get("DISPLAY", ":0")
        self._ffmpeg_path = shutil.which("ffmpeg")
        self._imagemagick_import_path = shutil.which("import")
        self._evidence: EvidenceManager | None = None
        if max_screenshots is not None and int(max_screenshots) > 0:
            self._evidence = EvidenceManager(self.screenshot_dir, int(max_screenshots))

    def capture(self, label: str) -> tuple[bytes, str]:
        """Capture a single frame and persist it for debugging."""
        width, height = self.resolution_manager.viewport_size()
        capture_attempt_errors: list[str] = []

        logger.debug(
            "Capturing desktop screenshot", extra={"width": width, "height": height}
        )
        for backend_name, cmd in self._capture_commands(width=width, height=height):
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    check=False,
                )
            except FileNotFoundError as exc:
                capture_attempt_errors.append(f"{backend_name}: {exc}")
                continue

            if result.returncode == 0 and result.stdout:
                return self._persist_capture(result.stdout, label)

            error_detail = result.stderr.decode("utf-8", errors="ignore").strip()
            if not error_detail:
                error_detail = f"empty output (exit={result.returncode})"
            capture_attempt_errors.append(f"{backend_name}: {error_detail}")

        if capture_attempt_errors:
            raise RuntimeError(
                "Screen capture failed. Attempts: " + " | ".join(capture_attempt_errors)
            )
        raise RuntimeError(
            "No screen capture backend available. Install ffmpeg or ImageMagick ('import')."
        )

    def _persist_capture(self, image_bytes: bytes, label: str) -> tuple[bytes, str]:
        """Persist screenshot bytes to disk and evidence retention."""
        if not image_bytes:
            raise RuntimeError("Screen capture produced empty image data.")

        safe_label = str(label or "desktop").replace(" ", "_").replace("/", "-")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{safe_label}_{timestamp}_{uuid4().hex[:8]}.png"
        path = self.screenshot_dir / filename
        path.write_bytes(image_bytes)
        if self._evidence:
            self._evidence.register([str(path)])
        return image_bytes, str(path)

    def _capture_commands(self, width: int, height: int) -> list[tuple[str, list[str]]]:
        """Build preferred capture commands in execution order."""
        commands: list[tuple[str, list[str]]] = []
        if self._ffmpeg_path:
            commands.append(
                (
                    "ffmpeg",
                    [
                        self._ffmpeg_path,
                        "-v",
                        "error",
                        "-f",
                        "x11grab",
                        "-video_size",
                        f"{width}x{height}",
                        "-i",
                        f"{self.display}+0,0",
                        "-frames:v",
                        "1",
                        "-f",
                        "image2pipe",
                        "-vcodec",
                        "png",
                        "pipe:1",
                    ],
                )
            )

        if self._imagemagick_import_path:
            commands.append(
                (
                    "import",
                    [
                        self._imagemagick_import_path,
                        "-silent",
                        "-display",
                        self.display,
                        "-window",
                        "root",
                        "png:-",
                    ],
                )
            )

        return commands


class X11Source:
    """Keep the grab connection on one worker for an active burst only."""

    def __init__(self, legacy: ScreenCapture) -> None:
        self.legacy = legacy
        self._pool: ThreadPoolExecutor | None = None
        self._grabber: MSS | None = None

    def _grab(self) -> bytes:
        from mss import MSS

        # MSS caches monitor enumeration. Query the layout independently so
        # a resize cannot turn a full-screen request into a silent crop.
        with MSS(display=self.legacy.display) as probe:
            monitors = probe.monitors
            root = monitors[0]
            size = root["width"], root["height"]
            if (
                size[0] * size[1] > MAX_PIXELS
                or len(monitors) != 2
                or size != self.legacy.resolution_manager.viewport_size()
            ):
                raise RuntimeError("X11 requires one unchanged full viewport")
        if self._grabber is None:
            self._grabber = MSS(display=self.legacy.display)
        shot = self._grabber.grab(root)
        with Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX") as image:
            output = io.BytesIO()
            image.save(output, format="PNG", compress_level=1)
            return output.getvalue()

    async def read(self) -> bytes:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="haindy-x11"
            )
        return await asyncio.get_running_loop().run_in_executor(self._pool, self._grab)

    def _release(self) -> None:
        if self._grabber is not None:
            self._grabber.close()
            self._grabber = None

    def close(self) -> None:
        if self._pool is not None:
            # Even a cancelled asyncio future may have a native read in flight.
            # Queue teardown behind it on the owning thread before dropping it.
            pool, self._pool = self._pool, None
            try:
                pool.submit(self._release).result()
            finally:
                pool.shutdown(wait=True)
