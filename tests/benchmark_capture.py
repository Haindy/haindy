"""Linux host microbenchmark for one already available screen. No input."""

from __future__ import annotations

import argparse
import asyncio
import json
import resource
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from haindy.linux.driver import DesktopDriver
from haindy.mobile.driver import MobileDriver


def _cpu_ms() -> float:
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return 1000 * (time.process_time() + children.ru_utime + children.ru_stime)


async def measure(surface: str, local: bool) -> None:
    """Compare one cold and five warm full frames, with temporary retention."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        driver: Any
        if surface == "x11":
            driver = DesktopDriver(
                screenshot_dir=root,
                cache_path=root / "coords.json",
                enable_resolution_switch=False,
            )
        else:
            driver = MobileDriver()

        await driver.start()
        try:
            owner = None
            if local:
                # The fixed path also runs when copied onto the evidence base.
                from haindy.linux.screen_capture import X11Source
                from haindy.runtime.observation import Observation

                if surface == "x11":
                    source = X11Source(driver.screen_capture)
                    owner = Observation(
                        source.read, surface=lambda: "x11", release=source.close
                    )
                else:
                    owner = Observation(
                        driver.read_frame,
                        surface=lambda: driver.adb.serial,
                        mobile=True,
                    )

            async with owner if owner else nullcontext():
                for index in range(6):
                    start = time.monotonic()
                    cpu = _cpu_ms()
                    if owner:
                        data = (await owner.sample()).png
                    else:
                        data = await driver.screenshot()
                    elapsed = 1000 * (time.monotonic() - start)
                    used = _cpu_ms() - cpu
                    print(
                        json.dumps(
                            {
                                "surface": surface,
                                "local": local,
                                "index": index,
                                "elapsed_ms": elapsed,
                                "cpu_ms": used,
                                "parent_kib": resource.getrusage(
                                    resource.RUSAGE_SELF
                                ).ru_maxrss,
                                "child_kib": resource.getrusage(
                                    resource.RUSAGE_CHILDREN
                                ).ru_maxrss,
                                "width": int.from_bytes(data[16:20], "big"),
                                "height": int.from_bytes(data[20:24], "big"),
                                "image_bytes": len(data),
                                "png_disk_bytes": sum(
                                    item.stat().st_size for item in root.glob("*.png")
                                ),
                            }
                        )
                    )
        finally:
            await driver.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", choices=("x11", "android"))
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    asyncio.run(measure(args.surface, args.local))
