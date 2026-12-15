"""Evaluate advisory visibility checks on generated screens only."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from typing import Literal

from openai import AsyncOpenAI
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

from haindy.agents.computer_use.visual_state import encode_png
from haindy.config.settings import get_settings

CASES = {
    "open": "visible",
    "closed": "absent",
    "shifted": "visible",
    "different": "absent",
    "background": "absent",
    "obscured": "uncertain",
}
SMALL = "gpt-6-luna"
STANDARD = "gpt-6.2-sol"
QUESTION = (
    "Is a dialog titled 'Save changes?' open? A page label does not count. "
    "Answer uncertain if the dialog title is hidden. Report visibility only."
)


class Visibility(BaseModel):
    answer: Literal["visible", "absent", "uncertain"]


def fixture(case: str) -> bytes:
    image = Image.new("RGB", (640, 400), "#e8edf2")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    draw.text((24, 22), "Editor", font=font, fill="black")
    if case == "background":
        draw.text((24, 80), "Save changes?", font=font, fill="black")
    elif case != "closed":
        left = 140 if case != "shifted" else 200
        draw.rectangle((left, 108, left + 354, 302), "white", "#333333", width=2)
        title = "Discard changes?" if case == "different" else "Save changes?"
        draw.text((left + 20, 128), title, font=font, fill="black")
        draw.rectangle((left + 200, 220, left + 330, 275), "#194995")
        draw.text((left + 215, 232), "Confirm", fill="white", font=font)
        if case == "obscured":
            draw.rectangle((left + 5, 113, left + 344, 195), "#555555")
    return encode_png(image)


def match(image: bytes, templates: dict[bytes, str]) -> str:
    return templates.get(image, "uncertain")


def advisory_path(answers: dict[str, str]) -> list[str]:
    """Route inconclusive or failed checks onward, stopping at normal validation."""
    path = []
    for model in ("template", SMALL, STANDARD):
        path.append(model)
        if answers.get(model) in {"visible", "absent"}:
            break
    return path


async def measure(live: bool) -> None:
    templates = {fixture(key): CASES[key] for key in ("open", "closed")}
    client = (
        AsyncOpenAI(api_key=get_settings().openai_api_key, max_retries=0, timeout=30)
        if live
        else None
    )
    try:
        for case, expected in CASES.items():
            answers: dict[str, str] = {}
            png = fixture(case)
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            for model in ("template", SMALL, STANDARD) if live else ("template",):
                start = time.monotonic()
                result = {
                    "case": case,
                    "expected": expected,
                    "model": model,
                    "bytes": len(png) if model != "template" else 0,
                }
                try:
                    if model == "template":
                        answer = match(png, templates)
                    else:
                        assert client
                        response = await client.responses.parse(
                            model=model,
                            store=False,
                            input=[
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "input_text", "text": QUESTION},
                                        {
                                            "type": "input_image",
                                            "image_url": url,
                                            "detail": "low",
                                        },
                                    ],
                                }
                            ],
                            text_format=Visibility,
                        )
                        if response.usage:
                            result.update(tokens=response.usage.model_dump())
                        if response.status != "completed" or not response.output_parsed:
                            raise ValueError("No complete decision")
                        answer = response.output_parsed.answer
                    answers[model] = answer
                    result.update(answer=answer, correct=answer == expected)
                except Exception as exc:
                    result.update(error=type(exc).__name__, correct=False)
                result["ms"] = round(1000 * (time.monotonic() - start), 3)
                # Run both models on every case for a paired comparison.
                # Score the advisory route using only the calls it would make.
                if model == STANDARD:
                    result["advisory_path"] = advisory_path(answers)
                print(json.dumps(result), flush=True)
    finally:
        if client:
            await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send only the six generated PNGs and a fixed question to two OpenAI models",
    )
    asyncio.run(measure(parser.parse_args().live))
