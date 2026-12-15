"""Measure only generated screen requests. No returned action is dispatched."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time

from openai import AsyncOpenAI

from haindy.agents.computer_use.common import (
    extract_computer_call_actions,
    extract_computer_calls,
    normalize_response,
)
from haindy.agents.computer_use.transports import (
    OpenAIResponsesHTTPTransport,
    OpenAIResponsesWebSocketTransport,
)
from haindy.config.settings import get_settings
from tests.benchmark_decisions import STANDARD, fixture


async def measure() -> None:
    png = fixture("open")
    image = "data:image/png;base64," + base64.b64encode(png).decode()
    for mode in ("http", "websocket", "context"):
        async with AsyncOpenAI(
            api_key=get_settings().openai_api_key, max_retries=0, timeout=30
        ) as client:
            transport = (
                OpenAIResponsesHTTPTransport(client)
                if mode == "http"
                else OpenAIResponsesWebSocketTransport(
                    client=client, timeout_seconds=30
                )
            )
            previous = None
            try:
                for index in range(4):
                    content = [
                        {
                            "type": "input_text",
                            "text": "Press Tab once. Use one keypress computer action. Do not click.",
                        },
                        {
                            "type": "input_image",
                            "image_url": image,
                            "detail": "original",
                        },
                    ]
                    payload = {
                        "model": STANDARD,
                        "input": [{"role": "user", "content": content}],
                        "tools": [{"type": "computer"}],
                    }
                    if mode == "context" and previous:
                        payload.update(
                            previous_response_id=previous[0],
                            input=[
                                {
                                    "type": "computer_call_output",
                                    "call_id": previous[1],
                                    "output": {
                                        "type": "computer_screenshot",
                                        "image_url": image,
                                        "detail": "original",
                                    },
                                },
                                {"role": "user", "content": [content[0]]},
                            ],
                        )
                    start = time.monotonic()
                    row = {
                        "mode": mode,
                        "index": index,
                        "image_bytes": 0,
                        "requests": 0,
                        "usage": [],
                        "actions": [],
                    }
                    try:
                        previous = None
                        for _ in range(3):
                            row["requests"] += 1
                            row["image_bytes"] += len(png)
                            response = normalize_response(
                                await transport.request(payload)
                            )
                            row["usage"].append(response.get("usage"))
                            calls = extract_computer_calls(response)
                            actions = [
                                a
                                for call in calls
                                for a in extract_computer_call_actions(call)
                            ]
                            row["actions"].append([a.get("type") for a in actions])
                            if (
                                response.get("status") != "completed"
                                or len(calls) != 1
                                or len(actions) != 1
                                or calls[0].get("pending_safety_checks")
                                or calls[0].get("status") != "completed"
                            ):
                                break
                            if actions[0].get("type") == "keypress" and [
                                str(k).lower() for k in actions[0].get("keys", [])
                            ] == ["tab"]:
                                previous = (response["id"], calls[0]["call_id"])
                                break
                            if actions[0].get("type") != "screenshot":
                                break
                            payload.update(
                                previous_response_id=response["id"],
                                input=[
                                    {
                                        "type": "computer_call_output",
                                        "call_id": calls[0]["call_id"],
                                        "output": {
                                            "type": "computer_screenshot",
                                            "image_url": image,
                                            "detail": "original",
                                        },
                                    }
                                ],
                            )
                        row.update(correct=bool(previous))
                    except Exception as exc:
                        row.update(correct=False, error=type(exc).__name__)
                        previous = None
                    row["ms"] = round(1000 * (time.monotonic() - start), 2)
                    print(json.dumps(row), flush=True)
            finally:
                await transport.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        required=True,
        action="store_true",
        help="Send fixed Tab instructions and synthetic images to OpenAI",
    )
    parser.parse_args()
    asyncio.run(measure())
