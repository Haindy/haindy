"""Transport helpers for provider-specific Computer Use requests."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Protocol
from urllib.parse import urljoin

import websockets
from openai import AsyncOpenAI

from haindy.monitoring import loop_timing

logger = logging.getLogger("haindy.agents.computer_use.transport")


class ResponseStreamError(RuntimeError):
    """The request may have been accepted. Never silently submit it again."""


class ComputerUseTransport(Protocol):
    """Minimal transport interface for Computer Use request/response cycles."""

    async def request(self, payload: dict[str, Any]) -> Any:
        """Send a provider request and return a response object/dict."""

    async def close(self) -> None:
        """Close transport state for the current session."""


class OpenAIResponsesHTTPTransport:
    """Compatibility transport using the standard Responses HTTP API."""

    def __init__(self, client: AsyncOpenAI) -> None:
        self._client = client

    async def request(self, payload: dict[str, Any]) -> Any:
        return await self._client.responses.create(**payload)

    async def close(self) -> None:
        return None


class OpenAIResponsesWebSocketTransport:
    """Persistent WebSocket transport for Responses API WebSocket mode."""

    _MAX_OPEN_TIMEOUT_SECONDS = 10.0
    _RESPONSE_DONE_EVENTS = {"response.done", "response.completed"}
    _ERROR_EVENTS = {
        "error",
        "response.failed",
        "response.incomplete",
        "response.cancelled",
    }

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        timeout_seconds: float,
    ) -> None:
        self._client = client
        self._timeout_seconds = timeout_seconds
        self._socket: websockets.ClientConnection | None = None
        self._lock = asyncio.Lock()

    async def request(self, payload: dict[str, Any]) -> Any:
        async with self._lock:
            normalized_payload = {
                key: value
                for key, value in payload.items()
                if key not in {"stream", "background"}
            }
            # HTTP fallback is safe only while establishing the connection.
            reused = self._socket is not None
            socket = await self._ensure_socket()
            try:
                async with asyncio.timeout(self._timeout_seconds):
                    with loop_timing.Phase(
                        "websocket_exchange", reused=reused
                    ) as timing:
                        await socket.send(
                            json.dumps(
                                {**normalized_payload, "type": "response.create"}
                            )
                        )
                        return await self._read_response(socket, timing)
            except asyncio.CancelledError:
                await self.close()
                raise
            except Exception as exc:
                await self.close()
                raise ResponseStreamError(
                    "OpenAI response stream did not complete"
                ) from exc

    async def close(self) -> None:
        if self._socket is None:
            return
        socket, self._socket = self._socket, None
        try:
            await socket.close()
        except Exception:
            logger.debug("Failed to close OpenAI CU websocket transport", exc_info=True)

    async def _ensure_socket(self) -> websockets.ClientConnection:
        if self._socket is not None:
            return self._socket

        base_url = str(self._client.base_url)
        websocket_url = self._to_websocket_url(base_url)
        headers = {"Authorization": f"Bearer {self._client.api_key}"}
        open_timeout = min(
            self._timeout_seconds,
            self._MAX_OPEN_TIMEOUT_SECONDS,
        )
        self._socket = await asyncio.wait_for(
            websockets.connect(
                websocket_url,
                additional_headers=headers,
                open_timeout=open_timeout,
                close_timeout=open_timeout,
                max_size=None,
            ),
            timeout=open_timeout,
        )
        return self._socket

    async def _read_response(
        self, socket: websockets.ClientConnection, timing: dict[str, Any]
    ) -> dict[str, Any]:
        # Stage an ordered call manifest from complete items. Deltas cannot
        # supply actions. Authorize only after matching the terminal response.
        response_id = None
        prepared: dict[str, Any] = {}
        while True:
            event = json.loads(await socket.recv())
            kind = event.get("type")
            if kind in self._ERROR_EVENTS:
                raise ResponseStreamError("Unsuccessful Responses event")
            if kind == "response.created":
                if response_id is not None:
                    raise ResponseStreamError("Overlapping Responses streams")
                response_id = event["response"]["id"]
            elif kind == "response.output_item.done":
                item = event["item"]
                if item.get("type") == "computer_call":
                    call_id = item["call_id"]
                    if (
                        not call_id
                        or call_id in prepared
                        or item.get("status") != "completed"
                    ):
                        raise ResponseStreamError("Invalid completed item")
                    prepared[call_id] = item
                    timing["prepared_calls"] = len(prepared)
            elif kind in self._RESPONSE_DONE_EVENTS:
                response: dict[str, Any] = event["response"]
                if (
                    not response_id
                    or response.get("id") != response_id
                    or response.get("status") != "completed"
                ):
                    raise ResponseStreamError("Stale or incomplete response")
                calls = [
                    item
                    for item in response["output"]
                    if item.get("type") == "computer_call"
                ]
                if prepared and calls != list(prepared.values()):
                    raise ResponseStreamError(
                        "Computer calls changed before completion"
                    )
                return response

    @staticmethod
    def _to_websocket_url(base_url: str) -> str:
        normalized = base_url.rstrip("/")
        if normalized.startswith("https://"):
            normalized = "wss://" + normalized[len("https://") :]
        elif normalized.startswith("http://"):
            normalized = "ws://" + normalized[len("http://") :]
        if not normalized.endswith("/v1"):
            normalized = normalized.rstrip("/")
        return urljoin(normalized + "/", "responses")


__all__ = [
    "ComputerUseTransport",
    "OpenAIResponsesHTTPTransport",
    "OpenAIResponsesWebSocketTransport",
]
