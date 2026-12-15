"""Provider boundary simulations. No socket, credential or desktop required."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from tests.benchmark_decisions import SMALL, STANDARD, advisory_path, fixture, match
from tests.realtime_pilot import Pilot, completed


def done(key="tab", call_id="call-1"):
    return {
        "type": "response.done",
        "response": {
            "id": "r",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "status": "completed",
                    "name": "navigate",
                    "call_id": call_id,
                    "arguments": json.dumps({"key": key}),
                }
            ],
        },
    }


@pytest.mark.parametrize(
    "bad",
    [
        "malformed",
        "unknown",
        "wrong",
        "failed",
        "partial",
        "duplicate",
        "previous",
        "extra",
    ],
)
def test_function_call_boundary(bad):
    event = done()
    result = event["response"]
    call = result["output"][0]
    if bad == "malformed":
        call["arguments"] = '{"key":'
    elif bad == "unknown":
        call["name"] = "delete"
    elif bad == "wrong":
        call["arguments"] = '{"key":"right"}'
    elif bad == "failed":
        result["status"] = "failed"
    elif bad == "partial":
        event["type"] = "response.function_call_arguments.delta"
    elif bad == "duplicate":
        result["output"].append(call)
    elif bad == "previous":
        result["id"] = "old"
    else:
        call["arguments"] = '{"key":"tab","extra":1}'
    with pytest.raises(ValueError):
        completed(event, "r", "tab")


class Stream:
    close_code = None

    def __init__(self):
        self.events = asyncio.Queue()
        self.sent = []
        self.closed = asyncio.Event()

    async def send(self, value):
        payload = json.loads(value)
        self.sent.append(payload)
        if payload["type"] == "conversation.item.create":
            self.events.put_nowait(
                {"type": "conversation.item.done", "item": payload["item"]}
            )

    async def recv(self):
        return json.dumps(await self.events.get())

    async def wait_closed(self):
        await self.closed.wait()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed.set()

    def reply(self, key="tab", call_id="call-1"):
        self.events.put_nowait({"type": "response.created", "response": {"id": "r"}})
        self.events.put_nowait(
            {"type": "response.function_call_arguments.delta", "delta": '{"key":"tab"}'}
        )
        self.events.put_nowait(done(key, call_id))


@pytest.fixture
def pilot(monkeypatch):
    subject = Pilot()
    subject.settings = subject.settings.model_copy(
        update={
            "cu_safety_policy": "auto_approve",
            "actions_computer_tool_allowed_domains": [],
            "actions_computer_tool_blocked_domains": [],
        }
    )
    monkeypatch.setattr(
        "tests.realtime_pilot.websockets.connect", lambda *a, **kw: Stream()
    )
    return subject


async def test_stop_resume_redirect_and_duplicate(pilot):
    read = AsyncMock(wraps=pilot.panel.read)
    pilot.panel.observation.read = read
    await pilot.start("tab")
    await pilot.sent.wait()
    old = pilot.socket
    await pilot.stop()
    assert old.closed.is_set()
    old.reply()
    await pilot.resume()
    await pilot.sent.wait()
    assert read.await_count == 2
    stale = pilot.socket
    await pilot.start("left")
    await pilot.sent.wait()
    assert not pilot.panel.keys and stale.closed.is_set()
    stream = pilot.socket
    stream.reply("left")
    await pilot.task
    assert pilot.panel.keys == ["ArrowLeft"]
    assert stream.sent[-1]["item"]["call_id"] == "call-1"
    with pytest.raises(ValueError):
        await pilot.resume()
    await pilot.start("tab")
    await pilot.sent.wait()
    pilot.socket.reply()
    await pilot.task
    assert pilot.rows[-1]["status"] == "stopped"
    assert pilot.panel.keys == ["ArrowLeft"]


@pytest.mark.parametrize("reason", ["closed", "interrupted", "stale", "revoked"])
async def test_disconnect_or_cancel_before_dispatch(pilot, reason):
    await pilot.start("tab")
    await pilot.sent.wait()
    stream = pilot.socket
    if reason == "closed":
        stream.close_code = 1000
    elif reason == "stale":
        pilot.panel.index = 2
    elif reason == "revoked":
        pilot.epoch += 1
    stream.reply()
    if reason == "interrupted":
        await pilot.stop()
    elif reason == "revoked":
        with pytest.raises(asyncio.CancelledError):
            await pilot.task
    else:
        await pilot.task
    assert not pilot.panel.keys
    assert not pilot.panel.observation.history


async def test_resume_cannot_replay_dispatched_input(pilot):
    await pilot.start("tab")
    await pilot.sent.wait()
    pilot.socket.reply()
    async with asyncio.timeout(2):
        while pilot.panel.held is None:
            await asyncio.sleep(0)
        with pytest.raises(ValueError):
            await pilot.resume()
    assert pilot.panel.held is None and pilot.panel.keys == ["Tab"]
    assert pilot.task is None


async def test_disconnect_during_held_key(pilot):
    await pilot.start("tab")
    await pilot.sent.wait()
    stream = pilot.socket
    stream.reply()
    async with asyncio.timeout(2):
        while pilot.panel.held is None:
            await asyncio.sleep(0)
        stream.closed.set()
        await pilot.task
    assert pilot.panel.held is None and pilot.panel.keys == ["Tab"]
    assert pilot.rows[-1]["status"] == "stopped"
    assert pilot.intent is None


def test_advisory_escalates_uncertainty_or_failure():
    assert advisory_path({"template": "visible"}) == ["template"]
    assert advisory_path({"template": "uncertain", SMALL: "absent"}) == [
        "template",
        SMALL,
    ]
    assert advisory_path({SMALL: "uncertain"}) == ["template", SMALL, STANDARD]
    assert advisory_path({}) == ["template", SMALL, STANDARD]


def test_unknown_dialog_is_deferred():
    templates = {fixture("open"): "visible", fixture("closed"): "absent"}
    assert match(fixture("different"), templates) == "uncertain"
    assert match(fixture("obscured"), templates) == "uncertain"
