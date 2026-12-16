"""Regression tests for web_fetch extract_mode pass-through.

Pins the fix for the silent drop of the `extract_mode` tool parameter in
ToolExecutor's web_fetch dispatch, and the AgentToolsMixin parameter rename
(prompt -> extract_mode) that made the pass-through explicit.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from agents.react_loop import ToolExecutor
from agents.agent_tools_mixin import AgentToolsMixin


class _RecordingAgent:
    """Fake agent whose web_fetch_async records its arguments."""

    def __init__(self):
        self.calls = []

    async def web_fetch_async(self, url, extract_mode="text"):
        self.calls.append((url, extract_mode))
        return f"fetched:{url}:{extract_mode}"


class _SyncRecordingAgent:
    """Fake agent exposing only the sync web_fetch."""

    def __init__(self):
        self.calls = []

    def web_fetch(self, url, extract_mode="text"):
        self.calls.append((url, extract_mode))
        return f"fetched:{url}:{extract_mode}"


def test_web_fetch_passes_extract_mode_through():
    agent = _RecordingAgent()
    executor = ToolExecutor(agent)

    asyncio.run(executor.execute({
        "tool": "web_fetch",
        "url": "https://example.com/docs",
        "extract_mode": "markdown",
    }))

    assert agent.calls == [("https://example.com/docs", "markdown")]


def test_web_fetch_defaults_to_text_mode():
    agent = _RecordingAgent()
    executor = ToolExecutor(agent)

    asyncio.run(executor.execute({
        "tool": "web_fetch",
        "url": "https://example.com",
    }))

    assert agent.calls == [("https://example.com", "text")]


def test_web_fetch_sync_agent_receives_extract_mode():
    """Agents exposing only sync web_fetch must also get the mode."""
    agent = _SyncRecordingAgent()
    executor = ToolExecutor(agent)

    asyncio.run(executor.execute({
        "tool": "web_fetch",
        "url": "https://example.com/api",
        "extract_mode": "raw",
    }))

    assert agent.calls == [("https://example.com/api", "raw")]


def _make_fetch_mixin():
    mixin = AgentToolsMixin.__new__(AgentToolsMixin)
    fetch = AsyncMock()
    fetch.return_value = MagicMock(success=True, data="content")
    mixin.tools = MagicMock()
    mixin.tools.web_fetch.fetch = fetch
    return mixin, fetch


def test_mixin_web_fetch_async_forwards_extract_mode():
    """The mixin's second parameter must land in fetch()'s extract_mode."""
    mixin, fetch = _make_fetch_mixin()

    asyncio.run(mixin.web_fetch_async("https://example.com", "raw"))

    fetch.assert_called_once_with("https://example.com", "raw")


def test_mixin_web_fetch_sync_wrapper_forwards_extract_mode():
    """The sync wrapper must forward extract_mode to web_fetch_async."""
    mixin, fetch = _make_fetch_mixin()

    mixin.web_fetch("https://example.com", "markdown")

    fetch.assert_called_once_with("https://example.com", "markdown")
