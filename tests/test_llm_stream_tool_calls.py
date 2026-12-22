"""Tests for streaming tool-call parsing."""

import asyncio
from types import SimpleNamespace

from app.llm import client


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self._iter = iter(self._chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


def _chunk(tool_calls=None, content=None, finish_reason=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=None,
    )


def _tool_delta(index, *, name=None, arguments=None, tool_id=None):
    return SimpleNamespace(
        index=index,
        id=tool_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_stream_tool_response_tolerates_mixed_index_types():
    """Some gateways stream tool index as "0" on some chunks and 0 on others."""

    chunks = [
        _chunk([_tool_delta(0, name="lookup_main_knowledge_term", arguments="{\"term\":")]),
        _chunk([_tool_delta("0", arguments="\"GMS\"}")]),
        _chunk(finish_reason="tool_calls"),
    ]

    async def run():
        return await client._parse_stream_tool_response(_FakeStream(chunks), None)

    result = asyncio.run(run())
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.name == "lookup_main_knowledge_term"
    assert call.arguments == '{"term":"GMS"}'


def test_stream_tool_response_orders_multiple_indices():
    chunks = [
        _chunk([_tool_delta(1, name="second", arguments="{}")]),
        _chunk([_tool_delta("0", name="first", arguments="{}")]),
        _chunk(finish_reason="tool_calls"),
    ]

    async def run():
        return await client._parse_stream_tool_response(_FakeStream(chunks), None)

    result = asyncio.run(run())
    assert [c.name for c in result.tool_calls] == ["first", "second"]


def test_normalize_tool_index_falls_back_to_zero():
    assert client._normalize_tool_index("2") == 2
    assert client._normalize_tool_index(3) == 3
    assert client._normalize_tool_index(None) == 0
    assert client._normalize_tool_index("bogus") == 0
    assert client._normalize_tool_index(True) == 0
