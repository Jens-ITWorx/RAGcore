"""Synchronous and asynchronous HTTP clients for RAGCore's real, implemented
`/v1/search`, `/v1/context`, and `/v1/answers` routes.

Retries only ever apply to the non-streaming request path, and only on
connection failures or a `503` response -- these three endpoints are
read-only queries with no side effects, so replaying the whole request is
safe. A `4xx` response is never retried: retrying a request the server has
already rejected as invalid or unauthorized cannot succeed. A started SSE
stream (`answer_stream`) is never retried by this SDK -- once bytes have
been read from a partially-consumed stream, silently restarting it could
double-attribute events to the caller, so a failed stream surfaces
immediately instead.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator, Sequence
from types import TracebackType
from typing import Any
from uuid import UUID

import httpx

from ragcore_sdk._version import __version__
from ragcore_sdk.errors import ProblemDetails, RAGCoreAPIError, RAGCoreConnectionError
from ragcore_sdk.models import (
    AnswerResponse,
    AnswerStreamEvent,
    AnswerStreamEventType,
    ContextResponse,
    SearchFilter,
    SearchResponse,
)

DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0)
_USER_AGENT = f"ragcore-sdk-python/{__version__}"
_RETRYABLE_STATUS = {503}
_DEFAULT_MAX_RETRIES = 3
_BACKOFF_BASE_SECONDS = 0.5


def _is_retryable(status_code: int) -> bool:
    return status_code in _RETRYABLE_STATUS


def _search_body(
    query: str,
    *,
    requested_space_ids: Sequence[UUID],
    profile: str,
    max_results: int,
    filters: SearchFilter | None,
    include_debug: bool,
    max_context_tokens: int | None = None,
    generation_profile: str | None = None,
    stream: bool | None = None,
) -> dict[str, object]:
    body: dict[str, object] = {
        "query": query,
        "requested_space_ids": [str(space_id) for space_id in requested_space_ids],
        "profile": profile,
        "max_results": max_results,
        "include_debug": include_debug,
    }
    if filters is not None:
        body["filters"] = filters.model_dump(mode="json", exclude_none=True)
    if max_context_tokens is not None:
        body["max_context_tokens"] = max_context_tokens
    if generation_profile is not None:
        body["generation_profile"] = generation_profile
    if stream is not None:
        body["stream"] = stream
    return body


def _problem_from_response(response: httpx.Response) -> ProblemDetails:
    try:
        payload: dict[str, Any] = response.json()
    except ValueError:
        payload = {
            "type": "about:blank",
            "title": "Error",
            "status": response.status_code,
            "code": "NON_PROBLEM_RESPONSE",
            "trace_id": "",
        }
    return ProblemDetails.from_json(payload)


def _raise_for_problem(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    raise RAGCoreAPIError(_problem_from_response(response))


def _parse_sse_lines(lines: Iterable[str]) -> Iterator[AnswerStreamEvent]:
    event_type: str | None = None
    data_lines: list[str] = []
    for line in lines:
        if line == "":
            if event_type is not None:
                data = json.loads("".join(data_lines)) if data_lines else {}
                yield AnswerStreamEvent(type=AnswerStreamEventType(event_type), data=data)
            event_type, data_lines = None, []
            continue
        if line.startswith("event:"):
            event_type = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").strip())
    if event_type is not None and data_lines:
        data = json.loads("".join(data_lines))
        yield AnswerStreamEvent(type=AnswerStreamEventType(event_type), data=data)


async def _parse_sse_lines_async(lines: AsyncIterable[str]) -> AsyncIterator[AnswerStreamEvent]:
    event_type: str | None = None
    data_lines: list[str] = []
    async for line in lines:
        if line == "":
            if event_type is not None:
                data = json.loads("".join(data_lines)) if data_lines else {}
                yield AnswerStreamEvent(type=AnswerStreamEventType(event_type), data=data)
            event_type, data_lines = None, []
            continue
        if line.startswith("event:"):
            event_type = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").strip())
    if event_type is not None and data_lines:
        data = json.loads("".join(data_lines))
        yield AnswerStreamEvent(type=AnswerStreamEventType(event_type), data=data)


class RAGCoreClient:
    """Synchronous RAGCore client for `/v1/search`, `/v1/context`, `/v1/answers`."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """`transport` is a test/advanced-usage hook (e.g. `httpx.ASGITransport`
        to point this client at an in-process app with no real network hop);
        production callers should leave it unset.
        """
        self._max_retries = max_retries
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers={"authorization": f"Bearer {token}", "user-agent": _USER_AGENT},
            transport=transport,
        )

    def __enter__(self) -> RAGCoreClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def __repr__(self) -> str:
        return f"RAGCoreClient(base_url={self._client.base_url!r})"

    def _post(self, path: str, body: dict[str, object]) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = self._client.post(path, json=body)
            except httpx.TransportError as error:
                if attempt >= self._max_retries:
                    raise RAGCoreConnectionError(type(error).__name__) from error
            else:
                if not _is_retryable(response.status_code) or attempt >= self._max_retries:
                    return response
            time.sleep(_BACKOFF_BASE_SECONDS * (2**attempt))
            attempt += 1

    def search(
        self,
        query: str,
        *,
        requested_space_ids: Sequence[UUID] = (),
        profile: str = "hybrid-v1",
        max_results: int = 10,
        filters: SearchFilter | None = None,
        include_debug: bool = False,
    ) -> SearchResponse:
        body = _search_body(
            query,
            requested_space_ids=requested_space_ids,
            profile=profile,
            max_results=max_results,
            filters=filters,
            include_debug=include_debug,
        )
        response = self._post("/v1/search", body)
        _raise_for_problem(response)
        return SearchResponse.model_validate(response.json())

    def context(
        self,
        query: str,
        *,
        requested_space_ids: Sequence[UUID] = (),
        profile: str = "hybrid-v1",
        max_results: int = 10,
        filters: SearchFilter | None = None,
        include_debug: bool = False,
        max_context_tokens: int = 8000,
    ) -> ContextResponse:
        body = _search_body(
            query,
            requested_space_ids=requested_space_ids,
            profile=profile,
            max_results=max_results,
            filters=filters,
            include_debug=include_debug,
            max_context_tokens=max_context_tokens,
        )
        response = self._post("/v1/context", body)
        _raise_for_problem(response)
        return ContextResponse.model_validate(response.json())

    def answer(
        self,
        query: str,
        *,
        requested_space_ids: Sequence[UUID] = (),
        profile: str = "hybrid-v1",
        max_results: int = 10,
        filters: SearchFilter | None = None,
        include_debug: bool = False,
        max_context_tokens: int = 8000,
        generation_profile: str = "answer-local-balanced-v1",
    ) -> AnswerResponse:
        body = _search_body(
            query,
            requested_space_ids=requested_space_ids,
            profile=profile,
            max_results=max_results,
            filters=filters,
            include_debug=include_debug,
            max_context_tokens=max_context_tokens,
            generation_profile=generation_profile,
            stream=False,
        )
        response = self._post("/v1/answers", body)
        _raise_for_problem(response)
        return AnswerResponse.model_validate(response.json())

    def answer_stream(
        self,
        query: str,
        *,
        requested_space_ids: Sequence[UUID] = (),
        profile: str = "hybrid-v1",
        max_results: int = 10,
        filters: SearchFilter | None = None,
        include_debug: bool = False,
        max_context_tokens: int = 8000,
        generation_profile: str = "answer-local-balanced-v1",
    ) -> Iterator[AnswerStreamEvent]:
        body = _search_body(
            query,
            requested_space_ids=requested_space_ids,
            profile=profile,
            max_results=max_results,
            filters=filters,
            include_debug=include_debug,
            max_context_tokens=max_context_tokens,
            generation_profile=generation_profile,
            stream=True,
        )
        try:
            with self._client.stream("POST", "/v1/answers", json=body) as response:
                if response.status_code >= 400:
                    response.read()
                    _raise_for_problem(response)
                yield from _parse_sse_lines(response.iter_lines())
        except httpx.TransportError as error:
            raise RAGCoreConnectionError(type(error).__name__) from error


class AsyncRAGCoreClient:
    """Asynchronous RAGCore client for `/v1/search`, `/v1/context`, `/v1/answers`."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """`transport` is a test/advanced-usage hook (e.g. `httpx.ASGITransport`
        to point this client at an in-process app with no real network hop);
        production callers should leave it unset.
        """
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            headers={"authorization": f"Bearer {token}", "user-agent": _USER_AGENT},
            transport=transport,
        )

    async def __aenter__(self) -> AsyncRAGCoreClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def __repr__(self) -> str:
        return f"AsyncRAGCoreClient(base_url={self._client.base_url!r})"

    async def _post(self, path: str, body: dict[str, object]) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = await self._client.post(path, json=body)
            except httpx.TransportError as error:
                if attempt >= self._max_retries:
                    raise RAGCoreConnectionError(type(error).__name__) from error
            else:
                if not _is_retryable(response.status_code) or attempt >= self._max_retries:
                    return response
            await asyncio.sleep(_BACKOFF_BASE_SECONDS * (2**attempt))
            attempt += 1

    async def search(
        self,
        query: str,
        *,
        requested_space_ids: Sequence[UUID] = (),
        profile: str = "hybrid-v1",
        max_results: int = 10,
        filters: SearchFilter | None = None,
        include_debug: bool = False,
    ) -> SearchResponse:
        body = _search_body(
            query,
            requested_space_ids=requested_space_ids,
            profile=profile,
            max_results=max_results,
            filters=filters,
            include_debug=include_debug,
        )
        response = await self._post("/v1/search", body)
        _raise_for_problem(response)
        return SearchResponse.model_validate(response.json())

    async def context(
        self,
        query: str,
        *,
        requested_space_ids: Sequence[UUID] = (),
        profile: str = "hybrid-v1",
        max_results: int = 10,
        filters: SearchFilter | None = None,
        include_debug: bool = False,
        max_context_tokens: int = 8000,
    ) -> ContextResponse:
        body = _search_body(
            query,
            requested_space_ids=requested_space_ids,
            profile=profile,
            max_results=max_results,
            filters=filters,
            include_debug=include_debug,
            max_context_tokens=max_context_tokens,
        )
        response = await self._post("/v1/context", body)
        _raise_for_problem(response)
        return ContextResponse.model_validate(response.json())

    async def answer(
        self,
        query: str,
        *,
        requested_space_ids: Sequence[UUID] = (),
        profile: str = "hybrid-v1",
        max_results: int = 10,
        filters: SearchFilter | None = None,
        include_debug: bool = False,
        max_context_tokens: int = 8000,
        generation_profile: str = "answer-local-balanced-v1",
    ) -> AnswerResponse:
        body = _search_body(
            query,
            requested_space_ids=requested_space_ids,
            profile=profile,
            max_results=max_results,
            filters=filters,
            include_debug=include_debug,
            max_context_tokens=max_context_tokens,
            generation_profile=generation_profile,
            stream=False,
        )
        response = await self._post("/v1/answers", body)
        _raise_for_problem(response)
        return AnswerResponse.model_validate(response.json())

    async def answer_stream(
        self,
        query: str,
        *,
        requested_space_ids: Sequence[UUID] = (),
        profile: str = "hybrid-v1",
        max_results: int = 10,
        filters: SearchFilter | None = None,
        include_debug: bool = False,
        max_context_tokens: int = 8000,
        generation_profile: str = "answer-local-balanced-v1",
    ) -> AsyncIterator[AnswerStreamEvent]:
        body = _search_body(
            query,
            requested_space_ids=requested_space_ids,
            profile=profile,
            max_results=max_results,
            filters=filters,
            include_debug=include_debug,
            max_context_tokens=max_context_tokens,
            generation_profile=generation_profile,
            stream=True,
        )
        try:
            async with self._client.stream("POST", "/v1/answers", json=body) as response:
                if response.status_code >= 400:
                    await response.aread()
                    _raise_for_problem(response)
                async for event in _parse_sse_lines_async(response.aiter_lines()):
                    yield event
        except httpx.TransportError as error:
            raise RAGCoreConnectionError(type(error).__name__) from error


__all__ = ["DEFAULT_TIMEOUT", "AsyncRAGCoreClient", "RAGCoreClient"]
