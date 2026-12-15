import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Optional

import httpx

from .config import settings

logger = logging.getLogger("atomic.upstream")


class UpstreamError(Exception):
    pass


class UpstreamClient:
    def __init__(self) -> None:
        self._base_url = settings.upstream_base_url.rstrip("/")
        self._api_key = settings.resolved_api_key()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        message = await self.complete_raw(
            messages,
            model,
            json_mode=json_mode,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        return message.get("content") or ""

    async def complete_raw(
        self,
        messages: list[dict[str, Any]],
        model: str,
        json_mode: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        temperature: Optional[float] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            payload["temperature"] = temperature
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls

        payload_chars = len(json.dumps(payload, default=str))
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            resp = await client.post(
                f"{self._base_url}/v1/chat/completions",
                headers=self._headers(),
                json=payload,
            )
        duration_ms = (time.perf_counter() - started) * 1000
        if resp.status_code >= 400:
            logger.warning(
                "upstream_complete model=%s status=%s duration_ms=%.0f payload_chars=%d max_tokens=%s",
                model, resp.status_code, duration_ms, payload_chars, payload.get("max_tokens"),
            )
            raise UpstreamError(f"Upstream error {resp.status_code}: {resp.text}")

        data = resp.json()
        usage = data.get("usage") or {}
        logger.info(
            "upstream_complete model=%s duration_ms=%.0f payload_chars=%d max_tokens=%s "
            "prompt_tokens=%s completion_tokens=%s",
            model, duration_ms, payload_chars, payload.get("max_tokens"),
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
        )
        choices = data.get("choices") or []
        if not choices:
            raise UpstreamError(f"Upstream returned no choices: {data}")
        choice = choices[0]
        message = choice["message"]
        message.setdefault("finish_reason", choice.get("finish_reason"))
        return message

    async def _stream_raw_chunks(
        self,
        messages: list[dict[str, Any]],
        model: str,
        json_mode: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls

        # La medición empieza antes de abrir el stream: algunos proveedores
        # no mandan los headers hasta terminar de generar, y medir recién
        # ahí reportaría un ttft/duración falsamente cercanos a cero (solo
        # el flush final ya buferado). El ttft del engine ya medía bien
        # porque su cronómetro arranca antes de llamar a stream_raw.
        payload_chars = len(json.dumps(payload, default=str))
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            async with client.stream(
                "POST",
                f"{self._base_url}/v1/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise UpstreamError(f"Upstream error {resp.status_code}: {body.decode()}")
                ttft_ms: Optional[float] = None
                chunk_count = 0
                usage: dict[str, Any] = {}
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:"):].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - started) * 1000
                    chunk_count += 1
                    yield choices[0]
                logger.info(
                    "upstream_stream model=%s duration_ms=%.0f ttft_ms=%s chunks=%d payload_chars=%d "
                    "prompt_tokens=%s completion_tokens=%s",
                    model, (time.perf_counter() - started) * 1000,
                    f"{ttft_ms:.0f}" if ttft_ms is not None else None,
                    chunk_count, payload_chars,
                    usage.get("prompt_tokens"), usage.get("completion_tokens"),
                )

    async def stream(
        self,
        messages: list[dict[str, Any]],
        model: str,
        json_mode: bool = False,
    ) -> AsyncIterator[str]:
        async for choice in self._stream_raw_chunks(messages, model, json_mode=json_mode):
            piece = choice.get("delta", {}).get("content")
            if piece:
                yield piece

    async def stream_raw(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        async for choice in self._stream_raw_chunks(
            messages,
            model,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            parallel_tool_calls=parallel_tool_calls,
        ):
            yield {
                "delta": choice.get("delta", {}),
                "finish_reason": choice.get("finish_reason"),
            }
