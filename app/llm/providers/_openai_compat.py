"""Shared async HTTP/SSE transport base for OpenAI-compatible LLM providers."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.llm.base import BaseLLMProvider
from app.llm.exceptions import (
    LLMProviderError,
    ProviderAuthError,
    ProviderNetworkError,
    ProviderTimeoutError,
    map_http_status_error,
)
from app.llm.models import LLMGenerationResponse, LLMRequest, LLMStreamChunk
from app.models.schemas.chat import TokenUsage
from app.models.schemas.common import DependencyCheckResult


class OpenAICompatibleProvider(BaseLLMProvider):
    """Reusable HTTPX OpenAI-compatible chat/stream/health implementation."""

    def __init__(
        self,
        *,
        name: str,
        display_name: str,
        base_url: str,
        api_key: str | None,
        default_model: str,
        supported_models: tuple[str, ...],
        timeout_seconds: float = 30.0,
        extra_headers: dict[str, str] | None = None,
        use_max_completion_tokens: bool = False,
        omit_sampling_for_models_prefix: tuple[str, ...] = (),
        supports_tools_flag: bool = True,
        supports_vision_flag: bool = False,
        supports_json_flag: bool = True,
        supports_reasoning_flag: bool = False,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.display_name = display_name
        self._base_url = base_url.rstrip("/")
        self._api_key = (api_key or "").strip()
        self.default_model = default_model
        self.supported_models = supported_models
        self._timeout = timeout_seconds
        self._extra_headers = dict(extra_headers or {})
        self._use_max_completion_tokens = use_max_completion_tokens
        self._omit_sampling_prefixes = omit_sampling_for_models_prefix
        self._supports_tools = supports_tools_flag
        self._supports_vision = supports_vision_flag
        self._supports_json = supports_json_flag
        self._supports_reasoning = supports_reasoning_flag
        self._client = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def supports_tools(self) -> bool:
        return self._supports_tools

    def supports_vision(self) -> bool:
        return self._supports_vision

    def supports_json(self) -> bool:
        return self._supports_json

    def supports_reasoning(self) -> bool:
        return self._supports_reasoning

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout, connect=min(10.0, self._timeout)),
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        if not self.is_configured:
            raise ProviderAuthError(
                f"{self.display_name} API key is not configured.",
                provider=self.name,
            )
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            **self._extra_headers,
        }

    def _build_payload(
        self,
        request: LLMRequest,
        *,
        stream: bool,
    ) -> tuple[str, dict[str, Any]]:
        model_id = self.resolve_model(request.model, task=request.task)
        messages: list[dict[str, str]] = []
        if request.system_instruction:
            messages.append({"role": "system", "content": request.system_instruction})
        for msg in request.messages:
            messages.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}

        omit_sampling = bool(
            self._omit_sampling_prefixes
            and any(model_id.startswith(p) for p in self._omit_sampling_prefixes)
        )
        if not omit_sampling:
            if request.temperature is not None:
                payload["temperature"] = request.temperature
            if request.top_p is not None:
                payload["top_p"] = request.top_p

        if request.max_tokens is not None:
            token_key = "max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"
            payload[token_key] = request.max_tokens

        if request.json_mode and self._supports_json:
            payload["response_format"] = {"type": "json_object"}

        return model_id, payload

    def _extract_error_detail(self, response: httpx.Response) -> str:
        try:
            body = response.json()
            err = body.get("error") if isinstance(body, dict) else None
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(body, dict) and body.get("message"):
                return str(body["message"])
        except Exception:
            pass
        return response.text[:300] or f"HTTP {response.status_code}"

    async def generate(self, request: LLMRequest) -> LLMGenerationResponse:
        started = time.perf_counter()
        headers = self._headers()
        model_id, payload = self._build_payload(request, stream=False)
        client = self._get_client()

        try:
            response = await client.post("/chat/completions", headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"{self.display_name} request timed out: {exc}",
                provider=self.name,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderNetworkError(
                f"{self.display_name} transport error: {exc}",
                provider=self.name,
            ) from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            raise map_http_status_error(
                provider=self.name,
                status_code=response.status_code,
                detail=detail,
            )

        data = response.json()
        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        message_obj = first.get("message") or {}
        text = str(message_obj.get("content") or "").strip()
        if not text:
            raise map_http_status_error(
                provider=self.name,
                status_code=502,
                detail=f"{self.display_name} returned an empty response.",
            )

        usage_raw = data.get("usage") or {}
        prompt_tok = int(usage_raw.get("prompt_tokens", 0) or 0)
        comp_tok = int(usage_raw.get("completion_tokens", 0) or 0)
        tot_tok = int(usage_raw.get("total_tokens", 0) or (prompt_tok + comp_tok))

        return LLMGenerationResponse(
            text=text,
            provider=self.name,
            model=str(data.get("model") or model_id),
            usage=TokenUsage(
                prompt_tokens=prompt_tok,
                response_tokens=comp_tok,
                total_tokens=tot_tok,
            ),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            finish_reason=first.get("finish_reason"),
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        headers = self._headers()
        model_id, payload = self._build_payload(request, stream=True)
        client = self._get_client()

        try:
            async with client.stream(
                "POST",
                "/chat/completions",
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    raw_bytes = await response.aread()
                    detail = raw_bytes.decode("utf-8", errors="ignore")[:300]
                    try:
                        parsed = json.loads(detail)
                        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                            detail = str(parsed["error"].get("message") or detail)
                    except Exception:
                        pass
                    raise map_http_status_error(
                        provider=self.name,
                        status_code=response.status_code,
                        detail=detail or f"HTTP {response.status_code}",
                    )

                active_model = model_id
                async for line in response.aiter_lines():
                    cleaned = line.strip()
                    if not cleaned or not cleaned.startswith("data:"):
                        continue
                    data_str = cleaned[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_json = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if chunk_json.get("model"):
                        active_model = str(chunk_json["model"])

                    usage_obj: TokenUsage | None = None
                    if isinstance(chunk_json.get("usage"), dict):
                        u = chunk_json["usage"]
                        pt = int(u.get("prompt_tokens", 0) or 0)
                        ct = int(u.get("completion_tokens", 0) or 0)
                        tt = int(u.get("total_tokens", 0) or (pt + ct))
                        usage_obj = TokenUsage(
                            prompt_tokens=pt,
                            response_tokens=ct,
                            total_tokens=tt,
                        )

                    choices = chunk_json.get("choices") or []
                    delta_text = ""
                    finish_reason = None
                    if choices:
                        delta = choices[0].get("delta") or {}
                        delta_text = str(delta.get("content") or "")
                        finish_reason = choices[0].get("finish_reason")

                    if delta_text or usage_obj is not None or finish_reason:
                        yield LLMStreamChunk(
                            text=delta_text,
                            provider=self.name,
                            model=active_model,
                            usage=usage_obj,
                            finish_reason=finish_reason,
                        )
        except LLMProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"{self.display_name} stream timed out: {exc}",
                provider=self.name,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderNetworkError(
                f"{self.display_name} stream transport error: {exc}",
                provider=self.name,
            ) from exc

    async def count_tokens(self, request: LLMRequest) -> int:
        total_chars = len(request.system_instruction or "")
        for msg in request.messages:
            total_chars += len(msg.content) + 16
        return max(1, (total_chars + 3) // 4)

    async def health(self) -> DependencyCheckResult:
        if not self.is_configured:
            return DependencyCheckResult(
                status="disabled",
                detail=f"{self.display_name} API key is not configured.",
                metadata={"provider": self.name, "default_model": self.default_model},
            )
        started = time.perf_counter()
        client = self._get_client()
        try:
            resp = await client.get("/models", headers=self._headers(), timeout=8.0)
            latency = round((time.perf_counter() - started) * 1000, 2)
            if resp.status_code < 400:
                return DependencyCheckResult(
                    status="up",
                    latency_ms=latency,
                    detail=f"{self.display_name} API reachable.",
                    metadata={"provider": self.name, "default_model": self.default_model},
                )
            return DependencyCheckResult(
                status="down",
                latency_ms=latency,
                detail=f"{self.display_name} health returned HTTP {resp.status_code}.",
                metadata={"provider": self.name},
            )
        except Exception as exc:
            latency = round((time.perf_counter() - started) * 1000, 2)
            return DependencyCheckResult(
                status="down",
                latency_ms=latency,
                detail=f"{type(exc).__name__}: {exc}",
                metadata={"provider": self.name},
            )

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
