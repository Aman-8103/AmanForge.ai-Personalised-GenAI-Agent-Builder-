"""Unified, budget-aware LLM client supporting OpenAI-compatible (Groq/OpenRouter/vLLM), Ollama, and Gemini."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from forgeai.config import ForgeConfig


class BudgetExceededError(RuntimeError):
    """Raised when token or wall-clock budget for a ForgeAI run is exhausted."""


class LLMConfigurationError(RuntimeError):
    """Raised when LLM backend configuration or credentials are missing/invalid."""


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    total_latency_ms: float = 0.0

    def add(self, prompt_t: int, completion_t: int, total_t: int, latency_ms: float) -> None:
        self.prompt_tokens += prompt_t
        self.completion_tokens += completion_t
        self.total_tokens += total_t if total_t > 0 else (prompt_t + completion_t)
        self.calls += 1
        self.total_latency_ms += latency_ms


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""


def extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract and parse a JSON object from imperfect open-model output."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Try direct parse first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"items": parsed}
    except json.JSONDecodeError:
        pass

    # Find outermost balanced braces
    start = text.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : i + 1]
                        # Fix trailing commas before } or ]
                        candidate_fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
                        try:
                            parsed = json.loads(candidate_fixed)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break

    # Last attempt: try array extraction
    arr_start = text.find("[")
    arr_end = text.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        candidate = re.sub(r",\s*([}\]])", r"\1", text[arr_start : arr_end + 1])
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return {"items": parsed}
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON object from LLM output:\n{raw[:600]}")


class LLMClient:
    """Resilient multi-provider LLM client with token & latency tracking."""

    def __init__(self, config: ForgeConfig) -> None:
        self.config = config
        self.usage = LLMUsage()
        self.start_time = time.perf_counter()
        self.session = requests.Session()

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.start_time

    def check_budget(self) -> None:
        if self.config.token_budget > 0 and self.usage.total_tokens >= self.config.token_budget:
            raise BudgetExceededError(
                f"Token budget reached ({self.usage.total_tokens}/{self.config.token_budget} tokens)."
            )
        if self.config.time_budget_sec > 0 and self.elapsed_seconds() >= self.config.time_budget_sec:
            raise BudgetExceededError(
                f"Time budget reached ({self.elapsed_seconds():.1f}s/{self.config.time_budget_sec}s)."
            )

    def _validate_config(self) -> None:
        provider = self.config.provider.lower()
        if provider == "openai_compat":
            is_local = any(h in self.config.base_url.lower() for h in ("localhost", "127.0.0.1"))
            if not is_local and not self.config.api_key:
                raise LLMConfigurationError(
                    "LLM_API_KEY is required for openai_compat remote endpoint "
                    f"({self.config.base_url}). Set it in .env or switch LLM_PROVIDER=ollama."
                )
        elif provider == "gemini":
            if not self.config.api_key:
                raise LLMConfigurationError("LLM_API_KEY is required for LLM_PROVIDER=gemini.")
        elif provider == "ollama":
            pass
        else:
            raise LLMConfigurationError(f"Unsupported LLM_PROVIDER: {self.config.provider}")

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 1200,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.check_budget()
        self._validate_config()

        target_model = model or self.config.model
        temp = self.config.temperature if temperature is None else temperature
        provider = self.config.provider.lower()

        last_err: Exception | None = None
        max_attempts = max(self.config.max_retries, 8)
        for attempt in range(max_attempts):
            t0 = time.perf_counter()
            try:
                if provider == "openai_compat":
                    resp = self._call_openai_compat(messages, target_model, temp, max_tokens, tools, json_mode)
                elif provider == "ollama":
                    resp = self._call_ollama(messages, target_model, temp, max_tokens, tools, json_mode)
                elif provider == "gemini":
                    resp = self._call_gemini(messages, target_model, temp, max_tokens, tools, json_mode)
                else:
                    raise LLMConfigurationError(f"Unsupported provider: {provider}")

                resp.latency_ms = (time.perf_counter() - t0) * 1000.0
                self.usage.add(resp.prompt_tokens, resp.completion_tokens, resp.total_tokens, resp.latency_ms)
                return resp

            except requests.HTTPError as exc:
                last_err = exc
                status = exc.response.status_code if exc.response is not None else 0
                full_body = exc.response.text if exc.response is not None else ""
                body = full_body[:400]
                # Retry on 429 / 5xx; also retry without json_mode or tools if 400 rejects response_format
                if status == 400 and json_mode:
                    json_mode = False
                    continue
                is_daily_exhausted = status == 429 and ("PerDay" in full_body or "per_day" in full_body)
                if status in (429, 500, 502, 503, 504) and not is_daily_exhausted and attempt < max_attempts - 1:
                    wait_s = min(65.0, 2.0 * (2 ** attempt))
                    if exc.response is not None:
                        ra = exc.response.headers.get("retry-after")
                        if ra:
                            try:
                                wait_s = max(wait_s, min(70.0, float(ra) + 1.0))
                            except ValueError:
                                pass
                        m_wait = re.search(
                            r'(?:(?:try again|retry)\s+in|"retryDelay"\s*:\s*")\s*(\d+(?:\.\d+)?)s',
                            full_body,
                            re.IGNORECASE,
                        )
                        if m_wait:
                            wait_s = max(wait_s, min(70.0, float(m_wait.group(1)) + 1.5))
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"LLM HTTP {status} error: {body}") from exc
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                if attempt < self.config.max_retries - 1:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                raise RuntimeError(f"LLM request failed after retries: {exc}") from exc

        raise RuntimeError(f"LLM call failed: {last_err}")

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1800,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Request JSON output and parse robustly, with one automatic repair retry on malformed JSON."""
        resp = self.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        try:
            return extract_json_object(resp.content), resp
        except ValueError as first_err:
            # Repair turn for small imperfect open models
            repair_msgs = messages + [
                {"role": "assistant", "content": resp.content},
                {
                    "role": "user",
                    "content": (
                        f"Your previous response was not valid JSON ({first_err}). "
                        "Return ONLY a single valid JSON object matching the requested schema. No markdown fences or commentary."
                    ),
                },
            ]
            repair_resp = self.chat(
                messages=repair_msgs,
                model=model,
                temperature=0.0,
                max_tokens=max_tokens,
                json_mode=True,
            )
            parsed = extract_json_object(repair_resp.content)
            repair_resp.total_tokens += resp.total_tokens
            repair_resp.latency_ms += resp.latency_ms
            return parsed, repair_resp

    def _call_openai_compat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
        json_mode: bool,
    ) -> LLMResponse:
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        is_gpt_oss = "gpt-oss" in model.lower()
        effective_max_tokens = max(max_tokens, 2500) if is_gpt_oss else max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max_tokens,
        }
        if is_gpt_oss:
            payload["reasoning_effort"] = "low"
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}

        r = self.session.post(url, headers=headers, json=payload, timeout=self.config.request_timeout_sec)
        if r.status_code == 400 and "reasoning_effort" in payload:
            payload.pop("reasoning_effort", None)
            r = self.session.post(url, headers=headers, json=payload, timeout=self.config.request_timeout_sec)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        raw_content = choice.get("content") or ""
        clean_content = re.sub(r"<think>[\s\S]*?</think>", "", raw_content, flags=re.IGNORECASE).strip()
        if not clean_content and not choice.get("tool_calls"):
            reasoning_txt = choice.get("reasoning") or ""
            if "{" in reasoning_txt and "}" in reasoning_txt:
                clean_content = reasoning_txt
            else:
                raise ValueError("Model returned empty content (reasoning exhausted max_tokens).")
        return LLMResponse(
            content=clean_content,
            tool_calls=choice.get("tool_calls") or [],
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
            model=data.get("model", model),
        )

    def _call_ollama(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
        json_mode: bool,
    ) -> LLMResponse:
        url = self.config.base_url.rstrip("/") + "/api/chat"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": 8192,
            },
        }
        if tools:
            payload["tools"] = tools
        elif json_mode:
            payload["format"] = "json"

        is_local = any(h in url.lower() for h in ("localhost", "127.0.0.1"))
        req_kwargs: dict[str, Any] = {"json": payload, "timeout": self.config.request_timeout_sec}
        if is_local:
            req_kwargs["proxies"] = {"http": None, "https": None}

        r = self.session.post(url, **req_kwargs)
        if r.status_code == 400 and "think" in payload:
            payload.pop("think", None)
            r = self.session.post(url, **req_kwargs)
        r.raise_for_status()
        data = r.json()
        msg = data.get("message") or {}
        raw_tc = msg.get("tool_calls") or []
        norm_tc: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_tc):
            fn = tc.get("function") or {}
            norm_tc.append(
                {
                    "id": tc.get("id", f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", {}),
                    },
                }
            )
        p_tok = int(data.get("prompt_eval_count", 0))
        c_tok = int(data.get("eval_count", 0))
        raw_content = msg.get("content") or ""
        clean_content = re.sub(r"<think>[\s\S]*?</think>", "", raw_content, flags=re.IGNORECASE).strip()
        return LLMResponse(
            content=clean_content,
            tool_calls=norm_tc,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            model=data.get("model", model),
        )

    @classmethod
    def _sanitize_gemini_schema(cls, schema: Any) -> Any:
        """Convert JSON Schema to Gemini OpenAPI 3.0 Schema subset (no additionalProperties or empty OBJECT)."""
        if not isinstance(schema, dict):
            return schema
        unsupported = {"additionalProperties", "$schema", "$defs", "$ref", "default", "title"}
        cleaned: dict[str, Any] = {k: v for k, v in schema.items() if k not in unsupported}

        if cleaned.get("type") == "object":
            props = cleaned.get("properties")
            if not isinstance(props, dict) or not props:
                desc = str(cleaned.get("description") or "").strip()
                hint = "Pass as a JSON object string, e.g. '{\"column\": \"value\"}'."
                return {
                    "type": "string",
                    "description": f"{desc} {hint}".strip() if desc else hint,
                }
            cleaned["properties"] = {
                pk: cls._sanitize_gemini_schema(pv) for pk, pv in props.items()
            }
        elif cleaned.get("type") == "array" and "items" in cleaned:
            cleaned["items"] = cls._sanitize_gemini_schema(cleaned["items"])
        return cleaned

    def _call_gemini(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
        json_mode: bool,
    ) -> LLMResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={self.config.api_key}"
        )
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        pending_native_fc = False
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content") or ""
            if role == "system":
                system_parts.append(content)
            elif role == "assistant":
                tcs = m.get("tool_calls") or []
                native_parts = (
                    [tc["_gemini_part"] for tc in tcs if isinstance(tc, dict) and tc.get("_gemini_part")]
                    if tools
                    else []
                )
                if tools and native_parts and len(native_parts) == len(tcs):
                    parts_out: list[dict[str, Any]] = []
                    if content:
                        parts_out.append({"text": content})
                    parts_out.extend(native_parts)
                    contents.append({"role": "model", "parts": parts_out})
                    pending_native_fc = True
                else:
                    pending_native_fc = False
                    if content:
                        contents.append({"role": "model", "parts": [{"text": content}]})
            elif role == "tool":
                if pending_native_fc:
                    fr_part = {
                        "functionResponse": {
                            "name": m.get("name", ""),
                            "response": {"result": content},
                        }
                    }
                    if (
                        contents
                        and contents[-1].get("role") == "user"
                        and contents[-1].get("parts")
                        and "functionResponse" in contents[-1]["parts"][0]
                    ):
                        contents[-1]["parts"].append(fr_part)
                    else:
                        contents.append({"role": "user", "parts": [fr_part]})
                else:
                    txt_part = {"text": f"[Verified Tool Output — {m.get('name', 'tool')}]: {content}"}
                    if contents and contents[-1].get("role") == "user" and all("text" in p for p in contents[-1]["parts"]):
                        contents[-1]["parts"].append(txt_part)
                    else:
                        contents.append({"role": "user", "parts": [txt_part]})
            else:
                pending_native_fc = False
                if content:
                    txt_part = {"text": content}
                    if contents and contents[-1].get("role") == "user" and all("text" in p for p in contents[-1]["parts"]):
                        contents[-1]["parts"].append(txt_part)
                    else:
                        contents.append({"role": "user", "parts": [txt_part]})

        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max(max_tokens, 2048),
        }
        if json_mode and not tools:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["function"]["name"],
                            "description": t["function"]["description"],
                            "parameters": self._sanitize_gemini_schema(t["function"]["parameters"]),
                        }
                        for t in tools
                    ]
                }
            ]

        r = self.session.post(url, json=payload, timeout=self.config.request_timeout_sec)
        r.raise_for_status()
        data = r.json()
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        texts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for idx, p in enumerate(parts):
            if "text" in p and not p.get("thought"):
                texts.append(p["text"])
            if "functionCall" in p:
                fc = p["functionCall"]
                tool_calls.append(
                    {
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {
                            "name": fc.get("name", ""),
                            "arguments": fc.get("args", {}),
                        },
                        "_gemini_part": p,
                    }
                )
        usage = data.get("usageMetadata") or {}
        joined_text = "\n".join(texts).strip()
        if not joined_text and not tool_calls:
            finish_reason = cand.get("finishReason") or "UNKNOWN"
            raise ValueError(f"Gemini returned empty candidate (finishReason={finish_reason}).")
        return LLMResponse(
            content=joined_text,
            tool_calls=tool_calls,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
            total_tokens=int(usage.get("totalTokenCount", 0)),
            model=model,
        )
