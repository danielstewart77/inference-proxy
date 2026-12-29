"""Chat Completions endpoint.

The handler picks one of three upstream strategies based on the deployment's
target_uri:

  - `/openai/responses`  → translate Chat Completions ⇄ Responses API
  - `/v1/messages`       → translate Chat Completions ⇄ Anthropic Messages
                            (see `app/proxy/chat_to_anthropic.py`)
  - `/chat/completions`  → forward the body unchanged (native chat upstream,
                            e.g. Foundry Models-as-a-Service: DeepSeek, Kimi,
                            gpt-oss)

A caller on this endpoint therefore reaches every model the proxy serves
without knowing which vendor or wire is behind the name it asked for.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import AsyncIterator, Optional
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app import usage
from app.auth import resolve_principal, resolve_requester_role, validate_api_key
from app.azure import post_with_retries
from app.config import config
from app.db import get_session
from app.deployments import (
    HARNESS_HEADER,
    DeploymentTarget,
    build_upstream_headers,
    reject_wrong_protocol,
    resolve_deployment,
)
from app.proxy.anthropic import (
    anthropic_upstream_headers,
    apply_cache_breakpoints,
    apply_oauth_system_prompt,
)
from app.proxy.chat_to_anthropic import (
    CONTEXT_OVERFLOW_STOP,
    UntranslatableRequest,
    _as_count,
    stream_anthropic_to_completions,
    transform_anthropic_to_completions,
    transform_to_anthropic_messages,
)
from app.proxy.overflow import overflow_body, overflow_error, overflow_message
from app.utils import log

router = APIRouter()
ENDPOINT_LABEL = "chat_completions"


# ---------- Translations (only used when upstream is /openai/responses) ----------


def _responses_tools(tools: object) -> list[dict]:
    """Chat Completions tool declarations as Responses API tool declarations.

    The Responses API flattens what Chat Completions nests: name, description
    and parameters sit on the tool itself rather than under `function`. A tool
    left in the nested shape is rejected, and a tool not copied at all is a
    turn the model answers in prose because it was never offered one.
    """
    out: list[dict] = []
    if not isinstance(tools, list):
        return out
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not name:
            # A provider-native tool — `web_search_preview` and friends — has
            # no function name, and the Responses API takes it as it stands.
            # Dropping it would leave the model unable to do the one thing it
            # was offered.
            out.append(tool)
            continue
        declared: dict = {
            "type": "function",
            "name": name,
            "parameters": fn.get("parameters")
            or fn.get("input_schema")
            or {"type": "object", "properties": {}},
        }
        description = fn.get("description")
        if description:
            declared["description"] = description
        if "strict" in fn:
            declared["strict"] = fn["strict"]
        out.append(declared)
    return out


def _responses_tool_choice(tool_choice: object) -> object | None:
    """`tool_choice` in the Responses API's own spelling.

    The bare strings carry across unchanged; a named function loses the
    `function` wrapper, same as the declarations do.
    """
    if isinstance(tool_choice, str):
        return tool_choice if tool_choice.lower() in ("auto", "required", "none") else None
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        name = (fn.get("name") if isinstance(fn, dict) else fn) or tool_choice.get("name")
        if isinstance(name, str) and name:
            return {"type": "function", "name": name}
    return None


def _responses_content(content: object, *, role: str) -> object:
    """A Chat Completions `content` in the Responses API's own spelling.

    The Responses API reads `input_text` and `input_image` — `input_image`
    taking its url as a plain string, not an object — and refuses the chat
    spellings. A part list forwarded unconverted therefore 400s on every
    Responses-backed model the moment a caller attaches an image, which is
    requirement 4 on this endpoint's other target wire.
    """
    if not isinstance(content, list):
        return content
    text_type = "output_text" if role == "assistant" else "input_text"
    out: list[dict] = []
    for part in content:
        if isinstance(part, str):
            out.append({"type": text_type, "text": part})
            continue
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("text", "input_text", "output_text"):
            out.append({"type": text_type, "text": part.get("text") or ""})
        elif kind in ("image_url", "image", "input_image"):
            url = part.get("image_url") or part.get("url")
            if isinstance(url, dict):
                url = url.get("url")
            if isinstance(url, str) and url:
                out.append({"type": "input_image", "image_url": url})
            else:
                raise UntranslatableRequest("an image part carries no url")
        else:
            raise UntranslatableRequest(
                f"a content part of type {kind!r} has no Responses API equivalent"
            )
    return out


def _responses_input_items(messages: list) -> list[dict]:
    """Non-system Chat Completions messages as Responses API input items.

    A tool round trip is two items rather than two messages: the assistant's
    call becomes a `function_call` carrying its arguments as the same JSON
    string it arrived as, and the caller's reply becomes a
    `function_call_output` keyed to the same `call_id`. Replaying them as
    chat messages instead drops both — the Responses API has no `tool` role
    and ignores `tool_calls` on a message — so a multi-step tool
    conversation never progresses past its first call.
    """
    items: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")

        if role == "tool":
            output = msg.get("content")
            if not isinstance(output, str):
                output = json.dumps(output) if output is not None else ""
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id") or msg.get("id") or "",
                    "output": output,
                }
            )
            continue

        if role == "assistant" and msg.get("tool_calls"):
            content = msg.get("content")
            if content:
                items.append(
                    {
                        "role": "assistant",
                        "content": _responses_content(content, role="assistant"),
                    }
                )
            for call in msg["tool_calls"]:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") or {}
                arguments = fn.get("arguments")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments or {})
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id") or "",
                        "name": fn.get("name") or "",
                        "arguments": arguments,
                    }
                )
            continue

        if isinstance(msg.get("content"), list):
            msg = {**msg, "content": _responses_content(msg["content"], role=role or "user")}
        items.append(msg)
    return items


def transform_to_responses_format(copilot_request: dict, streaming: bool, model: str) -> dict:
    """Chat Completions request -> Azure Responses API request body."""
    messages = copilot_request.get("messages", [])

    instructions: str | None = None
    conversation: list[dict] = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
            content = msg.get("content", "")
            instructions = f"{instructions}\n{content}" if instructions else content
        else:
            conversation.append(msg)

    azure_request: dict = {
        "model": model,
        "input": _responses_input_items(conversation),
        "stream": streaming,
        "store": False,
    }
    if instructions:
        azure_request["instructions"] = instructions

    tools = _responses_tools(copilot_request.get("tools"))
    if tools:
        azure_request["tools"] = tools
        choice = _responses_tool_choice(copilot_request.get("tool_choice"))
        if choice is not None:
            azure_request["tool_choice"] = choice

    param_map = {
        "temperature": "temperature",
        "max_tokens": "max_output_tokens",
        "top_p": "top_p",
        "stop": "stop",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
    }
    for src, dst in param_map.items():
        if src in copilot_request:
            azure_request[dst] = copilot_request[src]

    return azure_request


def _map_finish_reason(status: str) -> str:
    return {"completed": "stop", "incomplete": "length", "cancelled": "stop"}.get(status, "stop")


def _map_usage(responses_usage: object) -> Optional[dict]:
    """The Responses API's usage block as an OpenAI `usage` object, or None.

    The two wires agree on what the prompt total means — Responses'
    `input_tokens` already includes the cached prefix, as `prompt_tokens`
    does — so the figure is relayed as it came. What they must not disagree
    on is absence: an upstream that reported nothing is relayed as nothing.
    A fabricated zero is read by every consumer as a measurement, and a
    conversation measured at zero is never rotated.
    """
    if not isinstance(responses_usage, dict):
        return None
    prompt = _as_count(responses_usage.get("input_tokens"))
    if not prompt:
        return None
    completion = _as_count(responses_usage.get("output_tokens")) or 0
    total = _as_count(responses_usage.get("total_tokens"))
    usage: dict = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total if total is not None else prompt + completion,
    }
    cached = _as_count((responses_usage.get("input_tokens_details") or {}).get("cached_tokens"))
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    reasoning = _as_count(
        (responses_usage.get("output_tokens_details") or {}).get("reasoning_tokens")
    )
    if reasoning is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return usage


def transform_response_to_completions(azure_response: dict, model: str) -> dict:
    """Azure Responses API response body -> Chat Completions response body."""
    output_items = azure_response.get("output", []) or []

    tool_calls: list[dict] = []
    parts: list[str] = []
    for item in output_items:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for part in item.get("content", []) or []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    parts.append(part.get("text", ""))
        elif item.get("type") == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id") or "",
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )

    assistant_content = azure_response.get("output_text")
    if assistant_content is None:
        assistant_content = "".join(parts)

    message: dict = {"role": "assistant", "content": assistant_content}
    if tool_calls:
        message["tool_calls"] = tool_calls

    finish_reason = _map_finish_reason(azure_response.get("status", "completed"))
    if tool_calls and finish_reason == "stop":
        finish_reason = "tool_calls"

    completion: dict = {
        "id": f"chatcmpl-{azure_response.get('id', uuid.uuid4().hex[:29])}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
    }
    usage = _map_usage(azure_response.get("usage"))
    if usage is not None:
        completion["usage"] = usage
    return completion


async def stream_responses_to_completions(
    response: httpx.Response, model: str, *, usage_holder: Optional[dict] = None
) -> AsyncIterator[str]:
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
    created = int(time.time())

    initial = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
        ],
    }
    yield f"data: {json.dumps(initial)}\n\n"

    # Responses addresses a streamed tool call by its own output index; Chat
    # Completions numbers tool calls among themselves. Text and function-call
    # items interleave, so the two are counted separately or an SDK
    # reassembling by index sees gaps where the prose was.
    tool_index_for_item: dict[str, int] = {}
    next_tool_index = 0
    saw_tool_call = False
    finish_reason = "stop"

    async for line in response.aiter_lines():
        if not line.strip():
            continue
        if line.startswith("event:"):
            continue
        if not line.startswith("data:"):
            continue

        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break

        try:
            event_data = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        event_type = event_data.get("type", "")

        if event_type == "response.output_item.added":
            item = event_data.get("item") or {}
            if item.get("type") == "function_call":
                saw_tool_call = True
                index = next_tool_index
                next_tool_index += 1
                key = item.get("id") or item.get("call_id") or str(
                    event_data.get("output_index")
                )
                tool_index_for_item[key] = index
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": index,
                                        "id": item.get("call_id") or item.get("id") or "",
                                        "type": "function",
                                        "function": {
                                            "name": item.get("name", ""),
                                            "arguments": "",
                                        },
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk)}\n\n"

        elif event_type == "response.function_call_arguments.delta":
            key = event_data.get("item_id") or str(event_data.get("output_index"))
            index = tool_index_for_item.get(key)
            if index is None:
                index = next_tool_index
                next_tool_index += 1
                tool_index_for_item[key] = index
                saw_tool_call = True
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "function": {
                                        "arguments": event_data.get("delta", "")
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        elif event_type == "response.output_text.delta":
            delta_text = event_data.get("delta", "")
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "delta": {"content": delta_text}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        elif event_type in ("response.completed", "response.incomplete"):
            # Both end a served turn: `incomplete` is the one that ran out of
            # output budget, and it carries the counts just the same.
            completed = event_data.get("response") or {}
            if usage_holder is not None:
                usage_holder.update(completed.get("usage") or {})
            status = completed.get("status") or (
                "incomplete" if event_type == "response.incomplete" else "completed"
            )
            finish_reason = _map_finish_reason(status)
            if saw_tool_call and finish_reason == "stop":
                finish_reason = "tool_calls"
            final = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": finish_reason}
                ],
            }
            # The counts ride the finish chunk, and only when the upstream
            # gave some: a caller sizing its conversation from this chunk
            # reads a fabricated zero as an empty context.
            reported = _map_usage(completed.get("usage"))
            if reported is not None:
                final["usage"] = reported
            yield f"data: {json.dumps(final)}\n\n"

        elif event_type in ("response.failed", "error"):
            # A turn that failed after the 200. Passed on in the shape an
            # OpenAI client raises on — never followed by a terminator that
            # says the turn completed — and an overflow named as one, so the
            # caller rotates instead of retrying the same oversized prompt.
            failure = (
                (event_data.get("response") or {}).get("error")
                if event_type == "response.failed"
                else event_data.get("error")
            )
            if not isinstance(failure, dict):
                failure = {"message": str(failure or "upstream stream error")}
            overflow = overflow_message(failure)
            error = overflow_error(overflow) if overflow else {
                "message": failure.get("message") or "upstream stream error",
                "type": failure.get("type") or "api_error",
                "code": failure.get("code"),
            }
            yield f"data: {json.dumps({'error': error})}\n\n"
            return

    yield "data: [DONE]\n\n"


# ---------- Routes ----------


@router.post("/openai/deployments/{deployment}/chat/completions")
async def chat_completions_azure_style(
    deployment: str,
    request: Request,
    authorization: str | None = Header(None),
    api_key: str | None = Header(None, alias="api-key"),
    session: AsyncSession = Depends(get_session),
):
    return await _handle_completions(
        request, authorization, deployment, api_key, session=session
    )


@router.post("/v1/chat/completions")
async def chat_completions_openai_style(
    request: Request,
    authorization: str | None = Header(None),
    api_key: str | None = Header(None, alias="api-key"),
    session: AsyncSession = Depends(get_session),
):
    return await _handle_completions(
        request, authorization, api_key_header=api_key, session=session
    )


@router.post("/openai/v1/chat/completions")
async def chat_completions_vs_style(
    request: Request,
    authorization: str | None = Header(None),
    api_key: str | None = Header(None, alias="api-key"),
    session: AsyncSession = Depends(get_session),
):
    return await _handle_completions(
        request, authorization, api_key_header=api_key, session=session
    )


async def _handle_completions(
    request: Request,
    authorization: str | None,
    deployment_override: str | None = None,
    api_key_header: str | None = None,
    *,
    session: AsyncSession,
):
    started_at = time.time()
    if not validate_api_key(authorization, api_key_header):
        raise HTTPException(
            status_code=401 if not (authorization or api_key_header) else 403,
            detail="Invalid API key",
        )
    principal = resolve_principal(authorization, api_key_header)
    is_admin = resolve_requester_role(authorization, api_key_header) == "admin"

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON in request body")

    return await forward_chat_completion(
        session, body,
        model=deployment_override or body.get("model"),
        harness=request.headers.get(HARNESS_HEADER),
        is_admin=is_admin, principal=principal, request=request,
        started_at=started_at,
    )


#: Hosts that are a model server on this machine. vLLM's priority scheduling
#: lives there (hive feature 1119); a hosted provider does not schedule by a
#: request's priority and a strict one refuses a field it does not know.
_LOCAL_UPSTREAM_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "host.docker.internal"})


def native_passthrough_body(body: dict, *, model: str, stream: bool, upstream_url: str) -> dict:
    """The body a native Chat Completions upstream is sent.

    The caller's body whole, under the deployment's model name. A request's
    `priority` — how the hive marks memory work to be served ahead of the
    other requests waiting for the local model server — goes only to a model
    server on this machine; for a hosted provider it is taken off rather than
    have the provider refuse the request.
    """
    out = dict(body)
    out["model"] = model
    out["stream"] = stream
    if "priority" in out and (urlsplit(upstream_url).hostname or "") not in _LOCAL_UPSTREAM_HOSTS:
        del out["priority"]
    return out


async def forward_chat_completion(
    session: AsyncSession,
    body: dict,
    *,
    model: Optional[str],
    harness: Optional[str] = None,
    is_admin: bool = False,
    principal: Optional[tuple[int, int]] = None,
    request: Optional[Request] = None,
    started_at: Optional[float] = None,
):
    """Send a Chat Completions body for `model` to its upstream, translating
    onto the provider's own shape, and answer in Chat Completions.

    Everything after the caller is authenticated: the route calls it for every
    request, and `app.cli check-model` calls it to prove a model answers
    before an install calls the proxy ready. With no `principal` nothing is
    metered.
    """
    if started_at is None:
        started_at = time.time()
    target = await resolve_deployment(
        session, model, is_admin=is_admin, wire="chat_completions",
        harness=harness,
    )
    reject_wrong_protocol(target, expected="chat_completions_any")

    is_streaming = body.get("stream", False) and config.enable_streaming

    log(f"Received request for model: {target.name}")
    log(f"Request type: {'streaming' if is_streaming else 'non-streaming'}")
    log(f"Forwarding to: {target.upstream_url}")

    headers = build_upstream_headers(target)

    try:
        if target.is_anthropic_messages:
            anthropic_body = transform_to_anthropic_messages(
                body, streaming=is_streaming, model=target.name
            )
            if target.is_anthropic_oauth:
                anthropic_body = apply_oauth_system_prompt(anthropic_body)
            anthropic_body = apply_cache_breakpoints(anthropic_body)
            anthropic_headers = anthropic_upstream_headers(target)
            if is_streaming:
                return await _stream_via_anthropic_translation(
                    target.upstream_url, anthropic_headers, anthropic_body, target,
                    principal=principal, request=request, started_at=started_at,
                )
            return await _post_via_anthropic_translation(
                target.upstream_url, anthropic_headers, anthropic_body, target,
                principal=principal, request=request, started_at=started_at,
            )

        if target.is_openai_responses:
            azure_body = transform_to_responses_format(
                body, streaming=is_streaming, model=target.name
            )
            if is_streaming:
                return await _stream_via_responses_translation(
                    target.upstream_url, headers, azure_body, target,
                    principal=principal, request=request, started_at=started_at,
                )
            return await _post_via_responses_translation(
                target.upstream_url, headers, azure_body, target,
                principal=principal, request=request, started_at=started_at,
            )

        # Native Chat Completions upstream — passthrough.
        passthrough_body = native_passthrough_body(
            body, model=target.name, stream=is_streaming, upstream_url=target.upstream_url,
        )
        if is_streaming:
            return await _stream_native_chat_passthrough(
                target.upstream_url, headers, passthrough_body, target,
                principal=principal, request=request, started_at=started_at,
            )
        return await _post_native_chat_passthrough(
            target.upstream_url, headers, passthrough_body, target,
            principal=principal, request=request, started_at=started_at,
        )

    except UntranslatableRequest as exc:
        log(f"[Chat API] Refusing untranslatable request for {target.name}: {exc}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=400, error_type="untranslatable_request",
            started_at=started_at,
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": f"Cannot translate this request for {target.name!r}: {exc}",
                    "type": "invalid_request_error",
                }
            },
        )
    except httpx.ConnectError as exc:
        log(f"[Chat API] Returning 502 to client after connect failure: {exc!r}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=502, error_type="connect_error", started_at=started_at,
        )
        raise HTTPException(status_code=502, detail="Failed to reach upstream")
    except httpx.TimeoutException:
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=504, error_type="timeout", started_at=started_at,
        )
        raise HTTPException(status_code=504, detail="Upstream timed out")


# ---------- Translation path (Chat ⇄ Responses) ----------


async def _post_via_responses_translation(
    url: str,
    headers: dict,
    body: dict,
    target: DeploymentTarget,
    *,
    principal: Optional[tuple[int, int]] = None,
    request: Optional[Request] = None,
    started_at: Optional[float] = None,
) -> JSONResponse:
    response = await post_with_retries(
        url, headers, body, stream=False, log_prefix="[Chat API]"
    )

    if response.status_code != 200:
        log(f"Upstream error {response.status_code}: {response.text[:500]}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=response.status_code,
            error_type=f"upstream_{response.status_code}",
            started_at=started_at,
        )
        return _upstream_error_response(response.status_code, response.content)

    azure_result = response.json()
    log(f"Response received: {len(response.content)} bytes")
    usage.schedule(
        principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
        status_code=200, started_at=started_at,
        azure_usage=azure_result.get("usage", {}),
    )
    return JSONResponse(
        content=transform_response_to_completions(azure_result, target.name)
    )


async def _stream_via_responses_translation(
    url: str,
    headers: dict,
    body: dict,
    target: DeploymentTarget,
    *,
    principal: Optional[tuple[int, int]] = None,
    request: Optional[Request] = None,
    started_at: Optional[float] = None,
) -> StreamingResponse | JSONResponse:
    response = await post_with_retries(
        url, headers, body, stream=True, log_prefix="[Chat API]"
    )

    if response.status_code != 200:
        error_body = await response.aread()
        await response.aclose()
        log(f"Upstream error {response.status_code}: {error_body[:500]}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=response.status_code,
            error_type=f"upstream_{response.status_code}",
            started_at=started_at,
        )
        return _upstream_error_response(response.status_code, error_body)

    captured: dict = {}

    async def generate():
        try:
            async for chunk in stream_responses_to_completions(
                response, target.name, usage_holder=captured
            ):
                yield chunk
        finally:
            await response.aclose()
            usage.schedule(
                principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
                status_code=200, started_at=started_at,
                azure_usage=captured,
            )

    return StreamingResponse(generate(), media_type="text/event-stream")


# ---------- Translation path (Chat ⇄ Anthropic Messages) ----------


def _anthropic_usage_to_azure_usage(anthropic_usage: dict) -> dict:
    """Anthropic's `usage` block in the shape `usage.schedule` expects."""
    inp = anthropic_usage.get("input_tokens")
    out = anthropic_usage.get("output_tokens")
    total = inp + out if isinstance(inp, int) and isinstance(out, int) else None
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": total,
        "cache_creation_input_tokens": anthropic_usage.get("cache_creation_input_tokens"),
        "cache_read_input_tokens": anthropic_usage.get("cache_read_input_tokens"),
    }


def _upstream_error_response(status_code: int, raw: bytes | str) -> JSONResponse:
    """The upstream's own words, at the upstream's own status.

    Anthropic refuses in its own envelope (`{"type": "error", "error": {...}}`),
    which an OpenAI client cannot read a message out of — it looks under
    `error.message`, and Anthropic puts the sentence exactly there. So the
    body passes through untouched; only a body that is not JSON at all is
    wrapped, and then in the shape the caller's SDK reads.
    """
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    overflow = overflow_message(raw)
    if overflow:
        # Overflow is the one refusal a caller acts on by itself — it rotates
        # the conversation — so it is named the same way whatever dialect the
        # upstream said it in. The upstream's sentence, numbers and all, rides
        # as the message.
        return JSONResponse(status_code=status_code, content=overflow_body(overflow))
    try:
        content = json.loads(raw)
    except (ValueError, json.JSONDecodeError):
        content = {
            "error": {
                "message": raw.strip() or f"Upstream API error: {status_code}",
                "type": "api_error" if status_code >= 500 else "invalid_request_error",
            }
        }
    return JSONResponse(status_code=status_code, content=content)


async def _post_via_anthropic_translation(
    url: str,
    headers: dict,
    body: dict,
    target: DeploymentTarget,
    *,
    principal: Optional[tuple[int, int]] = None,
    request: Optional[Request] = None,
    started_at: Optional[float] = None,
) -> JSONResponse:
    response = await post_with_retries(
        url, headers, body, stream=False, log_prefix="[Chat API]"
    )

    if response.status_code != 200:
        log(f"Upstream error {response.status_code}: {response.text[:500]}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=response.status_code,
            error_type=f"upstream_{response.status_code}",
            started_at=started_at,
        )
        return _upstream_error_response(response.status_code, response.content)

    try:
        result = response.json()
    except ValueError:
        # A 200 whose body is not JSON is a reverse proxy's interstitial, not
        # a reply. Reported as a 500 it reads as a defect in this proxy; its
        # own bytes at its own status are what the operator can act on.
        log(f"Upstream 200 carried non-JSON: {response.text[:500]}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=502, error_type="upstream_non_json", started_at=started_at,
        )
        return _upstream_error_response(502, response.content)

    log(f"Response received: {len(response.content)} bytes")
    if isinstance(result, dict) and result.get("stop_reason") == CONTEXT_OVERFLOW_STOP:
        # The turn ran into the model's window mid-answer. Handed back as a
        # `length` finish it reads as an answer cut short by `max_tokens`,
        # which a caller retries unchanged; it is an overflow, and is named
        # as one.
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=400, error_type="context_length_exceeded",
            started_at=started_at,
            azure_usage=_anthropic_usage_to_azure_usage(result.get("usage", {}) or {}),
        )
        return JSONResponse(
            status_code=400,
            content=overflow_body(
                f"{target.name} reached its context window mid-turn "
                f"(stop_reason {CONTEXT_OVERFLOW_STOP})"
            ),
        )
    usage.schedule(
        principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
        status_code=200, started_at=started_at,
        azure_usage=_anthropic_usage_to_azure_usage(result.get("usage", {}) or {}),
    )
    return JSONResponse(
        content=transform_anthropic_to_completions(result, target.name)
    )


async def _stream_via_anthropic_translation(
    url: str,
    headers: dict,
    body: dict,
    target: DeploymentTarget,
    *,
    principal: Optional[tuple[int, int]] = None,
    request: Optional[Request] = None,
    started_at: Optional[float] = None,
) -> StreamingResponse | JSONResponse:
    response = await post_with_retries(
        url, headers, body, stream=True, log_prefix="[Chat API]"
    )

    if response.status_code != 200:
        error_body = await response.aread()
        await response.aclose()
        log(f"Upstream error {response.status_code}: {error_body[:500]}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=response.status_code,
            error_type=f"upstream_{response.status_code}",
            started_at=started_at,
        )
        return _upstream_error_response(response.status_code, error_body)

    captured: dict = {}
    outcome: dict = {}

    async def generate():
        try:
            async for chunk in stream_anthropic_to_completions(
                response, target.name, usage_holder=captured, outcome=outcome
            ):
                yield chunk
        finally:
            await response.aclose()
            error_type = outcome.get("error_type")
            usage.schedule(
                principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
                status_code=502 if error_type else 200,
                error_type=error_type,
                started_at=started_at,
                azure_usage=_anthropic_usage_to_azure_usage(captured),
            )

    return StreamingResponse(generate(), media_type="text/event-stream")


# ---------- Native passthrough path (upstream already speaks Chat Completions) ----------


def _chat_usage_to_azure_usage(chat_usage: dict) -> dict:
    """Convert OpenAI Chat Completions `usage` shape to the
    {input_tokens, output_tokens, total_tokens} shape usage.schedule expects.
    Cached prompt tokens (a subset of prompt_tokens, billed at a discount)
    ride along so the metering row records them."""
    details = chat_usage.get("prompt_tokens_details") or {}
    return {
        "input_tokens": chat_usage.get("prompt_tokens"),
        "output_tokens": chat_usage.get("completion_tokens"),
        "total_tokens": chat_usage.get("total_tokens"),
        "cache_read_input_tokens": details.get("cached_tokens"),
    }


async def _post_native_chat_passthrough(
    url: str,
    headers: dict,
    body: dict,
    target: DeploymentTarget,
    *,
    principal: Optional[tuple[int, int]] = None,
    request: Optional[Request] = None,
    started_at: Optional[float] = None,
) -> JSONResponse:
    response = await post_with_retries(
        url, headers, body, stream=False, log_prefix="[Chat API]"
    )

    if response.status_code != 200:
        log(f"Upstream error {response.status_code}: {response.text[:500]}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=response.status_code,
            error_type=f"upstream_{response.status_code}",
            started_at=started_at,
        )
        overflow = overflow_message(response.content)
        if overflow:
            return JSONResponse(
                status_code=response.status_code, content=overflow_body(overflow)
            )
        try:
            return JSONResponse(status_code=response.status_code, content=response.json())
        except ValueError:
            raise HTTPException(
                status_code=response.status_code,
                detail=f"Upstream API error: {response.status_code}",
            )

    log(f"Response received: {len(response.content)} bytes")
    result = response.json()
    usage.schedule(
        principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
        status_code=200, started_at=started_at,
        azure_usage=_chat_usage_to_azure_usage(result.get("usage", {}) or {}),
    )
    return JSONResponse(content=result)


async def _stream_native_chat_passthrough(
    url: str,
    headers: dict,
    body: dict,
    target: DeploymentTarget,
    *,
    principal: Optional[tuple[int, int]] = None,
    request: Optional[Request] = None,
    started_at: Optional[float] = None,
) -> StreamingResponse:
    # Ask for the usage chunk when the caller didn't — without it, streamed
    # chat completions carry no token counts and the metering row is empty.
    # Standard OpenAI shape; Ollama and Foundry MaaS both honour it.
    if "stream_options" not in body:
        body = {**body, "stream_options": {"include_usage": True}}
    response = await post_with_retries(
        url, headers, body, stream=True, log_prefix="[Chat API]"
    )

    if response.status_code != 200:
        error_body = await response.aread()
        await response.aclose()
        log(f"Upstream error {response.status_code}: {error_body[:500]}")
        usage.schedule(
            principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
            status_code=response.status_code,
            error_type=f"upstream_{response.status_code}",
            started_at=started_at,
        )
        overflow = overflow_message(error_body)
        if overflow:
            return JSONResponse(
                status_code=response.status_code, content=overflow_body(overflow)
            )
        try:
            content = json.loads(error_body)
        except (ValueError, json.JSONDecodeError):
            content = {"error": {"message": f"Upstream API error: {response.status_code}"}}
        return JSONResponse(status_code=response.status_code, content=content)

    captured: dict = {}

    async def generate():
        try:
            async for line in response.aiter_lines():
                yield f"{line}\n"
                stripped = line.strip()
                if not stripped.startswith("data:"):
                    continue
                payload = stripped[5:].lstrip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    evt = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                # Some providers (incl. Foundry MaaS) include usage in the
                # final chunk when stream_options.include_usage is set.
                if isinstance(evt, dict) and evt.get("usage"):
                    captured.update(evt["usage"])
        finally:
            await response.aclose()
            usage.schedule(
                principal, request=request, model=target.name, endpoint=ENDPOINT_LABEL,
                status_code=200, started_at=started_at,
                azure_usage=_chat_usage_to_azure_usage(captured),
            )

    return StreamingResponse(generate(), media_type="text/event-stream")
