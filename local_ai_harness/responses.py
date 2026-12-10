from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import HTTPException

from .models import ChatMessage, ResponsesRequest
from .tools_helpers import OpenAISSEDecoder
from .app_utils import StatsTracker

def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail=message)


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in {"input_text", "output_text"} or not isinstance(part.get("text"), str):
                raise _bad_request("Only text message content is supported by /v1/responses")
            parts.append(part["text"])
        return "".join(parts)
    raise _bad_request("Message content must be a string or text content list")


def _tool_name(name: str, namespace: str | None = None) -> str:
    if namespace is not None and (not isinstance(namespace, str) or not namespace):
        raise _bad_request("Invalid tool namespace")
    return f"{namespace}__{name}" if namespace else name


def to_chat_request(req: ResponsesRequest) -> tuple[list[ChatMessage], dict[str, Any], dict[str, tuple[str, str | None, str]]]:
    extras = req.model_extra or {}
    if extras.get("previous_response_id") or extras.get("conversation"):
        raise _bad_request("Stored Responses conversations are not supported; send the full input history")
    if extras.get("store") is True or extras.get("background"):
        raise _bad_request("Stored or background Responses are not supported")
    reasoning = extras.get("reasoning")
    effort = None
    if reasoning is not None:
        if not isinstance(reasoning, dict):
            raise _bad_request("Unsupported Responses reasoning options")
        unknown = set(reasoning) - {"effort", "summary", "context"}
        if unknown:
            raise _bad_request(f"Unsupported Responses reasoning options: {', '.join(sorted(unknown))}")
        if reasoning.get("context") not in (None, "auto", "current_turn", "all_turns"):
            raise _bad_request("Unsupported reasoning context")
        effort = reasoning.get("effort")
        if effort is not None and effort not in ("none", "minimal", "low", "medium", "high", "xhigh"):
            raise _bad_request("Unsupported reasoning effort")
        if reasoning.get("summary") not in (None, "auto", "none"):
            raise _bad_request("Explicit reasoning summaries are not supported")
    include = extras.get("include")
    if include is not None and (
        not isinstance(include, list) or any(item != "reasoning.encrypted_content" for item in include)
    ):
        raise _bad_request("Unsupported Responses include option")
    text_options = extras.get("text")
    if text_options is not None:
        if not isinstance(text_options, dict) or not isinstance(text_options.get("format", {}), dict):
            raise _bad_request("Invalid text options")
        if text_options.get("format", {}).get("type", "text") != "text":
            raise _bad_request("Structured response formats are not supported")
    messages: list[dict[str, Any]] = []
    tool_definitions: list[tuple[dict[str, Any], str | None]] = []

    def collect_tools(tools: Any, namespace: str | None = None) -> None:
        if not isinstance(tools, list):
            raise _bad_request("Tools must be a list")
        for tool in tools:
            if not isinstance(tool, dict):
                raise _bad_request("Tool definitions must be objects")
            if tool.get("type") == "namespace":
                if namespace is not None or not isinstance(tool.get("name"), str) or not tool["name"]:
                    raise _bad_request("Invalid tool namespace")
                collect_tools(tool.get("tools"), tool["name"])
            else:
                tool_definitions.append((tool, namespace))

    collect_tools(req.tools or [])
    if req.instructions:
        messages.append({"role": "system", "content": req.instructions})
    items = [{"role": "user", "content": req.input}] if isinstance(req.input, str) else (req.input or [])
    for item in items:
        if not isinstance(item, dict):
            raise _bad_request("Response input items must be objects")
        kind = item.get("type", "message")
        if kind == "additional_tools":
            if item.get("role") != "developer":
                raise _bad_request("additional_tools must have developer role")
            collect_tools(item.get("tools"))
        elif kind == "message" or ("role" in item and kind is None):
            role = item.get("role")
            if role not in {"system", "developer", "user", "assistant"}:
                raise _bad_request(f"Unsupported message role: {role}")
            messages.append({"role": "system" if role == "developer" else role, "content": _text_content(item.get("content"))})
        elif kind in {"function_call", "custom_tool_call"}:
            call_id, name = item.get("call_id"), item.get("name")
            arguments = item.get("arguments")
            if kind == "custom_tool_call":
                if not isinstance(item.get("input"), str):
                    raise _bad_request("Invalid custom_tool_call input")
                arguments = json.dumps({"input": item["input"]}, ensure_ascii=False)
            if not all(isinstance(value, str) and value for value in (call_id, name)) or not isinstance(arguments, str):
                raise _bad_request("Invalid function_call input")
            name = _tool_name(name, item.get("namespace"))
            call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
            if messages and messages[-1]["role"] == "assistant" and "tool_calls" in messages[-1]:
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind in {"function_call_output", "custom_tool_call_output"}:
            if not isinstance(item.get("call_id"), str):
                raise _bad_request("function_call_output requires a call_id")
            messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": _text_content(item.get("output"))})
        else:
            raise _bad_request(f"Unsupported response input item type: {kind}")
    if not messages:
        raise _bad_request("No input or instructions provided")

    options: dict[str, Any] = {}
    if effort is not None:
        options["reasoning_effort"] = effort
    tool_map: dict[str, tuple[str, str | None, str]] = {}
    if tool_definitions:
        tools = []
        for tool, namespace in tool_definitions:
            if tool.get("type") not in {"function", "custom"} or not isinstance(tool.get("name"), str) or not tool["name"]:
                raise _bad_request("Only function and custom tools are supported; disable built-in tools such as web search")
            name = _tool_name(tool["name"], namespace)
            if name in tool_map:
                raise _bad_request("Tool names must be unique")
            if len(name) > 64:
                raise _bad_request("Tool name exceeds the 64-character Chat Completions limit")
            tool_map[name] = (tool["name"], namespace, tool["type"])
            if tool["type"] == "custom":
                format_spec = tool.get("format", {"type": "text"})
                if not isinstance(format_spec, dict) or format_spec.get("type") not in {"text", "grammar"}:
                    raise _bad_request("Unsupported custom tool format")
                description = tool.get("description", "")
                if format_spec["type"] == "grammar":
                    if not isinstance(format_spec.get("definition"), str):
                        raise _bad_request("Custom tool grammar definition is required")
                    description += "\nInput must follow this grammar:\n" + format_spec["definition"]
                function = {"name": name, "description": description,
                            "parameters": {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"], "additionalProperties": False}}
            else:
                function = {key: tool[key] for key in ("name", "description", "parameters", "strict") if key in tool}
                function["name"] = name
            tools.append({"type": "function", "function": function})
        options["tools"] = tools
    for key in ("temperature", "top_p", "parallel_tool_calls"):
        if extras.get(key) is not None:
            options[key] = extras[key]
    choice = extras.get("tool_choice")
    if choice is not None:
        if isinstance(choice, dict) and choice.get("type") == "function" and isinstance(choice.get("name"), str):
            choice = {"type": "function", "function": {"name": choice["name"]}}
        elif not isinstance(choice, str) or choice not in ("auto", "required", "none"):
            raise _bad_request("Unsupported tool_choice")
        options["tool_choice"] = choice
    if extras.get("max_output_tokens") is not None:
        options["max_tokens"] = extras["max_output_tokens"]
    return [ChatMessage(**message) for message in messages], options, tool_map


def _usage(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    input_tokens = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": usage.get("total_tokens", input_tokens + output_tokens)}


def _message_item(text: str, item_id: str | None = None) -> dict[str, Any]:
    return {"id": item_id or f"msg_{uuid.uuid4().hex}", "type": "message", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def _function_item(call: dict[str, Any], tool_map: dict[str, tuple[str, str | None, str]]) -> dict[str, Any]:
    function = call.get("function") or {}
    if not call.get("id") or not function.get("name") or not isinstance(function.get("arguments"), str):
        raise ValueError("Upstream returned an incomplete tool call")
    name, namespace, kind = tool_map.get(function["name"], (function["name"], None, "function"))
    namespace_field = {"namespace": namespace} if namespace else {}
    if kind == "custom":
        arguments = json.loads(function["arguments"])
        if not isinstance(arguments, dict) or not isinstance(arguments.get("input"), str):
            raise ValueError("Upstream returned invalid custom tool input")
        return {"id": f"ctc_{uuid.uuid4().hex}", "type": "custom_tool_call", "status": "completed",
                "call_id": call["id"], "name": name, "input": arguments["input"], **namespace_field}
    return {"id": f"fc_{uuid.uuid4().hex}", "type": "function_call", "status": "completed",
            "call_id": call["id"], "name": name, "arguments": function["arguments"], **namespace_field}


def make_response(model: str, output: list[dict[str, Any]], usage: Any = None,
                  response_id: str | None = None, created_at: int | None = None,
                  finish_reason: str | None = None) -> dict[str, Any]:
    incomplete = finish_reason in {"length", "content_filter"}
    return {"id": response_id or f"resp_{uuid.uuid4().hex}", "object": "response",
            "created_at": created_at or int(time.time()), "model": model,
            "status": "incomplete" if incomplete else "completed",
            "error": None, "incomplete_details": {"reason": "max_output_tokens" if finish_reason == "length" else "content_filter"} if incomplete else None,
            "output": output, "usage": _usage(usage)}


def from_chat_response(response: dict[str, Any], model: str, tool_map: dict[str, tuple[str, str | None, str]]) -> dict[str, Any]:
    choices = response.get("choices")
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise ValueError("Upstream returned no chat completion message")
    choice = choices[0]
    message = choice["message"]
    output = []
    if message.get("content"):
        output.append(_message_item(message["content"]))
    output.extend(_function_item(call, tool_map) for call in message.get("tool_calls", []))
    return make_response(model, output, response.get("usage"), finish_reason=choice.get("finish_reason"))


async def stream_response(gateway: Any, payload: dict[str, Any], logger: Any, tool_map: dict[str, tuple[str, str | None, str]]) -> AsyncIterator[bytes]:
    response_id = f"resp_{uuid.uuid4().hex}"
    created_at = int(time.time())
    model = payload["model"]
    sequence = 0

    def event(kind: str, **fields: Any) -> bytes:
        nonlocal sequence
        data = {"type": kind, "sequence_number": sequence, **fields}
        sequence += 1
        return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()

    response = make_response(model, [], response_id=response_id, created_at=created_at)
    response["status"] = "in_progress"
    yield event("response.created", response=response)
    decoder = OpenAISSEDecoder()
    text = ""
    message_id = f"msg_{uuid.uuid4().hex}"
    tool_calls: dict[int, dict[str, Any]] = {}
    usage = None
    finish_reason = None
    saw_done = False
    tracker = StatsTracker(model)
    try:
        async for chunk in gateway.stream_chat_completion(payload):
            for data in decoder.feed(chunk):
                if data == "[DONE]":
                    saw_done = True
                    break
                chunk_data = json.loads(data)
                if chunk_data.get("error"):
                    raise ValueError(f"Upstream stream error: {chunk_data['error']}")
                if chunk_data.get("usage") is not None:
                    usage = chunk_data["usage"]
                for choice in chunk_data.get("choices", []):
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        if not text:
                            yield event("response.output_item.added", output_index=0, item={"id": message_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []})
                            yield event("response.content_part.added", item_id=message_id, output_index=0, content_index=0, part={"type": "output_text", "text": "", "annotations": []})
                        text += content
                        tracker.update(content)
                        yield event("response.output_text.delta", item_id=message_id, output_index=0, content_index=0, delta=content, logprobs=[])
                    for part in delta.get("tool_calls") or []:
                        index = part["index"]
                        call = tool_calls.setdefault(index, {"id": "", "function": {"name": "", "arguments": ""}})
                        if part.get("id"):
                            call["id"] += part["id"]
                        function = part.get("function") or {}
                        tracker.update(function.get("arguments") or "")
                        for key in ("name", "arguments"):
                            if function.get(key):
                                call["function"][key] += function[key]
            if saw_done:
                break
        if not saw_done:
            raise ValueError("Upstream stream ended without [DONE]")
        tracker.finalize(usage)
        output = []
        if text:
            item = _message_item(text, message_id)
            output.append(item)
            yield event("response.output_text.done", item_id=message_id, output_index=0, content_index=0, text=text, logprobs=[])
            yield event("response.content_part.done", item_id=message_id, output_index=0, content_index=0, part=item["content"][0])
            yield event("response.output_item.done", output_index=0, item=item)
        for index in sorted(tool_calls):
            item = _function_item(tool_calls[index], tool_map)
            output_index = len(output)
            output.append(item)
            if item["type"] == "custom_tool_call":
                yield event("response.output_item.added", output_index=output_index, item={**item, "status": "in_progress", "input": ""})
                yield event("response.custom_tool_call_input.delta", item_id=item["id"], output_index=output_index, delta=item["input"])
                yield event("response.custom_tool_call_input.done", item_id=item["id"], output_index=output_index, input=item["input"])
            else:
                yield event("response.output_item.added", output_index=output_index, item={**item, "status": "in_progress", "arguments": ""})
                yield event("response.function_call_arguments.delta", item_id=item["id"], output_index=output_index, delta=item["arguments"])
                yield event("response.function_call_arguments.done", item_id=item["id"], output_index=output_index, arguments=item["arguments"])
            yield event("response.output_item.done", output_index=output_index, item=item)
        response = make_response(model, output, usage, response_id, created_at, finish_reason)
        yield event("response.incomplete" if response["status"] == "incomplete" else "response.completed", response=response)
    except Exception as exc:
        logger.exception("Responses upstream stream failed")
        response["status"] = "failed"
        response["error"] = {"code": "server_error", "message": str(exc)}
        yield event("response.failed", response=response)
