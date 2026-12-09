from __future__ import annotations

import json
import uuid
import re
import asyncio
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, Header, HTTPException, Response, Request, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse

from .config import AppConfig, load_config
from .context import ContextPacker, message_content_to_text
from .gateway import MaasGateway, MaasUpstreamError
from .memory import MemoryManager
from .logger import setup_logging
from .models import (
    ChatCompletionRequest,
    CompletionRequest,
    ConversationCreateRequest,
    ConversationMemoryUpdate,
    DebugContextRequest,
    ProjectCreateRequest,
    ProjectMemoryUpdate,
    MessagesRequest,
    ChatMessage,
    EmbeddingsRequest,
    ResponsesRequest,
)
from .session import SessionManager
from .storage import Storage
from .workspace import WorkspaceReader

from .middleware import LoggingMiddleware, APIKeyMiddleware
from .app_utils import print_messages_length
from .tools_helpers import (
    _extract_assistant_text,
    _reason_sse,
    _content_sse,
    _tool_calls_sse,
    _translate_tool_call,
    OpenAISSEDecoder,
)
from .anthropic import anthropic_router
from .app_utils import (
    prepare_chat_context,
    StatsTracker,
)
from .knowledge import KnowledgeManager
from .extraction import KnowledgeExtractor
from .anchors import SymbolicAnchorResolver

def create_app(config_path: str | None = None, config: AppConfig | None = None, gateway: MaasGateway | None = None) -> FastAPI:
    cfg = config or load_config(config_path)
    logger = setup_logging(cfg.log_level)
    storage = Storage(cfg.storage.sqlite_path)
    workspace = WorkspaceReader(cfg.workspace.root, cfg.context.max_file_bytes)
    context_builder = ContextPacker(cfg.context, workspace)
    session_manager = SessionManager(storage, str(cfg.workspace.root))
    memory_manager = MemoryManager(storage)
    knowledge_manager = KnowledgeManager(storage)
    anchor_resolver = SymbolicAnchorResolver(cfg.workspace.root)
    maas = gateway or MaasGateway(cfg.maas)
    extractor = KnowledgeExtractor(maas, knowledge_manager, anchor_resolver)

    app = FastAPI(title="Local Code Assistant Harness", version="0.1.0")
    app.add_middleware(LoggingMiddleware, logger=logger)
    app.add_middleware(
        APIKeyMiddleware, 
        authorized_keys=cfg.auth.api_keys, 
        logger=logger,
        excluded_paths=cfg.auth.public_paths
    )
    app.state.config = cfg
    app.state.storage = storage
    app.state.workspace = workspace
    app.state.context_builder = context_builder
    app.state.session_manager = session_manager
    app.state.memory_manager = memory_manager
    app.state.knowledge_manager = knowledge_manager
    app.state.anchor_resolver = anchor_resolver
    app.state.extractor = extractor
    app.state.gateway = maas
    app.state.logger = logger
    @app.exception_handler(MaasUpstreamError)
    async def maas_upstream_error_handler(request: Request, exc: MaasUpstreamError) -> JSONResponse:
        logger.error(
            "MaaS upstream error %s for %s %s: %s",
            exc.status_code,
            request.method,
            request.url.path,
            exc.detail,
        )
        return JSONResponse(
            status_code=502,
            content={
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": f"MaaS upstream returned HTTP {exc.status_code}: {exc.detail}",
                },
            },
            headers={"x-harness-upstream-status": str(exc.status_code)},
        )

    # Specific routes are defined below.


    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "workspace_root": str(cfg.workspace.root),
            "model": cfg.maas.default_model,
            "maas_api_key_configured": bool(cfg.maas.api_key),
            "safe_input_budget": cfg.context.safe_input_budget,
        }

    @app.get("/", response_class=Response)
    @app.get("/start")
    async def readme():
        try:
            readme_path = Path("START.md")
            if not readme_path.exists():
                return Response(content="START.md not found", status_code=404)
            content = readme_path.read_text(encoding="utf-8")
            
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Harness Start</title>
                <meta charset="utf-8">
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <link rel="icon" href="/favicon.ico" type="image/svg+xml">
                <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/github-markdown-css/5.5.1/github-markdown-dark.min.css">
                <style>
                    body {{ background-color: #0d1117; margin: 0; padding: 0; }}
                    .markdown-body {{
                        box-sizing: border-box;
                        min-width: 200px;
                        max-width: 980px;
                        margin: 0 auto;
                        padding: 45px;
                    }}
                    @media (max-width: 767px) {{
                        .markdown-body {{ padding: 15px; }}
                    }}
                </style>
            </head>
            <body class="markdown-body">
                <div id="content" style="display:none;">{content}</div>
                <div id="render">Loading START...</div>
                <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
                <script>
                    document.addEventListener('DOMContentLoaded', () => {{
                        const rawContent = document.getElementById('content').textContent;
                        document.getElementById('render').innerHTML = marked.parse(rawContent);
                    }});
                </script>
            </body>
            </html>
            """
            return Response(content=html_content, media_type="text/html")
        except Exception as e:
            return Response(content=f"Error reading README: {str(e)}", status_code=500)

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        try:
            # The favicon.svg is located in the project root
            # We use the current working directory since gunicorn/uvicorn usually run from root
            with open("favicon.svg", "rb") as f:
                return Response(content=f.read(), media_type="image/svg+xml")
        except Exception:
            return Response(status_code=204)

    @app.get("/logs")
    async def logs_page():
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Harness Logs</title>
            <link rel="icon" href="/favicon.ico" type="image/svg+xml">
            <style>
                body { background: #1e1e1e; color: #d4d4d4; font-family: 'Cascadia Code', 'Courier New', monospace; padding: 20px; margin: 0; }
                pre { background: #000;
                    padding: 15px;
                    border-radius: 5px;
                    overflow: auto;
                    white-space: pre-wrap;
                    border: 1px solid #333;
                    line-height: 1.4;
                    max-height: 65vh;
                }
                .controls { margin-bottom: 15px; display: flex; align-items: center; gap: 15px; }
                button { padding: 8px 16px; cursor: pointer; background: #333; color: #fff; border: 1px solid #555; border-radius: 4px; }
                button:hover { background: #444; }
                .status { font-size: 0.9em; color: #888; }
            </style>
        </head>
        <body>
            <h1>Harness Logs</h1>
            <div class="controls">
                <button onclick="fetchLogs()">Refresh Now</button>
                <span class="status" id="status">Updating every 5s...</span>
            </div>
            <pre id="log-content">Loading logs...</pre>
            <script>
                async function fetchLogs() {
                    try {
                        const [logsRes, statsRes] = await Promise.all([
                            fetch('/logs/content'),
                            fetch('/logs/stats')
                        ]);
                        const text = await logsRes.text();
                        const stats = await statsRes.json();

                        const logEl = document.getElementById('log-content');
                        logEl.textContent = text;
                        logEl.scrollTop = logEl.scrollHeight;

                        document.getElementById('status').textContent =
                            `Last updated: ${new Date().toLocaleTimeString()} | Model: ${stats.model.padEnd(15, ' ')} | Tokens: ${stats.tokens.toLocaleString().padStart(10, ' ')} | TPS: ${stats.tps.toFixed(2).padStart(6, ' ')}`;
                    } catch (e) {
                        document.getElementById('log-content').textContent = 'Error fetching logs: ' + e;
                    }
                }
                fetchLogs();
                setInterval(fetchLogs, 5000);
            </script>
        </body>
        </html>
        """
        return Response(content=html_content, media_type="text/html")

    @app.get("/logs/content")
    async def logs_content():
        try:
            # harness.log is created by scripts/run.sh in the project root
            with open("harness.log", "r") as f:
                lines = f.readlines()
                return Response(content="".join(lines[-1000:]), media_type="text/plain")
        except Exception as e:
            return Response(content=f"Error reading logs: {str(e)}", status_code=500)

    @app.get("/logs/stats")
    async def logs_stats():
        from .app_utils import global_stats
        return {
            "tps": global_stats.last_tps,
            "model": global_stats.last_model,
            "duration": global_stats.last_duration,
            "tokens": global_stats.last_tokens,
        }

    @app.get("/health/upstream")
    async def upstream_health() -> dict[str, Any]:
        if not cfg.maas.api_key:
            raise HTTPException(
                status_code=503,
                detail="maas.api_key is empty; OPENROUTER_API_KEY was not inherited by this server process",
            )
        verification = await maas.verify_upstream()
        return {
            "status": "ok",
            "base_url": cfg.maas.base_url,
            "configured_model": cfg.maas.default_model,
            "authentication_verified": True,
            **verification,
        }

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return await maas.list_models()

    @app.post("/v1/embeddings")
    async def embeddings(req: EmbeddingsRequest) -> dict[str, Any]:
        payload = req.model_dump(exclude_none=True)
        payload["model"] = req.model or cfg.maas.default_model
        try:
            return await maas.embeddings(payload)
        except Exception as e:
            logger.error(f"[Route] ERROR calling MAAS embeddings: {str(e)}")
            raise HTTPException(status_code=500, detail=f"MAAS Gateway Error: {str(e)}")

    @app.head("/v1/models")
    async def models_head():
        """
        HEAD request handler for /v1/models.
        """
        return Response(status_code=200)

    # HEAD handler
    @app.head("/v1/api/hello")
    @app.head("/api/hello")
    async def api_hello_head():
        """
        HEAD request handler — returns only headers, no body.
        """
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).strftime('%a, %d %b %Y %H:%M:%S GMT')
        return Response(
            status_code=200,
            headers={
                "x-amzn-request-id": uuid.uuid4().hex,
                "server": "cloudflare",
                "date": now,
                "content-type": "application/json",
                "connection": "keep-alive",
                "cache-control": "no-cache, no-store, must-revalidate",
                "pragma": "no-cache",
                "expires": "0",
                "access-control-allow-origin": "*",
                "access-control-allow-methods": "GET, POST, HEAD, OPTIONS",
                "access-control-allow-headers": "*"
            }
        )

    @app.post("/v1/responses")
    async def responses(req: ResponsesRequest) -> Any:
        # Wrap /responses into /v1/chat/completions
        raw_messages = []
        if req.instructions:
            raw_messages.append({"role": "system", "content": req.instructions})
        
        if req.input:
            if isinstance(req.input, list):
                for item in req.input:
                    if isinstance(item, dict) and "role" in item:
                        raw_messages.append(item)
                    else:
                        raw_messages.append({"role": "user", "content": str(item)})
            else:
                raw_messages.append({"role": "user", "content": str(req.input)})
        
        if not raw_messages:
            raise HTTPException(status_code=400, detail="No input or instructions provided")

        # Merge consecutive messages of the same role to satisfy strict upstream APIs
        messages = []
        for msg in raw_messages:
            if not messages:
                messages.append(msg)
                continue
            
            last_msg = messages[-1]
            if last_msg["role"] == msg["role"]:
                last_content = last_msg.get("content", "")
                curr_content = msg.get("content", "")
                if isinstance(last_content, str) and isinstance(curr_content, str):
                    last_msg["content"] = last_content + "\n\n" + curr_content
                else:
                    last_msg["content"] = f"{last_content}\n\n{curr_content}"
            else:
                messages.append(msg)

        chat_req = ChatCompletionRequest(
            model=req.model or cfg.maas.default_model,
            messages=messages,
            stream=req.stream
        )
        
        # Call the existing chat_completions logic
        session, built_messages, _ = await prepare_chat_context(
            app.state.session_manager, app.state.memory_manager, app.state.storage, app.state.context_builder, app.state.logger,
            chat_req.messages, None, None, [],
            knowledge_manager=app.state.knowledge_manager,
            anchor_resolver=app.state.anchor_resolver,
        )

        payload = {
            "model": chat_req.model or cfg.maas.default_model,
            "messages": built_messages,
            "max_tokens": cfg.context.model_context_max,
            "stream": req.stream
        }

        # Robust cleaning and merging pipeline
        cleaned_messages = []
        for msg in payload["messages"]:
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = str(content) if content is not None else ""
            content = content.strip()
            if not content:
                continue
            clean_msg = {"role": msg["role"], "content": content}
            if cleaned_messages:
                last_msg = cleaned_messages[-1]
                if last_msg["role"] == clean_msg["role"]:
                    last_msg["content"] += "\n\n" + clean_msg["content"]
                    continue
            cleaned_messages.append(clean_msg)
        
        if cleaned_messages and cleaned_messages[0]["role"] not in {"system", "user"}:
            while cleaned_messages and cleaned_messages[0]["role"] == "assistant":
                cleaned_messages.pop(0)

        payload["messages"] = cleaned_messages
        logger.info(f"[Responses] Final payload messages sequence: {[m['role'] for m in payload['messages']]}")

        if req.stream:
            async def stream_responses() -> AsyncGenerator[bytes, None]:
                decoder = OpenAISSEDecoder()
                full_content = []
                response_id = f"resp_{uuid.uuid4().hex[:12]}"
                item_id = f"item_{uuid.uuid4().hex[:12]}"
                
                try:
                    # Use an explicit iterator to allow for heartbeat injection via asyncio.wait_for
                    iterator = maas.stream_chat_completion(payload).__aiter__()
                    while True:
                        try:
                            # Wait for a chunk from upstream, but timeout to send a heartbeat
                            chunk = await asyncio.wait_for(iterator.__anext__(), timeout=15.0)
                            for event in decoder.feed(chunk):
                                if event == "[DONE]":
                                    yield f"data: {json.dumps({'status': 'completed', 'id': response_id})}\n\n".encode()
                                    yield b"data: [DONE]\n\n"
                                    return
                                try:
                                    chunk_json = json.loads(event)
                                    for choice in chunk_json.get("choices", []):
                                        delta = choice.get("delta", {})
                                        content = delta.get("content")
                                        if content:
                                            full_content.append(content)
                                            resp_item = {
                                                "id": response_id,
                                                "object": "response",
                                                "output": [
                                                    {
                                                        "id": item_id,
                                                        "type": "message",
                                                        "role": "assistant",
                                                        "content": [{"type": "text", "text": content}]
                                                    }
                                                ]
                                            }
                                            yield f"data: {json.dumps(resp_item)}\n\n".encode()
                                except json.JSONDecodeError:
                                    continue
                        except asyncio.TimeoutError:
                            # Send SSE keep-alive comment to prevent idle timeout
                            yield b": keep-alive\n\n"
                        except StopAsyncIteration:
                            # Upstream finished without [DONE] event
                            yield f"data: {json.dumps({'status': 'completed', 'id': response_id})}\n\n".encode()
                            yield b"data: [DONE]\n\n"
                            return
                except Exception as e:
                    logger.error(f"[Responses Stream] Error: {e}")
                    yield f"data: {json.dumps({'error': str(e)})}\n\n".encode()

            return StreamingResponse(stream_responses(), media_type="text/event-stream")

        response = await maas.chat_completion(payload)
        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = message.get("content", "")

        return {
            "id": f"resp_{uuid.uuid4().hex[:12]}",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "id": f"item_{uuid.uuid4().hex[:12]}",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        { "type": "text", "text": content }
                    ]
                }
            ],
            "usage": response.get("usage", {})
        }

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> dict[str, Any]:
        prompt = req.prompt
        # Wrap the completion prompt into a chat request
        chat_payload = {
            "model": req.model or cfg.maas.default_model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": req.temperature if req.temperature is not None else 0.0,
            "max_tokens": req.max_tokens,
        }
        
      
        logger.info(f"[Autocomp] Calling MAAS with request (len:{len(prompt)} prompt: {prompt[:50]}")
        try:
            response = await maas.chat_completion(chat_payload)
        except Exception as e:
            logger.error(f"[Route] ERROR calling MAAS: {str(e)}")
            raise HTTPException(status_code=500, detail=f"MAAS Gateway Error: {str(e)}")
        
        # Extract the content
        assistant_text = _extract_assistant_text(response)
        logger.info(f"[Autocomp] Received response from MAAS: {assistant_text[:50]}")
        
        # Return in OpenAI completions format
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}",
            "object": "text_completion",
            "created": 0, # Simplified
            "model": chat_payload["model"],
            "choices": [
                {
                    "text": assistant_text,
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": "stop"
                }
            ]
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest,
        x_harness_project_id: str | None = Header(default=None),
        x_harness_conversation_id: str | None = Header(default=None),
        # background_tasks: BackgroundTasks,
    ) -> Any:
        # # Print the messages and their length
        print_messages_length(req.messages,"request")
        if(req.context_files):
            print(f" CW INFO: Context files requested by IDE: {req.context_files}")

        session, built_messages, _ = await prepare_chat_context(
            session_manager, memory_manager, storage, context_builder, logger,
            req.messages, x_harness_project_id, x_harness_conversation_id, req.context_files,
            knowledge_manager=app.state.knowledge_manager,
            anchor_resolver=app.state.anchor_resolver,
        )

        payload = req.model_dump(exclude_none=True)
        payload["model"] = req.model or cfg.maas.default_model
        payload["max_tokens"] = cfg.context.model_context_max
        payload["messages"] = built_messages
        # print(f"TRACE: Payload keys: {list(payload.keys())}")
      
        if req.stream:
            # --- DIAGNOSTIC LOGGING START ---
            param_details = []
            total_param_size = 0
            
            for k, v in payload.items():
                if k in ('messages', 'model'):
                    continue
                
                val_str = str(v)
                val_len = len(val_str)
                total_param_size += val_len
                
                # Create a snippet for the log (first 100 chars)
                snippet = val_str[:100].replace('\n', ' ') + ('...' if val_len > 100 else '')
                param_details.append(f"  - {k}: {val_len} chars ({snippet})")
            
            # breakdown_log = "Param Breakdown:\n" + "\n".join(param_details)
            # logger.info(f"{breakdown_log}\nTotal Param Size: {total_param_size} chars\nTotal Payload Size: {total_payload_size} chars")
            total_payload_size = len(json.dumps(payload))
            print(f"CW INFO: REQU-> {"OpenAI":<10} Param {total_param_size:,} chars; Total Payload {total_payload_size:,} chars")
            # --- DIAGNOSTIC LOGGING END ---

            async def stream() -> AsyncGenerator[bytes, None]:
                tracker = StatsTracker(payload['model'])
                saw_native_tool = False
                decoder = OpenAISSEDecoder()
                final_usage = None

                try:
                    async for chunk in maas.stream_chat_completion(payload):
                        for event in decoder.feed(chunk):
                            if event == "[DONE]":
                                # Determine finish reason based on native tool calls
                                finish_reason = "tool_calls" if saw_native_tool else "stop"
                                yield f"data: {json.dumps({'choices': [{'finish_reason': finish_reason}]})}\n\n".encode()
                                yield b"data: [DONE]\n\n"
                                return
                            try:
                                chunk_json = json.loads(event)
                                if "usage" in chunk_json:
                                    final_usage = chunk_json["usage"]
                            except json.JSONDecodeError:
                                continue

                            for choice in chunk_json.get("choices", []):
                                delta = choice.get("delta", {})
                                reasoning = delta.get("reasoning_content")
                                if isinstance(reasoning, str) and reasoning:
                                    # logger.debug(f"{reasoning}",end="",flush=True)
                                    tracker.update(reasoning)
                                    yield _reason_sse(reasoning)

                                tool_calls = delta.get("tool_calls")
                                if tool_calls:
                                    saw_native_tool = True
                                    tracker.update(tool_calls)
                                    yield _tool_calls_sse(tool_calls)

                                content = delta.get("content")
                                if isinstance(content, str) and content:
                                    tracker.update(content)
                                    yield _content_sse(content)
                finally:
                    tracker.finalize(final_usage)

            return StreamingResponse(stream(), media_type="text/event-stream")

        # 1. No stream response
        response = await maas.chat_completion(payload)

        logger.debug(f"Raw MAAS response: {json.dumps(response)}")
        assistant_message = response.get("choices", [{}])[0].get("message", {})
        assistant_text = _extract_assistant_text(response)
        if assistant_text and not assistant_message.get("tool_calls"):
            translated, remaining = _translate_tool_call(assistant_text)
            if translated:
                tool_event = json.loads(translated)
                assistant_message["tool_calls"] = tool_event["choices"][0]["delta"]["tool_calls"]
                assistant_message["content"] = remaining or None
                assistant_message.pop("function_call", None)
        if assistant_text:
            storage.add_message(session.conversation.id, "assistant", assistant_text)
            # background_tasks.add_task(app.state.extractor.process_and_commit, assistant_text)
        return response

    from .routes import knowledge
    app.include_router(knowledge.router)
    # Include the anthropic_router last so its catch-all doesn't intercept other routes
    app.include_router(anthropic_router)

    return app

# Global app instance for Gunicorn/Uvicorn when not using the factory pattern
app = create_app()
