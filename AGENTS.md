# AI Agent Instructions: Local Code Assistant Harness

This project is a stateful proxy between LLM clients (like VS Code Continue or Claude Code) and stateless OpenAI-compatible MaaS endpoints. It manages project/conversation memory and rebuilds bounded prompts for every request.

## 🚀 Quick Start & Development

- **Quick Start**: See [README.md](README.md) for setup instructions.
- **Run Server**: `bash scripts/run.sh`
- **Smoke Test**: `bash scripts/smoke.sh`
- **Unit Tests**: Run `pytest` in the root directory.

## 🏗️ Architecture & Request Flow

The harness follows a linear pipeline to construct the final prompt:
`Client Request` $\rightarrow$ `FastAPI Endpoint` $\rightarrow$ `SessionManager` $\rightarrow$ `MemoryManager` $\rightarrow$ `ContextPacker` $\rightarrow$ `MaasGateway` $\rightarrow$ `Upstream LLM`.

### Core Components
- **`SessionManager`**: Resolves `project_id` and `conversation_id` from `X-Harness-Project-ID` and `X-Harness-Conversation-ID` headers.
- **`MemoryManager`**: Manages hierarchical memory (Project $\rightarrow$ Conversation $\rightarrow$ Recent Messages) stored in SQLite.
- **`ContextPacker`**: Rebuilds the bounded prompt for every request, integrating memory and workspace content.
- **`WorkspaceReader`**: Provides read-only access to the local filesystem with size constraints.
- **`MaasGateway`**: Handles HTTP communication with the upstream API, including retries and error translation.

## 🛠️ Project Conventions

- **Configuration**: Managed via `config.yaml` (see `config.example.yaml`). Supports environment variable expansion.
- **Error Handling**: 
    - Upstream failures are captured as `MaasUpstreamError`.
    - A global FastAPI exception handler translates these to `502 Bad Gateway` with structured JSON.
- **Coding Style**: Modern Python 3.10+, heavy use of `asyncio`, `dataclasses`, and strict type hinting.

## 📂 Key Files
- `local_ai_harness/app.py`: App entry point and dependency injection.
- `local_ai_harness/gateway.py`: Upstream API communication.
- `local_ai_harness/context.py`: Prompt construction and context window management.
- `local_ai_harness/session.py` & `local_ai_harness/memory.py`: State and memory management.
- `local_ai_harness/config.py`: Configuration schema and loading.

## ⚠️ Potential Pitfalls
- **Context Budget**: Be mindful of `safe_input_budget` and `output_reserve` in `ContextConfig`.
- **Read-Only**: The `WorkspaceReader` is strictly read-only.
- **Stateless Upstream**: The harness must rebuild the entire prompt history for every turn; efficiency in `ContextPacker` is critical.
