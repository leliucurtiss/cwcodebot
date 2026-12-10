# Local Code Assistant Harness

A stateful proxy between LLM clients (like Claude Code and VS Code Copilot Chat) and stateless OpenAI-compatible MaaS endpoints. It manages project/conversation memory and rebuilds bounded prompts for every request.

## ## 🛠️ Server Installation & Setup

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config.example.yaml config.yaml
```

### 2. Configuration
Edit `config.yaml` to set your upstream provider:
- `maas.base_url`: Your OpenAI-compatible `/v1` URL.
- `maas.api_key`: Your API key (or use `${DEVSTRAL_API_KEY}`).
- `maas.default_model`: The model name provided by your MaaS.
- `workspace.root`: Local project path to expose read-only to the harness.

### 3. Run the Server
```bash
export DEVSTRAL_API_KEY="your-key-here"
bash scripts/run.sh
```

## 🏗️ Architecture & Design

The harness follows a linear pipeline:
`Client Request` $\rightarrow$ `SessionManager` $\rightarrow$ `MemoryManager` $\rightarrow$ `ContextPacker` $\rightarrow$ `MaasGateway` $\rightarrow$ `Upstream LLM`.

### Key Components
- **`SessionManager`**: Resolves project and conversation IDs from `X-Harness-Project-ID` and `X-Harness-Conversation-ID` headers.
- **`MemoryManager`**: Manages hierarchical memory (Project $\rightarrow$ Conversation $\rightarrow$ Recent Messages) stored in SQLite.
- **`ContextPacker`**: Rebuilds the bounded prompt for every request, integrating memory and workspace content.
- **`WorkspaceReader`**: Provides strictly read-only access to the local filesystem.
- **`MaasGateway`**: Handles communication with the upstream API.

### Memory and Knowlege  Hierarchy
```text
project memory
  -> conversation memory
      -> recent raw messages
          -> explicit files from workspace/raw
```

## 🔌 Other Integrations

### VS Code Copilot Chat
Configure Copilot Chat to use the local harness API base at `http://127.0.0.1:8000/v1`. Use any placeholder API key (e.g., `local`), as the harness manages the actual MaaS credentials.

### Codex CLI
The `/v1/responses` adapter supports text, function tools, and custom tools with an OpenAI-compatible chat-completions upstream. It requires a tool-capable upstream model. Built-in web search, images, stored responses, and structured output are not supported. Codex must send the full conversation history.

Reasoning effort is forwarded as `reasoning_effort` when provided; upstream model/provider support varies. The adapter accepts Codex's automatic summary, reasoning context, and encrypted-reasoning requests, but cannot provide summaries or replay encrypted reasoning through Chat Completions. Thus `context = "all_turns"` cannot preserve prior reasoning, which may reduce multi-turn reasoning quality. Codex custom tools are mapped to function tools; grammar is included in the tool description, not enforced by the upstream. Namespaced tools in `additional_tools` are made available for the whole upstream request, since Chat Completions cannot represent their original position in the conversation.

For a local HTTP-only instance on port 8001 (without changing an existing server):
```bash
source .venv/bin/activate
python -m uvicorn local_ai_harness.app:app --host 127.0.0.1 --port 8001
```

In another terminal, launch Codex with temporary provider overrides; replace the model with the upstream model ID:
```bash
codex -m YOUR_UPSTREAM_MODEL \
  -c 'model_provider="cwcodebot"' \
  -c 'model_providers.cwcodebot.name="cwcodebot"' \
  -c 'model_providers.cwcodebot.base_url="http://127.0.0.1:8001/v1"' \
  -c 'model_providers.cwcodebot.wire_api="responses"' \
  -c 'web_search="disabled"'
```
If harness authentication is enabled, configure the Codex provider to send a harness API key via an environment variable. Requests and relevant workspace content are forwarded to the configured upstream provider.

## 🧪 Testing
Run the test suite:
```bash
pytest
```
Or run the basic route smoke test:
```bash
bash scripts/smoke.sh
```
