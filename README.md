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

## 🧪 Testing
Run the test suite:
```bash
pytest
```
Or run the basic route smoke test:
```bash
bash scripts/smoke.sh
```
