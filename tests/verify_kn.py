
import asyncio
import os
import json
import yaml
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from local_ai_harness.storage import Storage
from local_ai_harness.knowledge import KnowledgeManager
from local_ai_harness.extraction import KnowledgeExtractor, FactCandidate
from local_ai_harness.anchors import SymbolicAnchorResolver
from local_ai_harness.gateway import MaasGateway
from local_ai_harness.workspace import WorkspaceReader
from local_ai_harness.context import ContextBuilder, ChatMessage
from local_ai_harness.config import ContextConfig, MaasConfig

@dataclass
class MockProject:
    id: str
    root_path: str
    memory_summary: str
    created_at: str
    updated_at: str

class MockGateway(MaasGateway):
    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        content = payload["messages"][-1]["content"]

        # Handle Knowledge Extraction
        if "Knowledge Extraction Agent" in content:
            # We'll simulate extracting a fact about KnowledgeManager.upsert_node
            # based on the provided text of knowledge.py
            return {
                "choices": [{
                    "message": {
                        "content": json.dumps([
                            {
                                "subject": "KnowledgeManager",
                                "subject_type": "class",
                                "predicate": "has method",
                                "target": "upsert_node",
                                "target_type": "method",
                                "anchor": "local_ai_harness/knowledge.py :: upsert_node",
                                "evidence": "def upsert_node(self, name: str, node_type: str, metadata: dict[str, Any] | None = None) -> KNNode:"
                            }
                        ])
                    }
                }]
            }

        # Handle Skeptic Verification
        if "Skeptic Verifier" in content:
            return {
                "choices": [{
                    "message": {
                        "content": "TRUE"
                    }
                }]
            }

        return {"choices": [{"message": {"content": "OK"}}]}

async def main():
    # 1. Setup
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    workspace_root = Path(config["workspace"]["root"]).absolute()
    storage_path = Path(config["storage"]["sqlite_path"]).absolute()

    # Ensure data directory exists
    storage_path.parent.mkdir(parents=True, exist_ok=True)

    storage = Storage(storage_path)
    km = KnowledgeManager(storage)

    maas_cfg = MaasConfig(
        base_url=config["maas"]["base_url"],
        api_key=os.path.expandvars(config["maas"]["api_key"]),
        default_model=os.path.expandvars(config["maas"]["default_model"]),
        timeout_seconds=config["maas"]["timeout_seconds"]
    )
    # Use MockGateway instead of MaasGateway
    gateway = MockGateway(maas_cfg)

    resolver = SymbolicAnchorResolver(workspace_root)
    reader = WorkspaceReader(workspace_root, config["context"]["max_file_bytes"])

    extractor = KnowledgeExtractor(gateway, km, resolver)

    # 2. Populate graph with facts from knowledge.py
    print("--- Step 1: Populating Knowledge Graph (Simulated) ---")
    knowledge_py_path = workspace_root / "local_ai_harness" / "knowledge.py"
    text = knowledge_py_path.read_text(encoding="utf-8")

    committed = await extractor.process_and_commit(text)
    print(f"Committed {committed} facts from knowledge.py")

    # 3. Verify DB storage
    print("\n--- Step 2: Verifying DB Storage ---")
    graph = km.get_full_graph()
    print(f"Nodes: {len(graph['nodes'])}")
    print(f"Edges: {len(graph['edges'])}")

    if len(graph['edges']) == 0:
        print("ERROR: No edges committed to the graph!")
        return

    # 4. Verify ContextPacker retrieval
    print("\n--- Step 3 & 4: Verifying ContextPacker Retrieval and Injection ---")
    ctx_cfg = ContextConfig(
        model_context_max=config["context"]["model_context_max"],
        safe_input_budget=config["context"]["safe_input_budget"],
        output_reserve=config["context"]["output_reserve"],
        token_char_ratio=config["context"]["token_char_ratio"],
        token_safety_multiplier=config["context"]["token_safety_multiplier"],
        max_file_bytes=config["context"]["max_file_bytes"],
        max_compressed_length=10000
    )

    builder = ContextBuilder(ctx_cfg, reader)

    # Use a query that matches the simulated node "KnowledgeManager"
    sample_node = "KnowledgeManager"
    print(f"Using query: '{sample_node}'")

    incoming_messages = [
        ChatMessage(role="user", content=f"Tell me about {sample_node}")
    ]

    # Mock objects for build()
    project = MockProject("proj-1", str(workspace_root), "", "now", "now")

    result = builder.build(
        project=project,
        memory=None,
        stored_messages=[],
        incoming_messages=incoming_messages,
        context_files=[],
        knowledge_manager=km,
        anchor_resolver=resolver
    )

    # Check for verified knowledge in the prompt
    found_knowledge = False
    for msg in result.messages:
        if msg["role"] == "system" and "Verified Project Knowledge" in msg["content"]:
            found_knowledge = True
            print("SUCCESS: Verified Project Knowledge injected into prompt!")
            print("--- Injected Content ---")
            print(msg["content"])
            print("------------------------")

            # Verify that raw source code is present
            if "```" in msg["content"] and "Code:" in msg["content"]:
                print("SUCCESS: Raw source code snippet injected!")
            else:
                print("ERROR: Raw source code snippet missing from injection!")
            break

    if not found_knowledge:
        print("ERROR: Verified Project Knowledge NOT found in prompt!")

if __name__ == "__main__":
    asyncio.run(main())
