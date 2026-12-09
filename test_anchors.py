from pathlib import Path
from local_ai_harness.anchors import SymbolicAnchorResolver
import json

def test_anchor_resolution():
    workspace_root = Path(".").absolute()
    resolver = SymbolicAnchorResolver(workspace_root)

    anchors_to_test = [
        'local_ai_harness/storage.py :: nodes',
        'local_ai_harness/knowledge.py :: KnowledgeManager.upsert_node',
        'local_ai_harness/knowledge.py :: KnowledgeManager.add_edge',
        'local_ai_harness/app.py :: create_app',
        'local_ai_harness/routes/knowledge.py :: GET /knowledge/graph',
        'local_ai_harness/app.py :: GET /harness/knowledge/graph', # This one should fail if it's not in app.py
    ]

    results = {}
    for ref in anchors_to_test:
        anchor = resolver.resolve(ref)
        if anchor:
            results[ref] = (anchor.start_line, anchor.end_line)
        else:
            results[ref] = None

    return results

if __name__ == "__main__":
    print(json.dumps(test_anchor_resolution(), indent=2))
