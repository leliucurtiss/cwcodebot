# Knowledge Network (Referential Knowledge Graph)

## 🎯 Purpose
The Knowledge Network transforms the harness from a passive memory proxy into an active intelligence engine. Instead of relying on linear chat history or fuzzy semantic search, it maintains a deterministic map of the project's "Truths"—architectural decisions, key logic locations, and entity relationships.

## 🛠️ Design Philosophy: "Discovery vs. Truth"
The core tenet is the separation of **Navigation** from **Evidence**:
- **The Graph is for Discovery**: It is used to find *where* to look. It stores symbolic pointers (anchors) to the codebase.
- **The Raw Source is for Truth**: The graph never provides the "fact" as text. It provides a pointer. The harness then fetches the raw code from that pointer to provide the evidence to the LLM.

### Key Guarantees:
1. **Zero Hallucination**: If a pointer cannot be verified against the current raw source (JIT Verification), it is discarded.
2. **Symbolic Stability**: Pointers use function/class names (Symbolic Anchors) rather than line numbers to remain robust against code shifts.
3. **Self-Healing**: Stale or broken pointers are automatically detected and updated via a re-discovery loop.
4. **Human-in-the-Loop**: A dedicated web interface allows humans to audit the graph, prune errors, and promote high-value facts.

## 🗺️ Implementation Roadmap

### Phase 1: Foundation (Storage & Schema)
- Implement `nodes` and `edges` tables in SQLite.
- Create the `KnowledgeManager` to handle graph operations (upsert, traverse, delete).

### Phase 2: The Extraction Pipeline
- Build the "Skeptic" pipeline: Candidate Generation $\rightarrow$ Source Anchoring $\rightarrow$ Adversarial Verification $\rightarrow$ Commit.
- Implement symbolic anchor resolution (mapping symbols to current line numbers).

### Phase 3: Intelligence Integration
- Integrate Knowledge Retrieval into the `ContextPacker`.
- Implement JIT (Just-In-Time) verification during prompt construction.

### Phase 4: Human-in-the-Loop (UI)
- Develop `/harness/knowledge` API endpoints.
- Create a web-based visualization page for auditing the network.

### Phase 5: Production Rollout
- Deploy via Blue-Green strategy.
- Monitor precision and recall via user feedback.
