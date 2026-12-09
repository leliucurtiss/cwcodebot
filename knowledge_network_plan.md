# Knowledge Network Execution Plan

This document tracks the step-by-step implementation of the Referential Knowledge Graph.

## 🏁 Status: 🟢 Initializing

---

## 🟦 Phase 1: Foundation (Storage & Schema)
**Goal**: Establish the data structures needed to store a referential graph.

- [ ] **Step 1.1**: Modify `local_ai_harness/storage.py` to include `nodes` and `edges` tables.
    - `nodes`: `id, name, type, metadata`
    - `edges`: `id, source_id, target_id, predicate, source_ref, strength`
- [ ] **Step 1.2**: Create `local_ai_harness/knowledge.py` and implement `KnowledgeManager`.
    - Methods: `add_node()`, `add_edge()`, `get_neighbors(node_id)`, `find_node(name)`.
- [ ] **Step 1.3**: Integrate `KnowledgeManager` into `create_app` in `app.py`.

## 🟩 Phase 2: The Extraction Pipeline
**Goal**: Populate the graph with verified, anchored facts.

- [ ] **Step 2.1**: Implement the `SymbolicAnchor` resolver.
    - Logic to map `filename :: symbol` $\rightarrow$ `line_range`.
- [ ] **Step 2.2**: Build the "Skeptic" Extraction Agent.
    - Prompting logic to extract triples with mandatory source references.
    - Implementation of the "Refutation" pass (Skeptic agent).
- [ ] **Step 2.3**: Create a background task/trigger to process new conversations/files into knowledge.

## 🟨 Phase 3: Intelligence Integration
**Goal**: Use the graph to improve LLM prompts.

- [ ] **Step 3.1**: Update `ContextPacker` in `local_ai_harness/context.py`.
    - Add `get_knowledge_context(query)` method.
- [ ] **Step 3.2**: Implement JIT Verification.
    - Verify pointer $\rightarrow$ Fetch Raw Code $\rightarrow$ Confirm Relevance $\rightarrow$ Inject.
- [ ] **Step 3.3**: Test precision vs. standard RAG.

## 🟧 Phase 4: Human-in-the-Loop (UI)
**Goal**: Enable human auditing and quality control.

- [ ] **Step 4.1**: Implement API routes in `app.py` (or new router).
    - `GET /harness/knowledge/graph`: Return JSON representation of the network.
    - `POST /harness/knowledge/verify`: Mark/unmark facts.
- [ ] **Step 4.2**: Build the Web Presentation Page.
    - Simple HTML/JS visualization (using a library like Vis.js or Cytoscape.js).
    - Interface to delete or edit edges.

## 🟥 Phase 5: Production Rollout
**Goal**: Stable online transition.

- [ ] **Step 5.1**: Implement feature flags for Knowledge Network.
- [ ] **Step 5.2**: Deploy via Blue-Green switch.
- [ ] **Step 5.3**: Final sanity check and "Online" switch.
