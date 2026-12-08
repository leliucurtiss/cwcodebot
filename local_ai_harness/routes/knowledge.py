from __future__ import annotations
from fastapi import APIRouter, Request, HTTPException, Response
from typing import Any

from pydantic import BaseModel

router = APIRouter(prefix="/knowledge", tags=["knowledge"])

class VerifyRequest(BaseModel):
    edge_id: str
    verified: bool | None = None
    delete: bool = False

class ScanRequest(BaseModel):
    path: str | None = None

@router.post("/scan")
async def scan_workspace(request: Request, req: ScanRequest):
    extractor = request.app.state.extractor
    workspace = request.app.state.workspace

    try:
        files = workspace.list_files(relative_path=req.path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    total_files = len(files)
    facts_committed = 0

    for file_path in files:
        try:
            text, _ = workspace.read_text(file_path)
            committed = await extractor.process_and_commit(text)
            facts_committed += committed
        except Exception as e:
            # Log error but continue scanning other files
            print(f"Error processing {file_path}: {e}")

    return {
        "files_scanned": total_files,
        "facts_committed": facts_committed
    }

@router.get("/graph")
async def get_graph(request: Request):
    knowledge_manager = request.app.state.knowledge_manager
    return knowledge_manager.get_full_graph()

@router.get("/node/{node_id}")
async def get_node(request: Request, node_id: str):
    knowledge_manager = request.app.state.knowledge_manager
    neighborhood = knowledge_manager.get_node_neighborhood(node_id)
    if neighborhood["node"] is None:
        raise HTTPException(status_code=404, detail="Node not found")
    return neighborhood

@router.post("/verify")
async def verify_edge(request: Request, req: VerifyRequest):
    knowledge_manager = request.app.state.knowledge_manager

    if req.delete:
        success = knowledge_manager.delete_edge(req.edge_id)
        if not success:
            raise HTTPException(status_code=404, detail="Edge not found")
        return {"status": "deleted"}

    if req.verified is not None:
        success = knowledge_manager.verify_edge(req.edge_id, req.verified)
        if not success:
            raise HTTPException(status_code=404, detail="Edge not found")
        return {"status": "verified"}

    raise HTTPException(status_code=400, detail="Must provide either verified or delete flag")

@router.get("")
@router.get("/")
async def knowledge_page(request: Request):
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Knowledge Network</title>
        <link rel="icon" href="/favicon.ico" type="image/svg+xml">
        <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
        <style>
            body {
                background: #0d1117;
                color: #d4d4d4;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                display: flex;
                height: 100vh;
                overflow: hidden;
            }
            #network-container {
                flex-grow: 1;
                height: 100%;
                background: #0d1117;
            }
            #side-panel {
                width: 400px;
                background: #161b22;
                border-left: 1px solid #30363d;
                display: flex;
                flex-direction: column;
                padding: 20px;
                box-sizing: border-box;
                overflow-y: auto;
                box-shadow: -5px 0 15px rgba(0,0,0,0.3);
            }
            h2 { color: #58a6ff; margin-top: 0; }
            .meta-item { margin-bottom: 10px; }
            .meta-label { color: #8b949e; font-size: 0.85em; display: block; }
            .meta-value { font-family: 'Cascadia Code', monospace; font-size: 0.9em; word-break: break-all; }
            .edge-item {
                background: #21262d;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 10px;
                margin-bottom: 10px;
                font-size: 0.9em;
            }
            .edge-predicate { color: #ffa657; font-weight: bold; }
            .source-link {
                color: #58a6ff;
                cursor: pointer;
                text-decoration: underline;
                font-size: 0.8em;
            }
            .actions { margin-top: 10px; display: flex; gap: 10px; }
            button {
                padding: 5px 10px;
                cursor: pointer;
                background: #238636;
                color: #fff;
                border: 1px solid rgba(240,246,252,0.1);
                border-radius: 6px;
                font-size: 0.8em;
            }
            button.delete { background: #da3633; }
            button:hover { filter: brightness(1.1); }
            #source-view {
                position: fixed;
                top: 0; left: 0; width: 100%; height: 100%;
                background: rgba(0,0,0,0.8);
                display: none;
                justify-content: center;
                align-items: center;
                z-index: 100;
            }
            #source-content-box {
                background: #0d1117;
                width: 80%;
                height: 80%;
                border: 1px solid #30363d;
                border-radius: 8px;
                display: flex;
                flex-direction: column;
                padding: 20px;
                box-sizing: border-box;
            }
            #source-code {
                flex-grow: 1;
                background: #000;
                color: #d4d4d4;
                padding: 15px;
                overflow: auto;
                font-family: 'Cascadia Code', monospace;
                white-space: pre;
                border-radius: 4px;
                border: 1px solid #333;
            }
            .close-btn {
                align-self: flex-end;
                margin-bottom: 10px;
                background: #30363d;
            }
            .empty-panel { color: #8b949e; text-align: center; margin-top: 50px; }
        </style>
    </head>
    <body>
        <div id="network-container"></div>
        <div id="side-panel">
            <div id="panel-content">
                <div class="empty-panel">Click a node to explore the Knowledge Network</div>
            </div>
        </div>
        <div id="source-view">
            <div id="source-content-box">
                <button class="close-btn" onclick="closeSource()">Close</button>
                <div id="source-path" style="margin-bottom: 10px; color: #8b949e; font-size: 0.9em;"></div>
                <pre id="source-code"></pre>
            </div>
        </div>
        <script>
            let network = null;
            let nodes = new vis.DataSet([]);
            let edges = new vis.DataSet([]);

            async function loadGraph() {
                const res = await fetch('/knowledge/graph');
                const data = await res.json();

                nodes.add(data.nodes.map(n => ({
                    id: n.id,
                    label: n.name,
                    color: {
                        background: n.type === 'concept' ? '#1f6feb' : '#238636',
                        border: '#30363d'
                    },
                    font: { color: '#fff' }
                })));

                edges.add(data.edges.map(e => ({
                    id: e.id,
                    from: e.source_id,
                    to: e.target_id,
                    label: e.predicate,
                    font: { color: '#8b949e', size: 12 },
                    color: { color: '#30363d' },
                    arrows: 'to'
                })));

                const container = document.getElementById('network-container');
                const dataSet = { nodes, edges };
                const options = {
                    physics: {
                        forceAtlas2Based: { gravitationalConstant: -50, centralGravity: 0.005, springLength: 100, springConstant: 0.08 },
                        maxVelocity: 50,
                        solver: 'forceAtlas2Based',
                        stabilization: { iterations: 150 }
                    },
                    nodes: { shape: 'dot', size: 16 },
                    edges: { smooth: { type: 'continuous' } }
                };
                network = new vis.Network(container, dataSet, options);

                network.on('click', params => {
                    if (params.nodes.length > 0) {
                        showNodeDetails(params.nodes[0]);
                    } else {
                        document.getElementById('panel-content').innerHTML = '<div class="empty-panel">Click a node to explore the Knowledge Network</div>';
                    }
                });
            }

            async function showNodeDetails(nodeId) {
                const res = await fetch(`/knowledge/node/${nodeId}`);
                const data = await res.json();
                const node = data.node;

                let html = `<h2>${node.name}</h2>`;
                html += `<div class="meta-item"><span class="meta-label">Type</span><span class="meta-value">${node.type}</span></div>`;
                html += `<div class="meta-item"><span class="meta-label">Metadata</span><pre class="meta-value" style="background:#000; padding:5px; border-radius:4px;">${JSON.stringify(node.metadata, null, 2)}</pre></div>`;
                html += `<h3 style="color: #8b949e; font-size: 1em; margin-top: 20px;">Connected Facts</h3>`;

                if (data.edges.length === 0) {
                    html += `<div class="empty-panel">No connected facts found.</div>`;
                } else {
                    data.edges.forEach(e => {
                        const isSource = e.source_id === nodeId;
                        const otherNodeName = isSource ? e.target_name : e.source_name;
                        const direction = isSource ? '→' : '←';

                        html += `
                        <div class="edge-item">
                            <div><strong>${node.name}</strong> <span class="edge-predicate">${e.predicate}</span> ${direction} <strong>${otherNodeName}</strong></div>
                            <div class="source-link" onclick="viewSource('${e.source_ref}')">Source: ${e.source_ref}</div>
                            <div class="actions">
                                <button onclick="verifyEdge('${e.id}', true)">Verify</button>
                                <button class="delete" onclick="verifyEdge('${e.id}', false, true)">Delete</button>
                            </div>
                        </div>`;
                    });
                }

                document.getElementById('panel-content').innerHTML = html;
            }

            async function viewSource(path) {
                if (!path) return;
                document.getElementById('source-view').style.display = 'flex';
                document.getElementById('source-path').textContent = path;
                document.getElementById('source-code').textContent = 'Loading source...';

                try {
                    const res = await fetch(`/knowledge/source/${encodeURIComponent(path)}`);
                    const text = await res.text();
                    document.getElementById('source-code').textContent = text;
                } catch (e) {
                    document.getElementById('source-code').textContent = 'Error loading source: ' + e;
                }
            }

            function closeSource() {
                document.getElementById('source-view').style.display = 'none';
            }

            async function verifyEdge(edgeId, verified, deleteEdge = false) {
                const body = { edge_id: edgeId };
                if (deleteEdge) body.delete = true;
                else body.verified = verified;

                try {
                    const res = await fetch('/knowledge/verify', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(body)
                    });
                    if (res.ok) {
                        alert('Edge updated successfully');
                        // In a real app, we'd refresh the graph or node details
                        // For now, just alert.
                    } else {
                        const err = await res.json();
                        alert('Error: ' + err.detail);
                    }
                } catch (e) {
                    alert('Network error: ' + e);
                }
            }

            loadGraph();
        </script>
    </body>
    </html>
    """
    return Response(content=html_content, media_type="text/html")

@router.get("/source/{path:path}")
async def get_source(request: Request, path: str):
    workspace = request.app.state.workspace
    anchor_resolver = request.app.state.anchor_resolver

    try:
        if " :: " in path:
            # It's a symbolic anchor, resolve it to a specific block
            anchor = anchor_resolver.resolve(path)
            if not anchor:
                raise HTTPException(status_code=404, detail=f"Could not resolve symbolic anchor: {path}")

            text, _ = workspace.read_text(anchor.file_path)
            lines = text.splitlines()
            # Extract the specific lines
            snippet = "\n".join(lines[anchor.start_line-1 : anchor.end_line])
            return Response(content=f"// Source: {anchor.file_path} (Lines {anchor.start_line}-{anchor.end_line})\n\n{snippet}", media_type="text/plain")

        # Otherwise, it's a standard file path
        text, _ = workspace.read_text(path)
        return Response(content=text, media_type="text/plain")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Source not found: {str(e)}")
