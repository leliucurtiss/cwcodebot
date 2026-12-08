from __future__ import annotations

import uuid
import json
from dataclasses import dataclass
from typing import Any
from .storage import Storage, utc_now

@dataclass
class KNNode:
    id: str
    name: str
    type: str
    metadata: dict[str, Any]
    created_at: str
    updated_at: str

@dataclass
class KNEdge:
    id: str
    source_id: str
    target_id: str
    predicate: str
    source_ref: str
    strength: float
    created_at: str
    updated_at: str

class KnowledgeManager:
    def __init__(self, storage: Storage):
        self.storage = storage

    def upsert_node(self, name: str, node_type: str, metadata: dict[str, Any] | None = None) -> KNNode:
        metadata = metadata or {}
        with self.storage.session() as conn:
            # Find existing node with same name and type to avoid duplicates
            row = conn.execute(
                "SELECT id FROM kn_nodes WHERE name = ? AND type = ?",
                (name, node_type)
            ).fetchone()

            now = utc_now()
            if row:
                node_id = row["id"]
                conn.execute(
                    "UPDATE kn_nodes SET metadata = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(metadata), now, node_id)
                )
            else:
                node_id = f"node-{uuid.uuid4().hex[:12]}"
                conn.execute(
                    "INSERT INTO kn_nodes (id, name, type, metadata, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (node_id, name, node_type, json.dumps(metadata), now, now)
                )

            # Return the updated node
            res = conn.execute("SELECT * FROM kn_nodes WHERE id = ?", (node_id,)).fetchone()
            node_data = dict(res)
            return KNNode(
                id=node_data["id"],
                name=node_data["name"],
                type=node_data["type"],
                metadata=json.loads(node_data["metadata"]),
                created_at=node_data["created_at"],
                updated_at=node_data["updated_at"]
            )

    def add_edge(self, source_name: str, source_type: str, target_name: str, target_type: str, predicate: str, source_ref: str) -> KNEdge:
        # Ensure both nodes exist
        source = self.upsert_node(source_name, source_type)
        target = self.upsert_node(target_name, target_type)

        now = utc_now()
        edge_id = f"edge-{uuid.uuid4().hex[:12]}"

        with self.storage.session() as conn:
            # Check if this specific relationship already exists
            row = conn.execute(
                "SELECT id FROM kn_edges WHERE source_id = ? AND target_id = ? AND predicate = ?",
                (source.id, target.id, predicate)
            ).fetchone()

            if row:
                edge_id = row["id"]
                conn.execute(
                    "UPDATE kn_edges SET source_ref = ?, updated_at = ? WHERE id = ?",
                    (source_ref, now, edge_id)
                )
            else:
                conn.execute(
                    "INSERT INTO kn_edges (id, source_id, target_id, predicate, source_ref, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (edge_id, source.id, target.id, predicate, source_ref, now, now)
                )

        return KNEdge(
            id=edge_id,
            source_id=source.id,
            target_id=target.id,
            predicate=predicate,
            source_ref=source_ref,
            strength=1.0,
            created_at=now,
            updated_at=now
        )

    def get_neighbors(self, node_name: str) -> list[dict[str, Any]]:
        with self.storage.session() as conn:
            # Find the node first
            node = conn.execute("SELECT id FROM kn_nodes WHERE name = ?", (node_name,)).fetchone()
            if not node:
                return []

            node_id = node["id"]
            return self.get_node_neighborhood(node_id)["edges"]

    def get_node_neighborhood(self, node_id: str) -> dict[str, Any]:
        with self.storage.session() as conn:
            node_row = conn.execute("SELECT * FROM kn_nodes WHERE id = ?", (node_id,)).fetchone()
            if not node_row:
                return {"node": None, "edges": []}

            node_data = dict(node_row)
            edges = conn.execute(
                """
                SELECT e.*,
                       n1.name as source_name, n1.type as source_type,
                       n2.name as target_name, n2.type as target_type
                FROM kn_edges e
                JOIN kn_nodes n1 ON e.source_id = n1.id
                JOIN kn_nodes n2 ON e.target_id = n2.id
                WHERE e.source_id = ? OR e.target_id = ?
                """,
                (node_id, node_id)
            ).fetchall()

            return {
                "node": KNNode(
                    id=node_data["id"],
                    name=node_data["name"],
                    type=node_data["type"],
                    metadata=json.loads(node_data["metadata"]),
                    created_at=node_data["created_at"],
                    updated_at=node_data["updated_at"]
                ),
                "edges": [dict(row) for row in edges]
            }

    def get_full_graph(self) -> dict[str, Any]:
        with self.storage.session() as conn:
            nodes = conn.execute("SELECT * FROM kn_nodes").fetchall()
            edges = conn.execute("SELECT * FROM kn_edges").fetchall()

            return {
                "nodes": [dict(n) for n in nodes],
                "edges": [dict(e) for e in edges]
            }

    def verify_edge(self, edge_id: str, verified: bool) -> bool:
        with self.storage.session() as conn:
            res = conn.execute(
                "UPDATE kn_edges SET verified = ?, updated_at = ? WHERE id = ?",
                (1 if verified else 0, utc_now(), edge_id)
            )
            return res.rowcount > 0

    def delete_edge(self, edge_id: str) -> bool:
        with self.storage.session() as conn:
            res = conn.execute("DELETE FROM kn_edges WHERE id = ?", (edge_id,))
            return res.rowcount > 0

    def find_node(self, name: str) -> KNNode | None:
        with self.storage.session() as conn:
            row = conn.execute("SELECT * FROM kn_nodes WHERE name = ?", (name,)).fetchone()
            if not row:
                return None
            node_data = dict(row)
            return KNNode(
                id=node_data["id"],
                name=node_data["name"],
                type=node_data["type"],
                metadata=json.loads(node_data["metadata"]),
                created_at=node_data["created_at"],
                updated_at=node_data["updated_at"]
            )

    def search_nodes(self, query: str) -> list[KNNode]:
        """Simple keyword search over node names and metadata."""
        keywords = query.lower().split()
        if not keywords:
            return []

        with self.storage.session() as conn:
            rows = conn.execute("SELECT * FROM kn_nodes").fetchall()

        results = []
        for row in rows:
            node_data = dict(row)
            name = node_data["name"].lower()
            metadata = node_data["metadata"].lower()
            if any(kw in name or kw in metadata for kw in keywords):
                results.append(KNNode(
                    id=node_data["id"],
                    name=node_data["name"],
                    type=node_data["type"],
                    metadata=json.loads(node_data["metadata"]),
                    created_at=node_data["created_at"],
                    updated_at=node_data["updated_at"]
                ))
        return results
