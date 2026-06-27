"""Knowledge Forest — SQLite backend."""

import json
import sqlite3
from pathlib import Path
from typing import Any

from fractalmd.knowledge.models import KnowledgeNode, NodeType


_SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_type TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '{}',
    tags TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS edges (
    parent_id INTEGER NOT NULL,
    child_id INTEGER NOT NULL,
    PRIMARY KEY (parent_id, child_id),
    FOREIGN KEY (parent_id) REFERENCES nodes(id) ON DELETE CASCADE,
    FOREIGN KEY (child_id) REFERENCES nodes(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);
CREATE INDEX IF NOT EXISTS idx_nodes_title ON nodes(title);
CREATE INDEX IF NOT EXISTS idx_edges_parent ON edges(parent_id);
CREATE INDEX IF NOT EXISTS idx_edges_child ON edges(child_id);
"""


class KnowledgeStore:
    """SQLite storage for Knowledge Forest nodes and edges."""

    def __init__(self, db_path: str = "knowledge_forest.db"):
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        if self.db_path == ":memory:":
            self._conn = conn
        return conn

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
        if self.db_path == ":memory:":
            self._conn = conn
        else:
            conn.close()

    # ── Node CRUD ───────────────────────────────────────────

    def create_node(self, node: KnowledgeNode) -> KnowledgeNode:
        with self._get_conn() as conn:
            cursor = conn.execute(
                "INSERT INTO nodes (node_type, title, content, tags, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    node.node_type.value,
                    node.title,
                    json.dumps(node.content, ensure_ascii=False),
                    json.dumps(node.tags, ensure_ascii=False),
                    node.created_at,
                ),
            )
            node.id = cursor.lastrowid
        return node

    def get_node(self, node_id: int) -> KnowledgeNode | None:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_node(row)

    def update_node(self, node_id: int, updates: dict[str, Any]) -> KnowledgeNode | None:
        allowed = {"title", "content", "tags"}
        fields = {k: v for k, v in updates.items() if k in allowed}
        if not fields:
            return self.get_node(node_id)

        if "content" in fields:
            fields["content"] = json.dumps(fields["content"], ensure_ascii=False)
        if "tags" in fields:
            fields["tags"] = json.dumps(fields["tags"], ensure_ascii=False)

        set_clause = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [node_id]

        with self._get_conn() as conn:
            conn.execute(f"UPDATE nodes SET {set_clause} WHERE id = ?", values)

        return self.get_node(node_id)

    def delete_node(self, node_id: int) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))

    # ── Queries ─────────────────────────────────────────────

    def list_by_type(self, node_type: NodeType, limit: int = 50) -> list[KnowledgeNode]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM nodes WHERE node_type = ? ORDER BY created_at DESC LIMIT ?",
                (node_type.value, limit),
            ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def search(self, query: str, limit: int = 20) -> list[KnowledgeNode]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM nodes WHERE title LIKE ? OR content LIKE ? ORDER BY created_at DESC LIMIT ?",
                (f"%{query}%", f"%{query}%", limit),
            ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def search_by_type(self, query: str, node_type: NodeType, limit: int = 20) -> list[KnowledgeNode]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM nodes WHERE node_type = ? AND (title LIKE ? OR content LIKE ?) ORDER BY created_at DESC LIMIT ?",
                (node_type.value, f"%{query}%", f"%{query}%", limit),
            ).fetchall()
        return [self._row_to_node(r) for r in rows]

    # ── Edge management ─────────────────────────────────────

    def link(self, parent_id: int, child_id: int) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO edges (parent_id, child_id) VALUES (?, ?)",
                (parent_id, child_id),
            )

    def unlink(self, parent_id: int, child_id: int) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "DELETE FROM edges WHERE parent_id = ? AND child_id = ?",
                (parent_id, child_id),
            )

    def get_children(self, node_id: int) -> list[KnowledgeNode]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT n.* FROM nodes n JOIN edges e ON n.id = e.child_id WHERE e.parent_id = ?",
                (node_id,),
            ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_parents(self, node_id: int) -> list[KnowledgeNode]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT n.* FROM nodes n JOIN edges e ON n.id = e.parent_id WHERE e.child_id = ?",
                (node_id,),
            ).fetchall()
        return [self._row_to_node(r) for r in rows]

    # ── Helpers ─────────────────────────────────────────────

    def _row_to_node(self, row: sqlite3.Row) -> KnowledgeNode:
        return KnowledgeNode(
            id=row["id"],
            node_type=NodeType(row["node_type"]),
            title=row["title"],
            content=json.loads(row["content"]) if row["content"] else {},
            tags=json.loads(row["tags"]) if row["tags"] else [],
            created_at=row["created_at"],
        )
