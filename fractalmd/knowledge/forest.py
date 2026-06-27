"""Knowledge Forest — public CRUD facade."""

from fractalmd.knowledge.models import KnowledgeNode, NodeType
from fractalmd.knowledge.store import KnowledgeStore


class KnowledgeForest:
    """Public API for the Knowledge Forest.

    Wraps KnowledgeStore with convenience methods that agents use.
    """

    def __init__(self, db_path: str = "knowledge_forest.db"):
        self.store = KnowledgeStore(db_path)

    # ── CRUD ────────────────────────────────────────────────

    def create_node(self, node: KnowledgeNode) -> KnowledgeNode:
        return self.store.create_node(node)

    def get_node(self, node_id: int) -> KnowledgeNode | None:
        return self.store.get_node(node_id)

    def update_node(self, node_id: int, updates: dict) -> KnowledgeNode | None:
        return self.store.update_node(node_id, updates)

    def delete_node(self, node_id: int) -> None:
        self.store.delete_node(node_id)

    # ── Type-specific queries ───────────────────────────────

    def get_papers(self, limit: int = 50) -> list[KnowledgeNode]:
        return self.store.list_by_type(NodeType.PAPER, limit)

    def get_hypotheses(self, limit: int = 50) -> list[KnowledgeNode]:
        return self.store.list_by_type(NodeType.HYPOTHESIS, limit)

    def get_experiments(self, limit: int = 50) -> list[KnowledgeNode]:
        return self.store.list_by_type(NodeType.EXPERIMENT, limit)

    def get_insights(self, limit: int = 50) -> list[KnowledgeNode]:
        return self.store.list_by_type(NodeType.INSIGHT, limit)

    def search_papers(self, query: str, limit: int = 10) -> list[KnowledgeNode]:
        return self.store.search_by_type(query, NodeType.PAPER, limit)

    def search_all(self, query: str, limit: int = 20) -> list[KnowledgeNode]:
        return self.store.search(query, limit)

    # ── Edge helpers ────────────────────────────────────────

    def link(self, parent_id: int, child_id: int) -> None:
        self.store.link(parent_id, child_id)

    def unlink(self, parent_id: int, child_id: int) -> None:
        self.store.unlink(parent_id, child_id)

    def get_children(self, node_id: int) -> list[KnowledgeNode]:
        return self.store.get_children(node_id)

    def get_parents(self, node_id: int) -> list[KnowledgeNode]:
        return self.store.get_parents(node_id)
