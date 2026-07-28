"""Immutable data contracts for hierarchy construction and retrieval."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable

from .exceptions import HierarchyValidationError


_NODE_TYPES = frozenset({"base", "aggregate", "synthetic_root"})
_MANIFEST_STATUSES = frozenset({"building", "ready", "failed", "stale"})


def stable_unique(values: Iterable[str]) -> tuple[str, ...]:
    """Return normalized, de-duplicated strings in deterministic order."""

    normalized = {value.strip() for value in values if value and value.strip()}
    return tuple(sorted(normalized))


def make_hierarchy_node_id(
    hierarchy_version: str, level: int, child_ids: Iterable[str]
) -> str:
    """Create an aggregate node ID without depending on an LLM display name."""

    version = hierarchy_version.strip()
    children = stable_unique(child_ids)
    if not version:
        raise HierarchyValidationError("hierarchy_version must not be empty")
    if isinstance(level, bool) or not isinstance(level, int) or level <= 0:
        raise HierarchyValidationError("aggregate node level must be positive")
    if not children:
        raise HierarchyValidationError("aggregate node must have at least one child")
    payload = "\x1f".join((version, str(level), *children)).encode("utf-8")
    return f"hier-{sha256(payload).hexdigest()}"


@dataclass(frozen=True)
class BaseEntityRecord:
    entity_id: str
    entity_name: str
    entity_type: str
    description: str
    source_chunk_ids: tuple[str, ...] = ()
    source_doc_ids: tuple[str, ...] = ()
    file_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.entity_id.strip():
            raise HierarchyValidationError("entity_id must not be empty")
        object.__setattr__(self, "entity_id", self.entity_id.strip())
        object.__setattr__(self, "entity_name", self.entity_name.strip())
        object.__setattr__(self, "entity_type", self.entity_type.strip())
        object.__setattr__(self, "description", self.description.strip())
        object.__setattr__(
            self, "source_chunk_ids", stable_unique(self.source_chunk_ids)
        )
        object.__setattr__(self, "source_doc_ids", stable_unique(self.source_doc_ids))
        object.__setattr__(self, "file_paths", stable_unique(self.file_paths))


@dataclass(frozen=True)
class BaseRelationRecord:
    relation_id: str
    source_entity_id: str
    target_entity_id: str
    description: str
    source_chunk_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        required = {
            "relation_id": self.relation_id,
            "source_entity_id": self.source_entity_id,
            "target_entity_id": self.target_entity_id,
        }
        for field_name, value in required.items():
            if not value.strip():
                raise HierarchyValidationError(f"{field_name} must not be empty")
            object.__setattr__(self, field_name, value.strip())
        object.__setattr__(self, "description", self.description.strip())
        object.__setattr__(
            self, "source_chunk_ids", stable_unique(self.source_chunk_ids)
        )


@dataclass(frozen=True)
class HierarchyNode:
    node_id: str
    level: int
    parent_id: str | None
    name: str
    summary: str
    child_ids: tuple[str, ...]
    source_entity_ids: tuple[str, ...]
    source_chunk_ids: tuple[str, ...]
    source_doc_ids: tuple[str, ...]
    node_type: str
    hierarchy_version: str

    def __post_init__(self) -> None:
        if not self.node_id.strip():
            raise HierarchyValidationError("node_id must not be empty")
        if isinstance(self.level, bool) or not isinstance(self.level, int):
            raise HierarchyValidationError("node level must be an integer")
        if self.level < 0:
            raise HierarchyValidationError("node level must not be negative")
        if self.node_type not in _NODE_TYPES:
            raise HierarchyValidationError(
                "node_type must be base, aggregate, or synthetic_root"
            )
        if self.level == 0 and self.node_type != "base":
            raise HierarchyValidationError("level 0 nodes must have node_type='base'")
        if self.level > 0 and self.node_type == "base":
            raise HierarchyValidationError("base nodes must be at level 0")
        if not self.hierarchy_version.strip():
            raise HierarchyValidationError("hierarchy_version must not be empty")

        node_id = self.node_id.strip()
        parent_id = self.parent_id.strip() if self.parent_id else None
        if parent_id == node_id:
            raise HierarchyValidationError("a node cannot be its own parent")

        object.__setattr__(self, "node_id", node_id)
        object.__setattr__(self, "parent_id", parent_id)
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "summary", self.summary.strip())
        object.__setattr__(self, "child_ids", stable_unique(self.child_ids))
        object.__setattr__(
            self, "source_entity_ids", stable_unique(self.source_entity_ids)
        )
        object.__setattr__(
            self, "source_chunk_ids", stable_unique(self.source_chunk_ids)
        )
        object.__setattr__(self, "source_doc_ids", stable_unique(self.source_doc_ids))
        object.__setattr__(
            self, "hierarchy_version", self.hierarchy_version.strip()
        )

        if node_id in self.child_ids:
            raise HierarchyValidationError("a node cannot be its own child")
        if self.node_type == "base" and self.child_ids:
            raise HierarchyValidationError("base nodes cannot have children")


@dataclass(frozen=True)
class HierarchyRelation:
    relation_id: str
    source_node_id: str
    target_node_id: str
    level: int
    description: str
    supporting_relation_ids: tuple[str, ...]
    supporting_entity_ids: tuple[str, ...]
    hierarchy_version: str

    def __post_init__(self) -> None:
        for field_name in (
            "relation_id",
            "source_node_id",
            "target_node_id",
            "hierarchy_version",
        ):
            value = getattr(self, field_name)
            if not value.strip():
                raise HierarchyValidationError(f"{field_name} must not be empty")
            object.__setattr__(self, field_name, value.strip())
        if (
            isinstance(self.level, bool)
            or not isinstance(self.level, int)
            or self.level < 0
        ):
            raise HierarchyValidationError(
                "relation level must be a non-negative integer"
            )
        if self.source_node_id == self.target_node_id:
            raise HierarchyValidationError("hierarchy relations cannot be self-edges")
        object.__setattr__(self, "description", self.description.strip())
        object.__setattr__(
            self,
            "supporting_relation_ids",
            stable_unique(self.supporting_relation_ids),
        )
        object.__setattr__(
            self,
            "supporting_entity_ids",
            stable_unique(self.supporting_entity_ids),
        )


@dataclass(frozen=True)
class HierarchyManifest:
    hierarchy_version: str
    status: str
    created_at: str
    activated_at: str | None
    source_fingerprint: str
    entity_count: int
    relation_count: int
    level_count: int
    embedding_model: str
    embedding_dimension: int
    llm_model: str
    cluster_config_hash: str
    prompt_version: str
    error: str | None

    def __post_init__(self) -> None:
        if not self.hierarchy_version.strip():
            raise HierarchyValidationError("hierarchy_version must not be empty")
        if self.status not in _MANIFEST_STATUSES:
            raise HierarchyValidationError(
                "manifest status must be building, ready, failed, or stale"
            )
        for field_name in ("entity_count", "relation_count", "level_count"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise HierarchyValidationError(
                    f"{field_name} must be a non-negative integer"
                )
        if (
            isinstance(self.embedding_dimension, bool)
            or not isinstance(self.embedding_dimension, int)
            or self.embedding_dimension < 0
        ):
            raise HierarchyValidationError(
                "embedding_dimension must be a non-negative integer"
            )


@dataclass(frozen=True)
class EntitySeed:
    entity_id: str
    entity_name: str
    score: float
    source_chunk_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.entity_id.strip():
            raise HierarchyValidationError("seed entity_id must not be empty")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise HierarchyValidationError("seed score must be numeric")
        object.__setattr__(self, "entity_id", self.entity_id.strip())
        object.__setattr__(self, "entity_name", self.entity_name.strip())
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(
            self, "source_chunk_ids", stable_unique(self.source_chunk_ids)
        )


@dataclass(frozen=True)
class LCARetrievalResult:
    query: str
    hierarchy_version: str
    seeds: tuple[EntitySeed, ...]
    local_lca_ids: tuple[str, ...]
    node_ids: tuple[str, ...]
    parent_edges: tuple[tuple[str, str], ...]
    relation_ids: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    warnings: tuple[str, ...]
