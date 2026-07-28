"""Optional semantic hierarchy primitives.

P0 intentionally exposes only dependency-free models and algorithms. Runtime
LightRAG adapters, persistence, building, and query integration are later
phases.
"""

from .config import HierarchyConfig
from .exceptions import (
    HierarchyConfigError,
    HierarchyCycleError,
    HierarchyError,
    HierarchyValidationError,
)
from .lca import ancestor_chain, lowest_common_ancestor, retrieve_minimal_subtree
from .models import (
    BaseEntityRecord,
    BaseRelationRecord,
    EntitySeed,
    HierarchyManifest,
    HierarchyNode,
    HierarchyRelation,
    LCARetrievalResult,
    make_hierarchy_node_id,
    stable_unique,
)
from .snapshot import HierarchySnapshot, HierarchyValidationResult

__all__ = [
    "BaseEntityRecord",
    "BaseRelationRecord",
    "EntitySeed",
    "HierarchyConfig",
    "HierarchyConfigError",
    "HierarchyCycleError",
    "HierarchyError",
    "HierarchyManifest",
    "HierarchyNode",
    "HierarchyRelation",
    "HierarchySnapshot",
    "HierarchyValidationError",
    "HierarchyValidationResult",
    "LCARetrievalResult",
    "ancestor_chain",
    "lowest_common_ancestor",
    "make_hierarchy_node_id",
    "retrieve_minimal_subtree",
    "stable_unique",
]
