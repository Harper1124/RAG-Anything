"""Configuration for the optional semantic hierarchy sidecar."""

from dataclasses import dataclass

from .exceptions import HierarchyConfigError


_HIERARCHY_MODES = frozenset({"off", "augment", "only"})


@dataclass(frozen=True)
class HierarchyConfig:
    """Validated hierarchy settings independent of RAG-Anything runtime wiring.

    Keeping this configuration in the hierarchy package lets P0 exercise all
    validation without importing clustering libraries or changing query paths.
    """

    enable_hierarchy: bool = False
    hierarchy_mode: str = "off"
    hierarchy_auto_mark_dirty: bool = True
    hierarchy_allow_stale_snapshot: bool = False
    hierarchy_cluster_size: int = 20
    hierarchy_max_levels: int = 6
    hierarchy_min_entities: int = 5
    hierarchy_reduction_dimension: int = 10
    hierarchy_random_state: int = 0
    hierarchy_seed_top_k: int = 8
    hierarchy_seed_min_score: float | None = None
    hierarchy_max_path_nodes: int = 30
    hierarchy_max_summary_tokens: int = 1800
    hierarchy_max_source_chunks: int = 8
    hierarchy_include_modal_entities: bool = True
    hierarchy_generate_level_relations: bool = False
    hierarchy_storage_dir: str | None = None

    def __post_init__(self) -> None:
        if self.hierarchy_mode not in _HIERARCHY_MODES:
            raise HierarchyConfigError(
                "hierarchy_mode must be one of: off, augment, only"
            )

        positive_fields = (
            "hierarchy_cluster_size",
            "hierarchy_max_levels",
            "hierarchy_min_entities",
            "hierarchy_reduction_dimension",
            "hierarchy_seed_top_k",
            "hierarchy_max_path_nodes",
            "hierarchy_max_summary_tokens",
            "hierarchy_max_source_chunks",
        )
        for field_name in positive_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise HierarchyConfigError(f"{field_name} must be a positive integer")

        if isinstance(self.hierarchy_random_state, bool) or not isinstance(
            self.hierarchy_random_state, int
        ):
            raise HierarchyConfigError("hierarchy_random_state must be an integer")

        if self.hierarchy_seed_min_score is not None:
            score = self.hierarchy_seed_min_score
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise HierarchyConfigError(
                    "hierarchy_seed_min_score must be a number or None"
                )
            if not 0.0 <= float(score) <= 1.0:
                raise HierarchyConfigError(
                    "hierarchy_seed_min_score must be between 0 and 1"
                )

        if self.hierarchy_storage_dir is not None:
            if not isinstance(self.hierarchy_storage_dir, str):
                raise HierarchyConfigError(
                    "hierarchy_storage_dir must be a non-empty string or None"
                )
            normalized = self.hierarchy_storage_dir.strip()
            if not normalized:
                raise HierarchyConfigError(
                    "hierarchy_storage_dir must be a non-empty string or None"
                )
            object.__setattr__(self, "hierarchy_storage_dir", normalized)
