"""P0 tests for dependency-free hierarchy models and validation."""

from dataclasses import FrozenInstanceError

import pytest

from raganything.hierarchy import (
    BaseEntityRecord,
    HierarchyConfig,
    HierarchyConfigError,
    HierarchyNode,
    HierarchySnapshot,
    HierarchyValidationError,
    make_hierarchy_node_id,
)


VERSION = "test-v1"


def node(
    node_id: str,
    *,
    level: int = 0,
    parent_id: str | None = None,
    children: tuple[str, ...] = (),
    node_type: str | None = None,
) -> HierarchyNode:
    return HierarchyNode(
        node_id=node_id,
        level=level,
        parent_id=parent_id,
        name=node_id,
        summary=f"summary {node_id}",
        child_ids=children,
        source_entity_ids=(node_id,) if level == 0 else children,
        source_chunk_ids=(f"chunk-{node_id}",),
        source_doc_ids=("doc-1",),
        node_type=node_type or ("base" if level == 0 else "aggregate"),
        hierarchy_version=VERSION,
    )


def test_source_ids_are_deduplicated_and_sorted() -> None:
    record = BaseEntityRecord(
        entity_id=" entity-a ",
        entity_name="A",
        entity_type="concept",
        description="description",
        source_chunk_ids=("chunk-b", "chunk-a", "chunk-b", ""),
        source_doc_ids=("doc-b", "doc-a", "doc-b"),
        file_paths=("z.png", "a.png", "z.png"),
    )

    assert record.entity_id == "entity-a"
    assert record.source_chunk_ids == ("chunk-a", "chunk-b")
    assert record.source_doc_ids == ("doc-a", "doc-b")
    assert record.file_paths == ("a.png", "z.png")
    with pytest.raises(FrozenInstanceError):
        record.entity_id = "changed"  # type: ignore[misc]


def test_aggregate_node_id_ignores_child_order_and_display_name() -> None:
    first = make_hierarchy_node_id(VERSION, 1, ("b", "a", "b"))
    second = make_hierarchy_node_id(VERSION, 1, ("a", "b"))

    assert first == second
    assert first.startswith("hier-")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hierarchy_mode": "invalid"}, "hierarchy_mode"),
        ({"hierarchy_seed_top_k": 0}, "hierarchy_seed_top_k"),
        ({"hierarchy_max_levels": True}, "hierarchy_max_levels"),
        ({"hierarchy_seed_min_score": 1.1}, "hierarchy_seed_min_score"),
        ({"hierarchy_storage_dir": "  "}, "hierarchy_storage_dir"),
    ],
)
def test_hierarchy_config_rejects_invalid_values(kwargs, message) -> None:
    with pytest.raises(HierarchyConfigError, match=message):
        HierarchyConfig(**kwargs)


def test_hierarchy_config_defaults_keep_feature_off() -> None:
    config = HierarchyConfig()

    assert config.enable_hierarchy is False
    assert config.hierarchy_mode == "off"


def test_node_rejects_self_parent_and_invalid_level() -> None:
    with pytest.raises(HierarchyValidationError, match="own parent"):
        node("a", parent_id="a")
    with pytest.raises(HierarchyValidationError, match="level 0"):
        node("aggregate", node_type="aggregate")


def test_snapshot_reports_orphan_parent() -> None:
    snapshot = HierarchySnapshot(VERSION, [node("a", parent_id="missing")])

    result = snapshot.validate()

    assert not result.is_valid
    assert any("missing parent" in error for error in result.errors)


def test_snapshot_detects_two_node_cycle() -> None:
    snapshot = HierarchySnapshot(
        VERSION,
        [
            node("x", level=1, parent_id="y", children=("y",)),
            node("y", level=1, parent_id="x", children=("x",)),
        ],
    )

    result = snapshot.validate()

    assert not result.is_valid
    assert any("parent cycle detected" in error for error in result.errors)


def test_multiple_roots_are_explicit_warning_or_strict_error() -> None:
    snapshot = HierarchySnapshot(VERSION, [node("a"), node("b")])

    permissive = snapshot.validate()
    strict = snapshot.validate(require_single_root=True)

    assert permissive.is_valid
    assert permissive.root_ids == ("a", "b")
    assert any("multiple roots" in warning for warning in permissive.warnings)
    assert not strict.is_valid
    assert any("multiple roots" in error for error in strict.errors)


def test_snapshot_requires_consistent_child_and_parent_links() -> None:
    snapshot = HierarchySnapshot(
        VERSION,
        [
            node("a", parent_id="parent"),
            node("parent", level=1, children=()),
        ],
    )

    result = snapshot.validate()

    assert any("does not reference child" in error for error in result.errors)


def test_snapshot_detects_multiple_parent_references() -> None:
    snapshot = HierarchySnapshot(
        VERSION,
        [
            node("a", parent_id="left"),
            node("left", level=1, children=("a",)),
            node("right", level=1, children=("a",)),
        ],
    )

    result = snapshot.validate()

    assert any("multiple parents" in error for error in result.errors)


def test_snapshot_rejects_duplicate_node_ids() -> None:
    with pytest.raises(HierarchyValidationError, match="duplicate node_id"):
        HierarchySnapshot(VERSION, [node("a"), node("a")])
