"""P0 tests for LCA and deterministic minimal connecting subtrees."""

import pytest

from raganything.hierarchy import (
    EntitySeed,
    HierarchyCycleError,
    HierarchyNode,
    HierarchySnapshot,
    ancestor_chain,
    lowest_common_ancestor,
    retrieve_minimal_subtree,
)


VERSION = "test-v1"


def node(
    node_id: str,
    *,
    level: int,
    parent_id: str | None,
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
        source_entity_ids=tuple(sorted(children or (node_id,))),
        source_chunk_ids=(f"chunk-{node_id}",),
        source_doc_ids=("doc",),
        node_type=node_type or ("base" if level == 0 else "aggregate"),
        hierarchy_version=VERSION,
    )


@pytest.fixture
def tree() -> HierarchySnapshot:
    #             root (synthetic)
    #              /             \
    #            ab               cd
    #           /  \             /  \
    #          a    b           c    d
    return HierarchySnapshot(
        VERSION,
        [
            node("a", level=0, parent_id="ab"),
            node("b", level=0, parent_id="ab"),
            node("c", level=0, parent_id="cd"),
            node("d", level=0, parent_id="cd"),
            node("ab", level=1, parent_id="root", children=("a", "b")),
            node("cd", level=1, parent_id="root", children=("c", "d")),
            node(
                "root",
                level=2,
                parent_id=None,
                children=("ab", "cd"),
                node_type="synthetic_root",
            ),
        ],
    )


def seed(entity_id: str, score: float = 1.0) -> EntitySeed:
    return EntitySeed(
        entity_id=entity_id,
        entity_name=entity_id.upper(),
        score=score,
        source_chunk_ids=(f"chunk-{entity_id}",),
    )


def test_snapshot_fixture_is_valid(tree: HierarchySnapshot) -> None:
    assert tree.validate(require_single_root=True).is_valid


def test_ancestor_chain_and_two_node_lca(tree: HierarchySnapshot) -> None:
    chain, warnings = ancestor_chain(tree, "a")

    assert chain == ("a", "ab", "root")
    assert warnings == ()
    assert lowest_common_ancestor(tree, "a", "b") == "ab"
    assert lowest_common_ancestor(tree, "a", "c") == "root"
    assert lowest_common_ancestor(tree, "a", "ab") == "ab"
    assert lowest_common_ancestor(tree, "a", "a") == "a"


def test_nodes_in_different_roots_have_no_lca() -> None:
    forest = HierarchySnapshot(
        VERSION,
        [
            node("a", level=0, parent_id=None),
            node("b", level=0, parent_id=None),
        ],
    )

    assert lowest_common_ancestor(forest, "a", "b") is None


def test_multi_seed_subtree_uses_local_lcas_below_synthetic_root(
    tree: HierarchySnapshot,
) -> None:
    result = retrieve_minimal_subtree(
        tree,
        "compare",
        [seed("a", 0.8), seed("b", 0.9), seed("c", 0.7), seed("d", 0.6)],
    )

    assert result.local_lca_ids == ("ab", "cd")
    assert result.node_ids == ("a", "b", "c", "d", "ab", "cd", "root")
    assert result.parent_edges == (
        ("a", "ab"),
        ("ab", "root"),
        ("b", "ab"),
        ("c", "cd"),
        ("cd", "root"),
        ("d", "cd"),
    )
    assert result.chunk_ids == ("chunk-a", "chunk-b", "chunk-c", "chunk-d")


def test_sibling_subtree_stops_at_lowest_common_ancestor(
    tree: HierarchySnapshot,
) -> None:
    result = retrieve_minimal_subtree(tree, "q", [seed("a"), seed("b")])

    assert result.local_lca_ids == ("ab",)
    assert result.node_ids == ("a", "b", "ab")
    assert "root" not in result.node_ids


def test_seed_input_order_does_not_change_result(tree: HierarchySnapshot) -> None:
    forward = retrieve_minimal_subtree(
        tree, "q", [seed("a", 0.8), seed("b", 0.9), seed("c", 0.7)]
    )
    reversed_input = retrieve_minimal_subtree(
        tree, "q", [seed("c", 0.7), seed("b", 0.9), seed("a", 0.8)]
    )

    assert forward == reversed_input


def test_duplicate_seed_keeps_highest_score(tree: HierarchySnapshot) -> None:
    result = retrieve_minimal_subtree(
        tree, "q", [seed("a", 0.1), seed("a", 0.9), seed("b", 0.8)]
    )

    assert [(item.entity_id, item.score) for item in result.seeds] == [
        ("a", 0.9),
        ("b", 0.8),
    ]


def test_missing_seed_is_warning_not_failure(tree: HierarchySnapshot) -> None:
    result = retrieve_minimal_subtree(tree, "q", [seed("missing"), seed("a")])

    assert tuple(item.entity_id for item in result.seeds) == ("a",)
    assert any("absent" in warning for warning in result.warnings)


def test_orphan_parent_is_reported_as_warning() -> None:
    snapshot = HierarchySnapshot(
        VERSION, [node("a", level=0, parent_id="missing-parent")]
    )

    result = retrieve_minimal_subtree(snapshot, "q", [seed("a")])

    assert result.node_ids == ("a",)
    assert any("missing hierarchy node" in warning for warning in result.warnings)


def test_cycle_stops_retrieval() -> None:
    snapshot = HierarchySnapshot(
        VERSION,
        [
            node("x", level=1, parent_id="y", children=("y",)),
            node("y", level=1, parent_id="x", children=("x",)),
        ],
    )

    with pytest.raises(HierarchyCycleError, match="parent cycle detected"):
        ancestor_chain(snapshot, "x")


def test_node_budget_prefers_high_score_complete_path(tree: HierarchySnapshot) -> None:
    result = retrieve_minimal_subtree(
        tree,
        "q",
        [seed("a", 0.9), seed("c", 0.8)],
        max_path_nodes=3,
    )

    assert tuple(item.entity_id for item in result.seeds) == ("a",)
    assert result.node_ids == ("a",)
    assert any("omitted" in warning for warning in result.warnings)
