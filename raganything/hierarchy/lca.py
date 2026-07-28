"""Lowest-common-ancestor and minimal connecting-subtree algorithms."""

from collections import defaultdict
from typing import Iterable

from .exceptions import HierarchyCycleError
from .models import EntitySeed, LCARetrievalResult, stable_unique
from .snapshot import HierarchySnapshot


def ancestor_chain(
    snapshot: HierarchySnapshot, node_id: str, *, max_depth: int | None = None
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``node -> root`` IDs and non-fatal structural warnings."""

    if max_depth is not None and max_depth <= 0:
        raise ValueError("max_depth must be positive or None")

    chain: list[str] = []
    warnings: list[str] = []
    positions: dict[str, int] = {}
    current_id: str | None = node_id

    while current_id is not None:
        if current_id in positions:
            cycle = chain[positions[current_id] :] + [current_id]
            raise HierarchyCycleError("parent cycle detected: " + " -> ".join(cycle))
        node = snapshot.get_node(current_id)
        if node is None:
            warnings.append(f"missing hierarchy node {current_id!r}")
            break
        positions[current_id] = len(chain)
        chain.append(current_id)
        if (
            max_depth is not None
            and len(chain) >= max_depth
            and node.parent_id is not None
        ):
            warnings.append(
                f"ancestor traversal for {node_id!r} reached max_depth={max_depth}"
            )
            break
        current_id = node.parent_id

    return tuple(chain), tuple(warnings)


def lowest_common_ancestor(
    snapshot: HierarchySnapshot, first_node_id: str, second_node_id: str
) -> str | None:
    """Find the closest common parent for two nodes in a strict parent tree."""

    first_chain, _ = ancestor_chain(snapshot, first_node_id)
    second_chain, _ = ancestor_chain(snapshot, second_node_id)
    second_depth = {node_id: depth for depth, node_id in enumerate(second_chain)}
    candidates = (
        (first_depth + second_depth[node_id], first_depth, node_id)
        for first_depth, node_id in enumerate(first_chain)
        if node_id in second_depth
    )
    best = min(candidates, default=None)
    return None if best is None else best[2]


def retrieve_minimal_subtree(
    snapshot: HierarchySnapshot,
    query: str,
    seeds: Iterable[EntitySeed],
    *,
    max_path_nodes: int = 30,
    max_depth: int | None = None,
) -> LCARetrievalResult:
    """Connect valid entity seeds through their parent paths.

    Seeds are de-duplicated and ranked deterministically. If the node budget
    cannot fit another complete seed path, that seed is omitted rather than
    returning a disconnected partial path.
    """

    if max_path_nodes <= 0:
        raise ValueError("max_path_nodes must be positive")

    ranked_seeds = _normalize_seeds(seeds)
    warnings: list[str] = []
    valid: list[tuple[EntitySeed, tuple[str, ...]]] = []
    for seed in ranked_seeds:
        if snapshot.get_node(seed.entity_id) is None:
            warnings.append(
                f"seed {seed.entity_id!r} is absent from hierarchy snapshot"
            )
            continue
        chain, chain_warnings = ancestor_chain(
            snapshot, seed.entity_id, max_depth=max_depth
        )
        warnings.extend(chain_warnings)
        valid.append((seed, chain))

    selected: list[tuple[EntitySeed, tuple[str, ...]]] = []
    selected_nodes: set[str] = set()
    for seed, chain in valid:
        candidate = selected + [(seed, chain)]
        candidate_chains = _minimal_chains(tuple(item[1] for item in candidate))
        candidate_nodes = {node_id for path in candidate_chains for node_id in path}
        if len(candidate_nodes) <= max_path_nodes:
            selected = candidate
            selected_nodes = candidate_nodes
        else:
            warnings.append(
                f"seed {seed.entity_id!r} omitted because "
                f"max_path_nodes={max_path_nodes} would be exceeded"
            )

    selected_seeds = tuple(item[0] for item in selected)
    chains = _minimal_chains(tuple(item[1] for item in selected))
    coverage: dict[str, set[str]] = defaultdict(set)
    for (seed, _), chain in zip(selected, chains):
        for node_id in chain:
            coverage[node_id].add(seed.entity_id)

    local_lcas = _local_lcas(snapshot, coverage, len(selected))
    if len(selected) > 1 and not any(
        len(seed_ids) == len(selected) for seed_ids in coverage.values()
    ):
        warnings.append("selected seeds belong to disconnected hierarchy roots")

    ordered_nodes = _order_nodes(snapshot, selected_nodes)
    parent_edges = tuple(
        sorted(
            (node_id, snapshot.nodes[node_id].parent_id)
            for node_id in selected_nodes
            if snapshot.nodes[node_id].parent_id in selected_nodes
        )
    )
    chunk_ids = stable_unique(
        chunk_id
        for seed in selected_seeds
        for chunk_id in seed.source_chunk_ids
    )

    return LCARetrievalResult(
        query=query,
        hierarchy_version=snapshot.hierarchy_version,
        seeds=selected_seeds,
        local_lca_ids=local_lcas,
        node_ids=ordered_nodes,
        parent_edges=parent_edges,
        relation_ids=(),
        chunk_ids=chunk_ids,
        warnings=tuple(sorted(set(warnings))),
    )


def _normalize_seeds(seeds: Iterable[EntitySeed]) -> tuple[EntitySeed, ...]:
    best_by_id: dict[str, EntitySeed] = {}
    for seed in seeds:
        previous = best_by_id.get(seed.entity_id)
        if previous is None or (seed.score, seed.entity_name) > (
            previous.score,
            previous.entity_name,
        ):
            best_by_id[seed.entity_id] = seed
    return tuple(
        sorted(best_by_id.values(), key=lambda seed: (-seed.score, seed.entity_id))
    )


def _minimal_chains(
    chains: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], ...]:
    if not chains:
        return ()
    if len(chains) == 1:
        return (chains[0][:1],)

    common_ids = set(chains[0]).intersection(*(set(chain) for chain in chains[1:]))
    if not common_ids:
        return chains

    depths = [
        {node_id: depth for depth, node_id in enumerate(chain)}
        for chain in chains
    ]
    connector = min(
        common_ids,
        key=lambda node_id: (
            sum(depth[node_id] for depth in depths),
            max(depth[node_id] for depth in depths),
            node_id,
        ),
    )
    return tuple(
        chain[: chain.index(connector) + 1]
        for chain in chains
    )


def _local_lcas(
    snapshot: HierarchySnapshot,
    coverage: dict[str, set[str]],
    seed_count: int,
) -> tuple[str, ...]:
    if seed_count == 0:
        return ()
    if seed_count == 1:
        candidates = [node_id for node_id, seeds in coverage.items() if len(seeds) == 1]
        return (
            min(
                candidates,
                key=lambda node_id: (snapshot.nodes[node_id].level, node_id),
            ),
        )

    all_seed_candidates = [
        node_id for node_id, seed_ids in coverage.items() if len(seed_ids) == seed_count
    ]
    if all_seed_candidates:
        global_lca = min(
            all_seed_candidates,
            key=lambda node_id: (snapshot.nodes[node_id].level, node_id),
        )
        if snapshot.nodes[global_lca].node_type != "synthetic_root":
            return (global_lca,)

    candidates = {
        node_id
        for node_id, seed_ids in coverage.items()
        if len(seed_ids) >= 2
        and snapshot.nodes[node_id].node_type != "synthetic_root"
    }
    deepest: list[str] = []
    for candidate in sorted(candidates):
        is_ancestor_of_lower_candidate = any(
            other != candidate and candidate in _parents_of(snapshot, other)
            for other in candidates
        )
        if not is_ancestor_of_lower_candidate:
            deepest.append(candidate)
    return tuple(deepest)


def _parents_of(snapshot: HierarchySnapshot, node_id: str) -> set[str]:
    chain, _ = ancestor_chain(snapshot, node_id)
    return set(chain[1:])


def _order_nodes(
    snapshot: HierarchySnapshot, node_ids: set[str]
) -> tuple[str, ...]:
    return tuple(
        sorted(
            node_ids,
            key=lambda node_id: (snapshot.nodes[node_id].level, node_id),
        )
    )
