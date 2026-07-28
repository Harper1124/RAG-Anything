"""Pure in-memory hierarchy snapshot and structural validation."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from .exceptions import HierarchyValidationError
from .models import HierarchyNode, HierarchyRelation


@dataclass(frozen=True)
class HierarchyValidationResult:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    root_ids: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not self.errors


class HierarchySnapshot:
    """An immutable lookup view over one hierarchy version."""

    def __init__(
        self,
        hierarchy_version: str,
        nodes: Mapping[str, HierarchyNode] | Iterable[HierarchyNode],
        relations: Mapping[str, HierarchyRelation]
        | Iterable[HierarchyRelation] = (),
    ) -> None:
        version = hierarchy_version.strip()
        if not version:
            raise ValueError("hierarchy_version must not be empty")
        node_map = dict(nodes) if isinstance(nodes, Mapping) else _index_nodes(nodes)
        relation_map = (
            dict(relations)
            if isinstance(relations, Mapping)
            else _index_relations(relations)
        )
        self.hierarchy_version = version
        self.nodes = MappingProxyType(node_map)
        self.relations = MappingProxyType(relation_map)

    def get_node(self, node_id: str) -> HierarchyNode | None:
        return self.nodes.get(node_id)

    @property
    def root_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                node.node_id
                for node in self.nodes.values()
                if node.parent_id is None
            )
        )

    def validate(
        self, *, require_single_root: bool = False
    ) -> HierarchyValidationResult:
        errors: set[str] = set()
        warnings: set[str] = set()
        parents_from_children: dict[str, set[str]] = {}

        for key, node in self.nodes.items():
            if key != node.node_id:
                errors.add(
                    f"node mapping key {key!r} does not match "
                    f"node_id {node.node_id!r}"
                )
            if node.hierarchy_version != self.hierarchy_version:
                errors.add(
                    f"node {node.node_id!r} belongs to a different hierarchy version"
                )

            if node.parent_id is not None:
                parent = self.nodes.get(node.parent_id)
                if parent is None:
                    errors.add(
                        f"node {node.node_id!r} references missing parent "
                        f"{node.parent_id!r}"
                    )
                else:
                    if node.node_id not in parent.child_ids:
                        errors.add(
                            f"parent {parent.node_id!r} does not reference child "
                            f"{node.node_id!r}"
                        )
                    if parent.level <= node.level:
                        errors.add(
                            f"parent {parent.node_id!r} level must exceed child "
                            f"{node.node_id!r} level"
                        )

            for child_id in node.child_ids:
                child = self.nodes.get(child_id)
                if child is None:
                    errors.add(
                        f"node {node.node_id!r} references missing child {child_id!r}"
                    )
                    continue
                parents_from_children.setdefault(child_id, set()).add(node.node_id)
                if child.parent_id != node.node_id:
                    errors.add(
                        f"child {child_id!r} does not reference parent {node.node_id!r}"
                    )
                if node.level <= child.level:
                    errors.add(
                        f"parent {node.node_id!r} level must exceed child "
                        f"{child_id!r} level"
                    )

        for child_id, parent_ids in parents_from_children.items():
            if len(parent_ids) > 1:
                errors.add(
                    f"node {child_id!r} is referenced by multiple parents: "
                    + ", ".join(sorted(parent_ids))
                )

        for relation_id, relation in self.relations.items():
            if relation_id != relation.relation_id:
                errors.add(
                    f"relation mapping key {relation_id!r} does not match relation_id"
                )
            if relation.hierarchy_version != self.hierarchy_version:
                errors.add(
                    f"relation {relation.relation_id!r} belongs to a different "
                    "hierarchy version"
                )
            for endpoint in (relation.source_node_id, relation.target_node_id):
                if endpoint not in self.nodes:
                    errors.add(
                        f"relation {relation.relation_id!r} references missing "
                        f"node {endpoint!r}"
                    )

        errors.update(self._cycle_errors())
        roots = self.root_ids
        if self.nodes and not roots:
            errors.add("hierarchy has no root")
        elif len(roots) > 1:
            message = "hierarchy has multiple roots: " + ", ".join(roots)
            if require_single_root:
                errors.add(message)
            else:
                warnings.add(message)

        return HierarchyValidationResult(
            errors=tuple(sorted(errors)),
            warnings=tuple(sorted(warnings)),
            root_ids=roots,
        )

    def _cycle_errors(self) -> set[str]:
        errors: set[str] = set()
        complete: set[str] = set()
        for start_id in sorted(self.nodes):
            if start_id in complete:
                continue
            path: list[str] = []
            positions: dict[str, int] = {}
            current_id: str | None = start_id
            while current_id is not None and current_id in self.nodes:
                if current_id in positions:
                    cycle = path[positions[current_id] :] + [current_id]
                    errors.add("parent cycle detected: " + " -> ".join(cycle))
                    break
                if current_id in complete:
                    break
                positions[current_id] = len(path)
                path.append(current_id)
                current_id = self.nodes[current_id].parent_id
            complete.update(path)
        return errors


def _index_nodes(nodes: Iterable[HierarchyNode]) -> dict[str, HierarchyNode]:
    indexed: dict[str, HierarchyNode] = {}
    for node in nodes:
        if node.node_id in indexed:
            raise HierarchyValidationError(f"duplicate node_id {node.node_id!r}")
        indexed[node.node_id] = node
    return indexed


def _index_relations(
    relations: Iterable[HierarchyRelation],
) -> dict[str, HierarchyRelation]:
    indexed: dict[str, HierarchyRelation] = {}
    for relation in relations:
        if relation.relation_id in indexed:
            raise HierarchyValidationError(
                f"duplicate relation_id {relation.relation_id!r}"
            )
        indexed[relation.relation_id] = relation
    return indexed
