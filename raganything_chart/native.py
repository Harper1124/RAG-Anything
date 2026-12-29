"""Project chart observations into the native LightRAG merge input."""

import re

from .alignment import align_observations, label_key
from .chart_graph import build_simple_graph
from .simple_roles import option_question


async def merge_chart_results(merge, **kwargs):
    """LightRAG replaces document-level inventories on each merge."""
    doc_id = kwargs["doc_id"]
    if not doc_id:
        return await merge(**kwargs)
    inventories = [
        (kwargs["full_entities_storage"], "entity_names"),
        (kwargs["full_relations_storage"], "relation_pairs"),
    ]
    previous = [await storage.get_by_id(doc_id) or {} for storage, _ in inventories]
    result = await merge(**kwargs)
    for (storage, field), before in zip(inventories, previous):
        after = await storage.get_by_id(doc_id) or {}
        if field == "relation_pairs":
            combined = sorted({tuple(pair) for record in (before, after) for pair in record.get(field, [])})
            combined = [list(pair) for pair in combined]
        else:
            combined = sorted(set(before.get(field, [])) | set(after.get(field, [])))
        if combined:
            await storage.upsert({doc_id: {**before, **after, field: combined, "count": len(combined)}})
    return result


async def chart_chunk_results(rag, info, chunk_id, chunk):
    record = info["_chart_record"]
    chart_id = record["chart_id"]
    charts = {chart_id: record}
    context = dict(info.get("_chart_context", {}))
    if record.get("study_population") and not context.get("study_population"):
        context.setdefault("population", record["study_population"])
    if record.get("assertion_mode") and (question := option_question(record)):
        context.setdefault("metric", question)
        context.setdefault("subject_role", "group")
        context.setdefault("answers", {row["slots"]["metric"]: row["slots"]["metric"]
                                       for row in record["observations"]})
    contexts = {chart_id: context}
    observations = [
        dict(row, chart_id=chart_id, slot_mode=record["slot_mode"], image=record["image"])
        for row in record["observations"]
    ]
    if "cache_chart_id" in record:
        # The extraction cache uses filenames. Bind only the graph projection to corpus IDs.
        for row in observations:
            source = row["slots"]["source"]
            if source["chart_id"] != record["cache_chart_id"]:
                raise ValueError(f"Wrong frozen observation source for {chart_id}")
            row["slots"] = dict(row["slots"], source=dict(
                source, chart_id=chart_id, doc_id=record["doc_id"], page_idx=record["page"],
            ))
    aligned = align_observations(observations, namespace="raganything-chart",
                                 charts=charts, contexts=contexts)
    nodes, edges = build_simple_graph(aligned, namespace="raganything-chart",
                                      charts=charts, contexts=contexts)
    ids = {n["entity_id"]: info["entity_name"] if n["kind"] == "chart"
           else n["entity_id"] for n in nodes}
    labels = {n["entity_id"]: n["canonical_label"] for n in nodes}
    source = dict(source_id=chunk_id, file_path=chunk["file_path"])
    maybe_nodes = {}
    for node in nodes:
        key = ids[node["entity_id"]]
        description = node["canonical_label"]
        entity_type = node["entity_type"]
        if node["kind"] == "chart":
            description = info["summary"]
            entity_type = info["entity_type"]
        elif node["kind"] == "observation":
            original = node["source"]
            description = f"Observation {original['obs_id']}: {original['assertion']}"
            if node["status"] == "unresolved":
                description += " (roles unresolved)"
        maybe_nodes[key] = [dict(entity_id=key, entity_type=entity_type,
                                 description=description, **source)]
    maybe_edges = {}
    for edge in edges:
        src, dst = ids[edge["source_id"]], ids[edge["target_id"]]
        predicate = edge["predicate"]
        maybe_edges[src, dst] = [dict(
            src_id=src, tgt_id=dst, keywords=predicate, weight=1.0,
            description=f"{labels[edge['source_id']]} {predicate} {labels[edge['target_id']]}",
            **source,
        )]

    # Only bridge source-backed names from this document's native text graph.
    # Keep the two entities distinct, since name agreement does not fix a survey denominator.
    doc_id = chunk["full_doc_id"]
    document_entities = await rag.full_entities.get_by_id(doc_id) or {}
    entity_names = document_entities.get("entity_names", [])
    if not entity_names:
        return maybe_nodes, maybe_edges
    text_nodes = await rag.chunk_entity_relation_graph.get_nodes_batch(entity_names)
    for name, text_node in text_nodes.items():
        key = label_key(name)
        if len(key.split()) < 2:
            continue
        text_type = text_node.get("entity_type", "").casefold().replace(" ", "_")
        targets = [
            n for n in nodes if label_key(n["canonical_label"]) == key
            and n["kind"] in {"subject", "respondent_group"}
            and "chart_local" not in n.get("methods", [])
            and (
                n["entity_type"] == "Population"
                and text_type in {"group", "person_group", "people", "population"}
                or n["entity_type"].casefold() == text_type == "person"
            )
        ]
        if len(targets) != 1:
            continue
        target = targets[0]["entity_id"]
        if name == target:
            continue
        text_sources = (text_node.get("source_id") or "").split("<SEP>")
        for text_chunk_id in sorted(set(text_sources) - {"", chunk_id}):
            text_chunk = await rag.text_chunks.get_by_id(text_chunk_id)
            if (not text_chunk or text_chunk.get("full_doc_id") != doc_id
                    or text_chunk.get("is_multimodal")
                    or not re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)",
                                     label_key(text_chunk["content"]))):
                continue
            edge = dict(
                src_id=name, tgt_id=target, keywords="chart_text_related_entity", weight=1.0,
                description=f"Text mentions {name}, a group or person also described by the chart.",
                source_id=text_chunk_id, file_path=text_chunk["file_path"],
            )
            maybe_edges.setdefault((name, target), []).append(edge)
    return maybe_nodes, maybe_edges
