"""Build native LightRAG paragraph evidence and fuse it with chart entities."""
import hashlib
import json
import math
import os
from collections import defaultdict

from raganything_chart.retrieval import custom_kg, words
from raganything_chart.subquestions import split_question
from reproduce.chart_pipeline import dump, write


def align(index, aliases, nodes, chunk_map):
    labels = defaultdict(set)
    metric_labels = {}
    for key, node in index["nodes"].items():
        if node["kind"] not in {"subject", "respondent_group", "metric", "topic"}:
            continue
        label = node["canonical_label"]
        if node["kind"] == "metric":
            metric_labels[key] = " ".join(words(label))
        for name in [label, *node.get("mentions", []), *aliases.get(label.casefold(), [])]:
            signature = tuple(words(name))
            if len(signature) >= 2:
                labels[signature].add(key)
    links = []
    for node in sorted(nodes, key=lambda item: item["id"]):
        signature = tuple(words(node["id"]))
        exact = labels.get(signature, set())
        keys = {key: "aligned_chart_entity" for key in exact} if len(exact) == 1 else {}
        if not exact and signature and node.get("entity_type", "").casefold() == "person":
            name = " " + " ".join(signature) + " "
            keys = {key: "metric_mentions_person" for key, label in metric_labels.items()
                    if name in " " + label + " " and (len(signature) >= 2 or
                        node["id"].casefold() in {a.casefold() for a in aliases.get(
                            index["nodes"][key]["canonical_label"].casefold(), [])})}
        # Narrower populations connect to their scoped chart group without merging them.
        scoped = {"republicans": "republicans and republican leaners",
                  "democrats": "democrats and democratic leaners",
                  "jewish israelis": "jews"}
        group = scoped.get(node["id"].casefold())
        if group and node.get("entity_type", "").casefold() in {"group", "person_group"}:
            keys.update({key: "related_respondent_group" for key, item in index["nodes"].items()
                         if item["kind"] == "respondent_group" and item["canonical_label"].casefold() == group})
        for chunk in sorted(set(node.get("source_id", "").split("<SEP>"))):
            if chunk in chunk_map:
                for key, relation in sorted(keys.items()):
                    links.append(dict(chart_entity_id=key, text_entity=node["id"], relation=relation,
                                      paragraph_id=chunk_map[chunk], text_chunk_id=chunk))
    return links


def bridge_kg(links, corpus):
    chunks, entities, edges = {}, {}, {}
    for link in links:
        pid, name, chart_key = (link[k] for k in ("paragraph_id", "text_entity", "chart_entity_id"))
        node = f"chart-mrag:paragraph:{pid}"
        source = dict(source_id=node, file_path=pid)
        chunks[pid] = dict(content=f"Paragraph evidence {pid}\n{corpus[pid]['text']}", **source)
        entities[pid] = dict(entity_name=node, entity_type="PARAGRAPH", description=f"Original paragraph {pid}",
                             **source)
        edges[node, name] = dict(src_id=node, tgt_id=name, keywords="paragraph_evidence", weight=1,
                                 description=f"Extracted entity in {pid}", **source)
        edges[name, chart_key] = dict(src_id=name, tgt_id=chart_key, keywords=link["relation"],
                                      weight=1, description="Cross-modal entity link", **source)
    return dict(chunks=list(chunks.values()), entities=list(entities.values()), relationships=list(edges.values()))


async def build_or_open(rag, path, index, corpus, aliases):
    graph = rag.chunk_entity_relation_graph
    manifest = path / "fusion.json"
    if manifest.exists():
        if not await graph.has_node(next(iter(index["records"]))):
            raise ValueError(f"missing chart graph in {path}")
        return json.loads(manifest.read_text(encoding="utf-8"))
    ids = list(corpus)
    await rag.ainsert([corpus[pid]["text"] for pid in ids], ids=ids, file_paths=ids)
    chunk_map = {}
    for pid in ids:
        status = await rag.doc_status.get_by_id(pid)
        if not status or status["status"] != "processed":
            raise RuntimeError(f"LightRAG text extraction incomplete for {pid}")
        for chunk in status.get("chunks_list") or []:
            chunk_map[chunk] = pid
    if set(chunk_map.values()) != set(ids):
        raise RuntimeError("Missing native LightRAG chunks for one or more paragraphs")
    text_nodes = [n for n in await graph.get_all_nodes() if n["id"] not in index["nodes"]
                  and not n["id"].startswith("chart-mrag:paragraph:")]
    links = align(index, aliases, text_nodes, chunk_map)
    chart_graph, joined = custom_kg(index), bridge_kg(links, corpus)
    await rag.ainsert_custom_kg({key: chart_graph[key] + joined[key] for key in chart_graph})
    aligned = {link["text_entity"] for link in links}
    neighbors = defaultdict(list)
    for edge in await graph.get_all_edges():
        for start, end in ((edge["source"], edge["target"]), (edge["target"], edge["source"])):
            if start not in aligned or end in index["nodes"] or end.startswith("chart-mrag:paragraph:"):
                continue
            for chunk in sorted(set(edge.get("source_id", "").split("<SEP>"))):
                if chunk in chunk_map:
                    neighbors[start].append(dict(neighbor_entity=end, paragraph_id=chunk_map[chunk],
                                                 text_chunk_id=chunk, text_relation=edge.get("keywords")))
    result = dict(native_chunks=chunk_map, links=links, text_entities=len(text_nodes), neighbors=neighbors)
    write(manifest, dump(result) + "\n")
    return result


def fuse(context, lexical, vector_lists, index, manifest, corpus, limit):
    lexical_rank = {p["id"]: i for i, p in enumerate(lexical, 1)}
    vector_rank = {}
    for hits in vector_lists:
        for i, pid in enumerate(dict.fromkeys(hits), 1):
            vector_rank[pid] = min(i, vector_rank.get(pid, i))
    by_entity, paths = defaultdict(list), defaultdict(list)
    for link in manifest["links"]:
        by_entity[link["chart_entity_id"]].append(link)
    for rank, candidate in enumerate(context["ranked"][:2], 1):
        for evidence in candidate["evidence"]:
            obs = evidence["observation_entity_id"]
            source = evidence["source"]
            for entity in index["records"][obs]["ids"]:
                matched = by_entity[entity]
                degree = len({link["paragraph_id"] for link in matched})
                for link in matched:
                    direct = dict(
                        link, chart_id=source["chart_id"], obs_id=source["obs_id"],
                        assertion=source["assertion"], image_sha256=source.get("image_sha256"),
                        weight=round(0.25 / (rank * math.sqrt(degree)), 6),
                    )
                    paths[link["paragraph_id"]].append(direct)
                    for neighbor in manifest["neighbors"].get(link["text_entity"], []):
                        if neighbor["paragraph_id"] != link["paragraph_id"]:
                            paths[neighbor["paragraph_id"]].append(dict(
                                direct, **{**neighbor, "weight": round(direct["weight"] / 2, 6),
                                           "bridge_paragraph_id": link["paragraph_id"]},
                            ))
    result = []
    for pid in sorted(lexical_rank.keys() | vector_rank.keys() | paths.keys()):
        links = sorted(paths[pid], key=lambda p: (-p["weight"], p["obs_id"], p["chart_entity_id"]))
        score = sum(1 / (4 + ranks[pid]) for ranks in (lexical_rank, vector_rank) if pid in ranks)
        score += max((p["weight"] for p in links), default=0)
        result.append(dict(id=pid, text=corpus[pid]["text"], score=round(score, 6),
                           lexical_rank=lexical_rank.get(pid), vector_rank=vector_rank.get(pid),
                           graph_paths=links[:5]))
    return sorted(result, key=lambda p: (-p["score"], p["id"]))[:limit]


async def graph_paragraphs(args, contexts, index, aliases, corpus, lexical):
    from reproduce.query_mmlongbench_doc import build_rag, EMBEDDING_DIM, EMBEDDING_MODEL, LLM_MODEL

    host, key = os.environ["LLM_BINDING_HOST"], os.environ["LLM_BINDING_API_KEY"]
    emb_host = os.getenv("EMBEDDING_BINDING_HOST") or host
    emb_key = os.getenv("EMBEDDING_BINDING_API_KEY") or key
    signature = hashlib.sha256(dump([4, index, corpus, aliases, LLM_MODEL, host, EMBEDDING_MODEL,
                                    EMBEDDING_DIM, emb_host]).encode()).hexdigest()
    path = args.out / "fused_lightrag" / signature
    path.mkdir(parents=True, exist_ok=True)
    rag = await build_rag(path, "mineru", key, host, emb_key, emb_host)
    try:
        manifest = await build_or_open(rag.lightrag, path, index, corpus, aliases)
        native = manifest["native_chunks"]
        for row in contexts:
            question, hits = row["question"], []
            for clause in dict.fromkeys([question, *split_question(question)]):
                candidates = await rag.lightrag.chunks_vdb.query(
                    clause, top_k=len(index["nodes"]) + len(native) + len(corpus))
                hits.append([native[h["id"]] for h in candidates if h["id"] in native])
            row["paragraphs"] = fuse(row, lexical(question, corpus, len(corpus)), hits,
                                     index, manifest, corpus, args.text_k)
    finally:
        await rag.finalize_storages()
    return dict(signature=signature, native_chunks=len(native), text_entities=manifest["text_entities"],
                links=len(manifest["links"]), linked_paragraphs=len({p["paragraph_id"] for p in manifest["links"]}))
