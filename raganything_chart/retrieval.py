"""Stage 3.1/3.2. Import a Simple chart graph and retrieve seed charts."""

import math
import re
from collections import Counter, defaultdict

from .alignment import label_key


def prepare_index(entities, edges, relations):
    """Join evidence through graph IDs. Quarantined assertions stay out of both indexes."""
    nodes = {n["entity_id"]: n for n in entities}
    if len(nodes) != len(entities):
        raise ValueError("duplicate entity ID")
    links = defaultdict(set)
    for edge in edges:
        src, dst = edge["source_id"], edge["target_id"]
        if src not in nodes or dst not in nodes:
            raise ValueError("unknown graph endpoint")
        links[src, edge["predicate"]].add(dst)
    records = {}
    for row in relations:
        obs, chart = row["observation_entity_id"], row["chart_entity_id"]
        node = nodes[obs]
        if (obs in records or node.get("status") != "roles_extracted"
                or node["source"] != row["source"] or node["value"] != row["value"]
                or node["qualifiers"] != row["qualifiers"] or row["source"]["chart_key"] != chart
                or obs not in links[chart, "has_observation"]):
            raise ValueError(f"inconsistent or unresolved observation {obs}")
        expected = {
            "about_subject": {row["subject_id"]}, "measures": {row["metric_id"]},
            "has_answer_category": {row["answer_category_id"]} if row["answer_category_id"] else set(),
            "applies_to_group": {g["entity_id"] for g in row["respondent_groups"]},
        }
        if any(links[obs, key] != ids for key, ids in expected.items()):
            raise ValueError(f"graph roles disagree with observation {obs}")
        topics = sorted(links[chart, "about_topic"])
        ids = sorted(set.union(*expected.values()).union(topics))
        text = " | ".join([nodes[i]["canonical_label"] for i in ids] + [row["source"]["assertion"]])
        records[obs] = dict(row=row, ids=ids, text=text, tokens=sorted(set(words(text))))
    if not records or set(records) != {
        k for k, n in nodes.items() if n.get("status") == "roles_extracted"
    }:
        raise ValueError("expected a complete nonempty Simple graph and matching relations")
    active = {k: n for k, n in nodes.items() if n["kind"] != "observation" or k in records}
    return dict(nodes=active, records=records, edges=[
        e for e in edges if e["source_id"] in active and e["target_id"] in active
    ])


def custom_kg(index):
    """LightRAG maps each custom source_id to the hash of a distinct text chunk."""
    chunks, entities, relationships = [], [], []
    for key, node in index["nodes"].items():
        record = index["records"].get(key)
        description = record["text"] if record else node["canonical_label"]
        paths = sorted({c["image"] for c in node["charts"]})
        source = dict(source_id=key, file_path=" | ".join(paths))
        chunks.append(dict(content=f"{description}\n{node['entity_type']} ID={key}", **source))
        entities.append(dict(entity_name=key, entity_type=node["entity_type"],
                             description=description, **source))
    for edge in index["edges"]:
        src, dst, role = edge["source_id"], edge["target_id"], edge["predicate"]
        evidence = dst if role == "has_observation" else src
        left, right = (index["nodes"][k]["canonical_label"] for k in (src, dst))
        relationships.append(dict(src_id=src, tgt_id=dst, keywords=role, weight=1.0,
                                  description=f"{left} [{role}] {right}", source_id=evidence,
                                  file_path=index["nodes"][evidence]["source"]["image"]))
    return dict(chunks=chunks, entities=entities, relationships=relationships)


def words(text):
    return re.findall(r"[a-z0-9]+(?:-\d+|\+)?|[\u4e00-\u9fff]", label_key(text))


def parse_query(question, nodes, aliases=None):
    """Resolve exact label spans and curated synonyms against this graph's vocabulary."""
    query = " ".join(words(question))
    if not query:
        raise ValueError("empty question")
    spans = defaultdict(list)
    for key, node in nodes.items():
        kind = node["kind"]
        if kind in ("observation", "chart"):
            continue
        label = node["canonical_label"]
        for phrase in [label, *node.get("mentions", []), *(aliases or {}).get(label_key(label), [])]:
            pattern = " ".join(words(phrase))
            if pattern:
                for match in re.finditer(r"(?<!\S)" + re.escape(pattern) + r"(?!\S)", query):
                    spans[kind].append((match.start(), match.end(), key))
    slots = {}
    all_hits = [hit for matches in spans.values() for hit in matches]
    for kind, hits in spans.items():
        ids = sorted({k for a, b, k in hits if not any(
            x <= a and y >= b and (x, y) != (a, b) and kind != "metric"
            for x, y, _ in all_hits
        )})
        if ids:
            slots[kind] = [dict(entity_id=k, label=nodes[k]["canonical_label"]) for k in ids]
    if "metric" not in slots:
        metrics = {nodes[a["entity_id"]].get("scope") for a in slots.get("answer_category", [])}
        if len(metrics) == 1:
            key = metrics.pop()
            if key in nodes and nodes[key]["kind"] == "metric":
                slots["metric"] = [dict(entity_id=key, label=nodes[key]["canonical_label"],
                                        inferred_from="answer_category")]
    slots["time"] = sorted(set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question)))
    return slots


async def vector_hits(lightrag, question, limit):
    hits = await lightrag.entities_vdb.query(question, top_k=limit)
    return [hit["entity_name"] for hit in hits]


def retrieve(index, question, *, aliases=None, vector_ids=(), top_k=5, evidence_k=3):
    """Rank direct matches only. No expansion through neighboring charts."""
    if min(top_k, evidence_k) < 1:
        raise ValueError("top_k and evidence_k must be positive")
    nodes, records = index["nodes"], index["records"]
    slots = parse_query(question, nodes, aliases)
    requested = {x["entity_id"] for k, values in slots.items() if k != "time" for x in values}
    ranks = {k: 1 / (1 + rank / 10) for rank, k in enumerate(vector_ids) if k in nodes}
    stop = "the is of and in to a what how many for among are who did people percentage share which"
    query = set(words(question)) - set(stop.split()) - set(slots["time"])
    terms = {k: set(r["tokens"]) for k, r in records.items()}
    freq = Counter(w for tokens in terms.values() for w in query & tokens)
    weights = {w: math.log((len(records) + 1) / (freq[w] + 1)) + 1 for w in query}
    total_weight = sum(weights[w] for w in sorted(weights)) or 1
    grouped = defaultdict(list)
    for obs, record in records.items():
        row = record["row"]
        chart = row["chart_entity_id"]
        matched = requested.intersection(record["ids"])
        lexical = sum(weights[w] for w in sorted(terms[obs] & query)) / total_weight
        vector = max((ranks.get(k, 0) for k in [obs, chart, *record["ids"]]), default=0)
        periods = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", row["qualifiers"] or ""))
        time_match = bool(periods.intersection(slots["time"]))
        if not matched and not lexical and not vector and not (time_match and not query):
            continue
        if periods and slots["time"] and not time_match:
            continue
        score = 2 * len(matched) + lexical + vector + time_match
        grouped[chart].append(dict(
            score=round(score, 6), matched_ids=sorted(matched), time_match=time_match,
            lexical_score=round(lexical, 6), vector_score=round(vector, 6), **row,
        ))
    seeds = []
    for chart, items in grouped.items():
        items.sort(key=lambda x: (-x["score"], x["observation_entity_id"]))
        seeds.append(dict(chart_id=items[0]["source"]["chart_id"], chart_entity_id=chart,
                          score=items[0]["score"], evidence=items[:evidence_k]))
    seeds.sort(key=lambda x: (-x["score"], x["chart_entity_id"]))
    return dict(question=question, slots=slots, seeds=seeds[:top_k])
