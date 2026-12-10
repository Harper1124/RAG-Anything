"""Shared-entity chart expansion and query-aware evidence reranking."""

import math
import re
from collections import defaultdict

from .retrieval import retrieve

BRIDGE_WEIGHTS = {
    "answer_category": 0.85, "respondent_group": 0.85, "metric": 0.75,
    "subject": 0.55, "topic": 0.30,
}


def expand(index, initial, *, aliases=None, top_k=3, evidence_k=3, anchor_k=1, seed_k=None):
    """Follow one shared-entity bridge from seed evidence to another observation."""
    if seed_k is None:
        seed_k = top_k
    if min(top_k, evidence_k, anchor_k, seed_k) < 1:
        raise ValueError("retrieval budgets must be positive")
    nodes, records = index["nodes"], index["records"]
    seeds = initial["seeds"][:seed_k]
    query_years = set(initial["slots"]["time"])
    requested = {hit["entity_id"] for kind, hits in initial["slots"].items()
                 if kind != "time" for hit in hits}
    if not seeds:
        return dict(**initial, ranked=[], expanded_candidates=[])
    by_entity = defaultdict(list)
    chart_counts = defaultdict(set)
    seed_charts = set()
    seed_scores = {}
    for seed in seeds:
        chart = seed["chart_entity_id"]
        if nodes.get(chart, {}).get("source", {}).get("chart_id") != seed["chart_id"]:
            raise ValueError("seed and graph chart IDs disagree")
        seed_charts.add(chart)
        for evidence in seed["evidence"]:
            obs = evidence["observation_entity_id"]
            source_keys = ("chart_key", "chart_id", "obs_id", "assertion", "image_sha256")
            if obs not in records or any(
                records[obs]["row"]["source"].get(key) != evidence["source"].get(key)
                for key in source_keys
            ):
                raise ValueError(f"seed and graph observation disagree: {obs}")
            seed_scores[obs] = evidence
    for obs, record in records.items():
        for key in record["ids"]:
            by_entity[key].append(obs)
            chart_counts[key].add(record["row"]["chart_entity_id"])
    chart_total = len({r["row"]["chart_entity_id"] for r in records.values()})
    direct = retrieve(index, initial["question"], aliases=aliases, top_k=chart_total,
                      evidence_k=len(records))
    direct_scores = {e["observation_entity_id"]: e for chart in direct["seeds"]
                     for e in chart["evidence"]}
    paths = defaultdict(list)
    for seed in seeds[:anchor_k]:
        for evidence in seed["evidence"][:evidence_k]:
            origin = evidence["observation_entity_id"]
            for key in records[origin]["ids"]:
                kind = nodes[key]["kind"]
                count = len(chart_counts[key])
                if kind not in BRIDGE_WEIGHTS or count < 2:
                    continue
                weight = BRIDGE_WEIGHTS[kind] * math.log1p(chart_total / count)
                if key in requested:
                    weight *= 1.5
                for obs in by_entity[key]:
                    row = records[obs]["row"]
                    if row["chart_entity_id"] == seed["chart_entity_id"]:
                        continue
                    # Broad links need independent query evidence or an explicit mention.
                    if kind in {"subject", "topic"} and key not in requested and obs not in direct_scores:
                        continue
                    paths[obs].append(dict(
                        seed_chart_id=seed["chart_id"], seed_observation_id=origin,
                        target_chart_id=row["source"]["chart_id"], target_observation_id=obs,
                        entity_id=key, kind=kind, label=nodes[key]["canonical_label"],
                        weight=round(weight, 6),
                    ))

    candidates = defaultdict(list)
    for obs in sorted(set(seed_scores) | paths.keys()):
        row = records[obs]["row"]
        periods = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", row["qualifiers"] or ""))
        if periods and query_years and not periods.intersection(query_years):
            continue
        direct_score = seed_scores.get(obs, direct_scores.get(obs, {})).get("score", 0)
        bridge_score = max((p["weight"] for p in paths[obs]), default=0)
        matches = requested.intersection(records[obs]["ids"])
        candidates[row["chart_entity_id"]].append(dict(
            **row, matched_ids=sorted(matches), matched_years=sorted(periods & query_years),
            direct_score=direct_score, bridge_score=bridge_score,
            score=round(direct_score + bridge_score, 6),
            expansion_paths=sorted(paths[obs], key=lambda p: -p["weight"]),
        ))
    for evidence in candidates.values():
        evidence.sort(key=lambda e: (-e["score"], e["observation_entity_id"]))
    expanded_candidates = sorted(nodes[k]["source"]["chart_id"] for k in candidates.keys() - seed_charts)
    ranked = []
    covered, covered_years = set(), set()
    while candidates and len(ranked) < top_k:
        def rank(key):
            first = candidates[key][0]
            gain = (0.5 * len(set(first["matched_ids"]) - covered)
                    + 0.5 * len(set(first["matched_years"]) - covered_years))
            return first["score"] + gain

        primary = seeds[0]["chart_entity_id"]
        chart = primary if not ranked and primary in candidates else min(
            candidates, key=lambda key: (-rank(key), key)
        )
        score = rank(chart)
        evidence = candidates.pop(chart)[:evidence_k]
        covered.update(evidence[0]["matched_ids"])
        covered_years.update(evidence[0]["matched_years"])
        ranked.append(dict(
            chart_id=nodes[chart]["source"]["chart_id"], chart_entity_id=chart,
            score=round(score, 6), origin="seed" if chart in seed_charts else "expanded",
            evidence=evidence,
        ))
    return dict(**initial, ranked=ranked, expanded_candidates=expanded_candidates)
