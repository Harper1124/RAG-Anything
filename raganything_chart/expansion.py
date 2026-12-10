"""Shared-entity chart expansion and query-aware evidence reranking."""

import math
from collections import defaultdict

from .subquestions import clause_matches, observation_years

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
    if not seeds:
        return {**initial, "ranked": [], "expanded_candidates": [], "subquestions": []}
    clauses, matches = clause_matches(index, initial["question"], aliases)
    query_years = {year for clause in clauses for year in clause["slots"]["time"]}
    requested = {hit["entity_id"] for clause in clauses
                 for kind, hits in clause["slots"].items() if kind != "time" for hit in hits}
    by_entity = defaultdict(list)
    chart_counts = defaultdict(set)
    seed_charts = set()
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
    for obs, record in records.items():
        for key in record["ids"]:
            by_entity[key].append(obs)
            chart_counts[key].add(record["row"]["chart_entity_id"])
    chart_total = len({r["row"]["chart_entity_id"] for r in records.values()})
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
                    if obs not in matches:
                        continue
                    paths[obs].append(dict(
                        seed_chart_id=seed["chart_id"], seed_observation_id=origin,
                        target_chart_id=row["source"]["chart_id"], target_observation_id=obs,
                        entity_id=key, kind=kind, label=nodes[key]["canonical_label"],
                        weight=round(weight, 6),
                    ))

    candidates = defaultdict(list)
    for obs, support in sorted(matches.items()):
        row = records[obs]["row"]
        if obs not in paths and row["chart_entity_id"] not in seed_charts:
            continue
        periods = observation_years(row["qualifiers"])
        direct_score = max(support.values())
        bridge_score = max((p["weight"] for p in paths[obs]), default=0)
        matched_ids = requested.intersection(records[obs]["ids"])
        candidates[row["chart_entity_id"]].append(dict(
            **row, matched_ids=sorted(matched_ids), matched_years=sorted(periods & query_years),
            direct_score=direct_score, bridge_score=bridge_score,
            score=round(direct_score + 0.15 * bridge_score, 6),
            subquestion_scores=support,
            expansion_paths=sorted(paths[obs], key=lambda p: -p["weight"]),
        ))
    if not candidates:
        return {**initial, "ranked": [dict(s, origin="seed") for s in seeds[:top_k]],
                "expanded_candidates": [], "subquestions": clauses}
    # Keep lower-scoring seeds available as fallbacks when a rule misses a paraphrase.
    for seed in seeds:
        chart = seed["chart_entity_id"]
        if chart not in candidates and seed["evidence"]:
            candidates[chart] = [dict(e, subquestion_scores={}, expansion_paths=[], score=0)
                                 for e in seed["evidence"][:evidence_k]]
    expanded_candidates = sorted(nodes[k]["source"]["chart_id"] for k in candidates.keys() - seed_charts)
    best_scores = {clause["id"]: max(
        (e["subquestion_scores"].get(clause["id"], 0) for evidence in candidates.values()
         for e in evidence), default=0,
    ) for clause in clauses}
    ranked = []
    covered = defaultdict(float)

    def select_evidence(evidence, coverage):
        selected = []
        gains = 0
        coverage = coverage.copy()
        remaining = evidence.copy()

        def gain(item):
            return sum(max(0, score / best_scores[key] - coverage[key])
                       for key, score in item["subquestion_scores"].items())

        while remaining and len(selected) < evidence_k:
            item = min(remaining, key=lambda e: (-gain(e), -e["score"], e["observation_entity_id"]))
            gains += gain(item)
            for key, score in item["subquestion_scores"].items():
                coverage[key] = max(coverage[key], score / best_scores[key])
            selected.append(item)
            remaining.remove(item)
        return gains, selected, coverage

    seed_order = {s["chart_entity_id"]: rank for rank, s in enumerate(seeds)}
    while candidates and len(ranked) < top_k:
        choices = {key: select_evidence(rows, covered) for key, rows in candidates.items()}
        primary = seeds[0]["chart_entity_id"]
        chart = primary if not ranked and primary in candidates else min(
            choices, key=lambda key: (-choices[key][0], -choices[key][1][0]["score"],
                                       seed_order.get(key, len(seeds)), key)
        )
        gain, evidence, covered = choices[chart]
        candidates.pop(chart)
        ranked.append(dict(
            chart_id=nodes[chart]["source"]["chart_id"], chart_entity_id=chart,
            score=round(gain, 6), origin="seed" if chart in seed_charts else "expanded",
            evidence=evidence,
        ))
    return {**initial, "ranked": ranked, "expanded_candidates": expanded_candidates,
            "subquestions": clauses}
