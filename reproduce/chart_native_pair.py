"""Run the Chart-MRAG 49-question B/C comparison from one frozen Simple extraction."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from reproduce.chart_expand import by_id
from reproduce.chart_mrag import read_corpus
from reproduce.chart_native_mrag import LIMIT, check_snapshot, load
from reproduce.chart_pipeline import cached_charts, dump, write


MODES = ("context", "structured")


def prepare(work, corpus, seed):
    snapshot = work / "charts.json"
    if not snapshot.exists():
        if seed and not any((seed / key / "charts.jsonl").is_file()
                            for key, item in corpus.items() if item["type"] == "image"):
            raise ValueError(f"No matching per-chart caches under {seed}")
        charts = {}
        for key, item in sorted(corpus.items()):
            if item["type"] != "image":
                continue
            if seed and (seed / key / "charts.jsonl").is_file():
                source = seed / key
            else:
                source = work / "extractions" / key
                subprocess.run([
                    sys.executable, "-m", "reproduce.chart_pipeline", "extract",
                    "--data", item["img_path"], "--work", str(source),
                    "--slot-mode", "simple", "--image-format", "jpeg", "--assertion-mode", "structured",
                ], check=True)
            record, = cached_charts(source, "structured")
            # The native processor renders its own text after binding the document.
            record.pop("assertion_mode")
            for row in record["observations"]:
                row.pop("assertion")
                row.pop("assertion_status")
            charts[key] = record
            print(key, source, len(record["observations"]), record["chart_context"], flush=True)
        check_snapshot(charts, corpus)
        write(snapshot, dump(charts))
    return snapshot, check_snapshot(load(snapshot), corpus)


def compare(work, snapshot_id, gold):
    budget = {"charts": LIMIT, "paragraphs": LIMIT}
    report = {"snapshot_id": snapshot_id, "questions": len(gold), "retrieval_budget": budget, "modes": {}}
    evidence = {}
    for mode in MODES:
        root = work / mode
        graph = load(root / "graph.json")
        if (graph["snapshot_id"] != snapshot_id or graph["assertion_mode"] != mode
                or graph["context_mode"] != "model_only" or graph["retrieval_budget"] != budget):
            raise ValueError(f"Unexpected index for {mode}")
        answers = by_id(root / "native/answers.jsonl")
        scores = by_id(root / "native/scores.jsonl")
        if answers.keys() != gold.keys() or scores.keys() != gold.keys():
            raise ValueError(f"Incomplete answers or scores for {mode}")
        for key, row in answers.items():
            if row["query"] != gold[key]["query"] or row["native_paths"].get("retrieval_error"):
                raise ValueError(f"Invalid retrieval for {key}")
            if row["retrieved"] != row["charts"] + row["paragraphs"]:
                raise ValueError(f"Inconsistent evidence for {key}")
            for field, limit in budget.items():
                if len(row[field]) > limit or len(set(row[field])) != len(row[field]):
                    raise ValueError(f"Evidence budget exceeded for {key}")
        evidence[mode] = answers
        report["modes"][mode] = {
            "questions_with_full_budget": sum(
                all(len(row[field]) == limit for field, limit in budget.items()) for row in answers.values()
            ),
            "graph": {k: graph[k] for k in (
                "charts", "paragraphs", "observations", "shared_population_count",
                "survey_population_edges", "text_bridge_count", "context_mode",
            )},
            "questions_with_selected_shared_population": sum(
                bool(row["native_paths"]["selected_shared_populations"]) for row in answers.values()
            ),
            "metrics": {scope: result["native"] for scope, result in load(root / "comparison.json").items()},
        }
    report["changed_evidence_ids"] = [
        key for key in gold
        if set(evidence["context"][key]["retrieved"]) != set(evidence["structured"][key]["retrieved"])
    ]
    write(work / "comparison.json", dump(report) + "\n")
    return report


def main():
    from dotenv import load_dotenv

    load_dotenv(override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed-cache", type=Path, help="Existing per-chart Simple work directories")
    args = parser.parse_args()
    if args.seed_cache and not args.seed_cache.is_dir():
        parser.error("--seed-cache directory not found")
    corpus = read_corpus(args.data)
    gold = {k: row for k, row in by_id(args.data / "question_evidence.jsonl").items()
            if row["scope"] in {"charts_only", "charts_and_text"}}
    if len(gold) != 49:
        parser.error("Expected the complete 49-question Chart-MRAG subset")
    args.work.mkdir(parents=True, exist_ok=True)
    snapshot, snapshot_id = prepare(args.work, corpus, args.seed_cache)
    print("Frozen chart snapshot", snapshot_id, flush=True)
    # LightRAG maintains process-wide storage state. Give each index a fresh process.
    for mode in MODES:
        subprocess.run([
            sys.executable, "-m", "reproduce.chart_native_mrag",
            "--data", str(args.data), "--work", str(args.work / mode),
            "--frozen-charts", str(snapshot),
        ], env=dict(os.environ, CHART_SLOT_MODE="simple", CHART_ASSERTION_MODE=mode), check=True)
    print(dump(compare(args.work, snapshot_id, gold)))


if __name__ == "__main__":
    main()
