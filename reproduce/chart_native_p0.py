"""Rejudge read-only B/C answers and run D from original images at 3+3."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

from raganything_chart import digest
from reproduce.chart_expand import by_id
from reproduce.chart_mrag import read_corpus
from reproduce.chart_native_mrag import LIMIT, check_snapshot, load, summarize
from reproduce.chart_native_pair import prepare
from reproduce.chart_p0_judge import grade
from reproduce.chart_pipeline import dump, write


BUDGET = {"charts": LIMIT, "paragraphs": LIMIT}


def read_arm(root, mode, snapshot, gold, corpus):
    graph = load(root / "graph.json")
    if (graph["assertion_mode"] != mode or graph["snapshot_id"] != snapshot
            or graph["context_mode"] != "model_only" or graph["retrieval_budget"] != BUDGET):
        raise ValueError(f"Unexpected graph settings in {root}")
    answers = by_id(root / "native/answers.jsonl")
    if answers.keys() != gold.keys():
        raise ValueError(f"Incomplete question set in {root}")
    for key, row in answers.items():
        if (row["query"] != gold[key]["query"] or row["native_paths"].get("retrieval_error")
                or not isinstance(row["answer"], str)
                or row["retrieved"] != row["charts"] + row["paragraphs"]
                or len(set(row["retrieved"])) != len(row["retrieved"])):
            raise ValueError(f"Invalid answer or retrieval for {key} in {root}")
        for field, kind in (("charts", "image"), ("paragraphs", "text")):
            if len(row[field]) > LIMIT or any(corpus[k]["type"] != kind for k in row[field]):
                raise ValueError(f"Invalid {field} for {key} in {root}")
    return answers, {k: graph[k] for k in (
        "snapshot_id", "observations", "charts", "paragraphs", "shared_population_count",
        "survey_population_edges", "text_bridge_count", "assertion_mode", "context_mode")}


def prepare_run(args):
    work, bc = args.work.resolve(), args.bc.resolve()
    if any(work == p or p in work.parents or work in p.parents for p in (bc, args.data.resolve())):
        raise ValueError("Use a separate output directory outside --bc and --data")
    corpus = read_corpus(args.data)
    gold = {k: dict(v, gt_keypoints={Path(src).stem: text for src, text in v["gt_keypoints"].items()})
            for k, v in by_id(args.data / "question_evidence.jsonl").items()
            if v["scope"] in {"charts_only", "charts_and_text"}}
    if len(gold) != 49 or any(not v["gt_keypoints"] or v["gt_keypoints"].keys() - corpus.keys()
                             for v in gold.values()):
        raise ValueError("Expected 49 complete Chart-MRAG questions")
    snapshot = check_snapshot(load(bc / "charts.json"), corpus)
    arms = {arm: read_arm(bc / mode, mode, snapshot, gold, corpus)
            for arm, mode in (("B", "context"), ("C", "structured"))}
    config = dict(model=os.getenv("JUDGE_MODEL"), host=os.getenv("JUDGE_BINDING_HOST")
                  or os.getenv("LLM_BINDING_HOST"), format=os.getenv("JUDGE_RESPONSE_FORMAT", "json_schema"))
    if not config["model"] or config["format"] not in ("json_schema", "json_object", "text"):
        raise ValueError("Set JUDGE_MODEL and use json_schema, json_object or text for JUDGE_RESPONSE_FORMAT")
    manifest = dict(protocol="p0-v1", judge=config, frozen_bc=digest(arms), gold=digest(gold),
                    corpus=digest(corpus), budget=BUDGET, models={k: os.getenv(k) for k in (
                        "VISION_MODEL", "LLM_MODEL", "EMBEDDING_MODEL", "EMBEDDING_DIM",
                        "VISION_BINDING_HOST", "LLM_BINDING_HOST", "EMBEDDING_BINDING_HOST")})
    work.mkdir(parents=True, exist_ok=True)
    path = work / "run.json"
    if path.exists():
        if load(path) != manifest:
            raise ValueError("Inputs or models changed. Start with a new --work directory.")
    elif any(work.iterdir()) or args.stage == "score":
        raise ValueError("Use an empty new --work for a fresh run or resume a matching P0 run")
    else:
        write(path, dump(manifest))
    return corpus, gold, arms, config


def generate_d(data, root, corpus):
    root.mkdir(exist_ok=True)
    snapshot, _ = prepare(root, corpus, seed=None)
    subprocess.run([sys.executable, "-m", "reproduce.chart_native_mrag",
                    "--data", str(data), "--work", str(root), "--frozen-charts", str(snapshot),
                    "--layered", "--answers-only"], env=dict(os.environ, CHART_SLOT_MODE="simple"), check=True)


async def score_arms(client, config, work, gold, arms):
    cache = work / "judge_cache"
    cache.mkdir(exist_ok=True)
    results, reviews = {}, []
    for arm, (answers, _) in arms.items():
        directory = work / arm / "native"
        directory.mkdir(parents=True, exist_ok=True)
        grades = {}
        for k, row in gold.items():
            grade_row = await grade(client, config, cache, row, answers[k])
            grades[k] = grade_row
            if grade_row["reviewed"]:
                reviews.append(dict(arm=arm, **grade_row))
            print(arm, k, grade_row["metrics"]["correctness"], flush=True)
        write(directory / "scores.jsonl", "".join(dump(r) + "\n" for r in grades.values()))
        results[arm] = answers, grades
    report = summarize(results, list(gold), gold, gold)
    for scope, metrics in report.items():
        for arm, values in metrics.items():
            rows = [r for k, r in results[arm][1].items() if scope == "all" or gold[k]["scope"] == scope]
            initial = sum(r["initial_metrics"]["correctness"] for r in rows)
            values.update(initial_correct=initial, initial_accuracy=initial / len(rows) if rows else None,
                          reviewed=sum(r["reviewed"] for r in rows),
                          unresolved=sum(bool(r["remaining_conflicts"]) for r in rows))
    report["graphs"] = {arm: graph for arm, (_, graph) in arms.items()}
    report["unique_judgments"] = len({r["judge_key"] for _, grades in results.values() for r in grades.values()})
    report["by_chart"] = {}
    for chart in sorted({cid for row in gold.values() for cid in row["subset_chart_ids"]}):
        wanted = [k for k in gold if chart in gold[k]["subset_chart_ids"]]
        report["by_chart"][chart] = {
            arm: dict(total=len(wanted), hits=sum(chart in answers[k]["charts"] for k in wanted),
                      missed=[k for k in wanted if chart not in answers[k]["charts"]])
            for arm, (answers, _) in results.items()
        }
    report["changed_evidence_ids"] = [
        k for k in gold if len({frozenset(a[k]["retrieved"]) for a, _ in results.values()}) > 1
    ]
    report["changed_correctness_ids"] = [
        k for k in gold if len({g[k]["metrics"]["correctness"] for _, g in results.values()}) > 1
    ]
    prefix = "" if "D" in arms else "bc_"
    write(work / (prefix + "review.jsonl"), "".join(dump(r) + "\n" for r in reviews))
    write(work / (prefix + "comparison.json"), json.dumps(report, indent=2) + "\n")
    print(dump(report["all"]))
    return report


def main():
    from dotenv import load_dotenv
    from openai import AsyncOpenAI

    load_dotenv(override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "bc", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "bc", "d", "score"), default="all")
    args = parser.parse_args()
    corpus, gold, arms, config = prepare_run(args)
    root = args.work / "D"

    async def score():
        async with AsyncOpenAI(base_url=config["host"], timeout=180,
                               api_key=os.getenv("JUDGE_BINDING_API_KEY") or os.getenv("LLM_BINDING_API_KEY")) as client:
            await score_arms(client, config, args.work, gold, arms)

    if args.stage in ("all", "bc"):
        asyncio.run(score())
    if args.stage in ("all", "d"):
        generate_d(args.data, root, corpus)
    if args.stage in ("all", "score"):
        snapshot = check_snapshot(load(root / "charts.json"), corpus)
        arms["D"] = read_arm(root, "layered", snapshot, gold, corpus)
        asyncio.run(score())


if __name__ == "__main__":
    main()
