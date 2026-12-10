"""Replay 3.2 seeds, expand via shared entities, and evaluate chart recall."""

import argparse
import asyncio
import json
from pathlib import Path

from raganything_chart.expansion import expand
from reproduce.chart_align import read_jsonl
from reproduce.chart_pipeline import dump, write


def compare(results, gold, active, top_k):
    details = []
    for result in results:
        target = set(gold[result["id"]]["gold_chart_files"])
        if len(target) < 2 or gold[result["id"]]["query"] != result["question"]:
            raise ValueError(f"invalid cross-chart reference for {result['id']}")
        before = [s["chart_id"] for s in result["seeds"][:top_k]]
        after = [s["chart_id"] for s in result["ranked"][:top_k]]
        details.append(dict(id=result["id"], gold=sorted(target), before=before, after=after,
                            unavailable=sorted(target - active),
                            gained=sorted((set(after) - set(before)) & target),
                            lost=sorted((set(before) - set(after)) & target)))

    def metrics(field):
        hits = [(set(d[field]) & set(d["gold"]), set(d["gold"])) for d in details]
        return dict(any_hit=sum(bool(h) for h, _ in hits),
                    all_hit=sum(h == g for h, g in hits),
                    mean_recall=sum(len(h) / len(g) for h, g in hits) / len(hits))

    return dict(
        questions=len(details), top_k=top_k,
        all_hit_ceiling=sum(not d["unavailable"] for d in details),
        before=metrics("before"), after=metrics("after"),
        questions_with_gains=sum(bool(d["gained"]) for d in details),
        questions_with_losses=sum(bool(d["lost"]) for d in details),
        questions_with_new_candidates=sum(bool(r["expanded_candidates"]) for r in results),
        questions_with_new_chart_in_top_k=sum(
            any(c["origin"] == "expanded" for c in r["ranked"]) for r in results
        ),
        per_question=details,
    )


def by_id(path):
    rows = list(read_jsonl(path))
    result = {r["id"]: r for r in rows}
    if not result or len(result) != len(rows) or None in result:
        raise ValueError(f"expected nonempty unique IDs in {path}")
    return result


def run(args):
    index = json.loads(args.index.read_text(encoding="utf-8"))
    aliases = json.loads(args.aliases.read_text(encoding="utf-8"))
    seed_rows = by_id(args.seeds)
    questions = by_id(args.queries)
    gold = by_id(args.gold)
    results = []
    for key, question in questions.items():
        seed = seed_rows[key]
        if seed["question"] != question["query"]:
            raise ValueError(f"seed question mismatch: {key}")
        results.append(expand(index, seed, aliases=aliases, top_k=args.top_k,
                              evidence_k=args.evidence_k, anchor_k=args.anchor_k,
                              seed_k=args.seed_k))
    active = {r["row"]["source"]["chart_id"] for r in index["records"].values()}
    score = compare(results, gold, active, args.top_k)
    score.update(seed_backend=sorted({r["backend"] for r in results}), anchor_k=args.anchor_k,
                 seed_k=args.seed_k if args.seed_k is not None else args.top_k)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "expanded.jsonl", "".join(dump(r) + "\n" for r in results))
    write(args.out / "recall.json", json.dumps(score, ensure_ascii=False, indent=2) + "\n")
    print(dump({key: value for key, value in score.items() if key != "per_question"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    replay = commands.add_parser("expand", help="expand saved 3.2 seed results and score chart recall")
    for name in ("index", "seeds", "queries", "gold", "out"):
        replay.add_argument(f"--{name}", type=Path, required=True)
    replay.add_argument("--aliases", type=Path, default=Path(__file__).with_name("chart_query_aliases.json"))
    replay.add_argument("--top-k", type=int, default=3)
    replay.add_argument("--evidence-k", type=int, default=3)
    replay.add_argument("--anchor-k", type=int, default=1)
    replay.add_argument("--seed-k", type=int, help="seed pool size for expansion; baseline still uses top-k")
    answer = commands.add_parser("answer", help="generate cited answers from ranked chart evidence")
    answer.add_argument("--expanded", type=Path, required=True)
    answer.add_argument("--image-root", type=Path, required=True)
    answer.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "answer":
        from reproduce.chart_answer import generate

        asyncio.run(generate(args.expanded, args.image_root, args.output))
    else:
        run(args)


if __name__ == "__main__":
    main()
