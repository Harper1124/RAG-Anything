"""Generate or score the fixed 49-question main baseline using the chart checkout."""
import argparse
import json
from pathlib import Path

from raganything_chart.subquestions import split_question
from reproduce.chart_structured49 import (
    by_id, evaluate, grade_part, groups, json_object, metric, parse_text, text_plan,
)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args):
    queries = by_id(args.data / "queries_complete.jsonl")
    gold = by_id(args.data / "question_evidence.jsonl")
    cross = json.loads(Path(__file__).with_name("chart_cross15_targets.json").read_text("utf-8"))
    if len(queries) != 49 or not queries.keys() <= gold.keys() or not cross.keys() <= queries.keys():
        raise ValueError("Expected the complete annotated 49-question set")
    scoring = args.stage == "score"
    if scoring:
        answers = by_id(args.work / "answers.jsonl")
        if answers.keys() != queries.keys():
            raise ValueError("Incomplete or mismatched prediction IDs")
        texts = by_id(args.data / "text_corpus.jsonl")
        images = {k: Path(v["chart"]).name for k, v in by_id(args.data / "chart_corpus.jsonl").items()}
    plans, details = {}, []
    for key, q in queries.items():
        question = q["query"]
        ref = gold[key]
        subs = [dict(id=i, text=s) for i, s in enumerate(split_question(question), 1)]
        row = dict(id=key, question=question, subquestions=subs)
        if ref["query"] != question:
            raise ValueError(f"Question mismatch for {key}")
        if key in cross:
            target = cross[key]
            plan = [(p["id"], p["question"], "chart", p["expected"]) for p in target["parts"]]
            if target["question"] != question or [(s["id"], s["text"]) for s in subs] != [p[:2] for p in plan]:
                raise ValueError(f"Cross-chart question mismatch for {key}")
        else:
            plan = text_plan(row, ref["scope"])
        plans[key] = dict(query=question, parts=[dict(id=i, question=s, modality=m) for i,s,m,_ in plan])
        if not scoring:
            continue
        pred = answers[key]
        if pred["query"] != question:
            raise ValueError(f"Prediction question mismatch for {key}")
        retrieved = pred["retrieved"]
        paragraphs = {k: texts[k]["text"] for k in retrieved if k in texts}
        allowed = {images[k] for k in retrieved if k in images}
        row["ranked"] = [dict(chart_id=f) for f in allowed]
        try:
            items = json_object(pred["answer"])["parts"]
            if not isinstance(items, list) or any(not isinstance(p, dict) or type(p.get("id")) is not int for p in items):
                raise ValueError("Invalid parts")
            by_part = {p["id"]: p for p in items}
            if len(by_part) != len(items) or by_part.keys() - {p[0] for p in plan}:
                raise ValueError("Duplicate or unknown part ID")
        except (KeyError, TypeError, ValueError):
            by_part = {}
        parts = []
        for i, s, modality, expected in plan:
            part = dict(id=i, question=s, answer=None, status="insufficient", citations=[],
                        candidates=[], provided_charts=list(allowed), provided_observation_ids=[])
            obj = by_part.get(i, {})
            if modality == "text":
                try:
                    part.update(parse_text(json.dumps(obj), paragraphs) or {})
                except (TypeError, ValueError):
                    pass
            else:
                value, refs = obj.get("answer"), obj.get("citations")
                if isinstance(value, str) and isinstance(refs, list) and refs and all(
                    isinstance(r, dict) and set(r) == {"chart_id"} and isinstance(r["chart_id"], str)
                    and r["chart_id"] in allowed for r in refs
                ):
                    part.update(answer=value, citations=refs, status="supported")
            parts.append(part if key in cross else grade_part(row, part, expected, modality, ref, {}))
        result = (evaluate(row, dict(question=question, parts=parts), cross[key], {}, False)
                  if key in cross else dict(id=key, parts=parts, correct=all(p["correct"] for p in parts)))
        result["scope"] = ref["scope"]
        details.append(result)
    args.work.mkdir(parents=True, exist_ok=True)
    if not scoring:
        write_json(args.work / "questions.json", plans)
        return
    report = {}
    for scope, rows in groups(details):
        parts = [p for r in rows for p in r["parts"]]
        def complete(row):
            keys = answers[row["id"]]["retrieved"]
            ref = gold[row["id"]]
            return (set(ref["gold_chart_files"]) <= {images[k] for k in keys if k in images}
                    and set(ref["text_evidence_ids"]) <= set(keys))

        def both(row):
            return (all(p["supported"] for p in row["parts"])
                    and {p.get("modality") for p in row["parts"]} >= {"text", "chart"})

        report[scope] = dict(complete_evidence=metric(sum(complete(r) for r in rows), len(rows)),
                             supported_both=metric(sum(both(r) for r in rows), len(rows)),
                             correct_supported_both=metric(sum(r["correct"] and both(r) for r in rows), len(rows)),
                             answer_accuracy=metric(sum(r["correct"] for r in rows), len(rows)),
                             part_accuracy=metric(sum(p["correct"] for p in parts), len(parts)),
                             citation_support=metric(sum(p["supported"] for p in parts), sum(p["attempted"] for p in parts)))
    write_json(args.work / "main49_scores.json", dict(metrics=report, questions=details))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    for name in ("data", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


