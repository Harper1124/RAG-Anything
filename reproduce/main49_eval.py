"""Prepare or score the fixed 49-question baseline from the main checkout."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from reproduce.main49_rules import (
    by_id, evaluate, grade_part, groups, json_object, metric, parse_text,
    split_question, text_plan,
)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def chart_citations(refs, retrieved, images):
    if not isinstance(refs, list) or not refs:
        return []
    normalized = []
    for ref in refs:
        value = ref.get("chart_id") if isinstance(ref, dict) and set(ref) == {"chart_id"} else ref
        if not isinstance(value, str):
            return []
        filename = images.get(value, value)
        cached = re.fullmatch(r"(chart_\d+_\d+)-[a-f0-9]{64}\.jpg", filename)
        if cached:
            filename = images.get(cached[1])
        if filename not in retrieved:
            return []
        normalized.append({"chart_id": filename})
    return normalized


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
        output_error = None
        try:
            items = json_object(pred["answer"])["parts"]
            if not isinstance(items, list) or any(not isinstance(p, dict) or type(p.get("id")) is not int for p in items):
                raise ValueError("Invalid parts")
            by_part = {p["id"]: p for p in items}
            if len(by_part) != len(items) or by_part.keys() - {p[0] for p in plan}:
                raise ValueError("Duplicate or unknown part ID")
        except (KeyError, TypeError, ValueError) as exc:
            output_error = str(exc)
            by_part = {}
        parts = []
        for i, s, modality, expected in plan:
            part = dict(id=i, question=s, answer=None, status="insufficient", citations=[],
                        candidates=[], provided_charts=list(allowed), provided_observation_ids=[])
            obj = by_part.get(i)
            error = None
            if obj is None:
                error = "missing part" if output_error is None else "invalid question response"
            elif modality == "text":
                try:
                    part.update(parse_text(json.dumps(obj), paragraphs) or {})
                except (TypeError, ValueError) as exc:
                    error = str(exc)
            elif obj.get("answer") is None and obj.get("citations") == []:
                pass
            else:
                value = obj.get("answer")
                refs = chart_citations(obj.get("citations"), allowed, images)
                if isinstance(value, str) and refs:
                    part.update(answer=value, citations=refs, status="supported")
                else:
                    error = "invalid chart answer or citation outside retrieved charts"
            if error:
                part["validation_errors"] = [error]
            parts.append(part if key in cross else grade_part(row, part, expected, modality, ref, {}))
        result = (evaluate(row, dict(question=question, parts=parts), cross[key], {}, False)
                  if key in cross else dict(id=key, parts=parts, correct=all(p["correct"] for p in parts)))
        result["scope"] = ref["scope"]
        result["output_error"] = output_error
        for graded, part in zip(result["parts"], parts, strict=True):
            graded["errors"] = part.get("errors", part.get("validation_errors", []))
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
    diagnostics = dict(
        invalid_question_outputs=sum(r["output_error"] is not None for r in details),
        rejected_parts=Counter(error for r in details for p in r["parts"] for error in p["errors"]),
    )
    write_json(args.work / "main49_scores.json", dict(metrics=report, diagnostics=diagnostics, questions=details))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    for name in ("data", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


