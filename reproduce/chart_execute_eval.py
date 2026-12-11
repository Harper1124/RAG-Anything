"""Paired, offline scoring of the manually annotated cross-chart targets."""
import argparse
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from reproduce.chart_answer_validation import is_substantive
from reproduce.chart_execute import catalog, frozen
from reproduce.chart_expand import by_id
from reproduce.chart_pipeline import dump, write


def numbers(text):
    # Accept bare percentages in this percentage-only benchmark. Reject extra units.
    text = str(text).strip().replace("％", "%")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?\s*%?(?:\s*,\s*[+-]?\d+(?:\.\d+)?\s*%?)*", text):
        return ()
    return tuple(Decimal(x.strip().rstrip("%")) for x in text.split(","))


def old_top(row, part):
    scores = [(r["subquestion_scores"].get(str(part["id"]), 0), r["source"]["obs_id"])
              for c in row["ranked"] for r in c["evidence"]
              if r["source"]["obs_id"] in part["provided_observation_ids"]]
    return max(scores, key=lambda pair: pair[0])[1] if scores else None


def evaluate(row, prediction, gold, charts, baseline):
    if not (row["question"] == prediction["question"] == gold["question"]):
        raise ValueError("question mismatch")
    allowed = {c["chart_id"] for c in row["ranked"]}
    results = []
    for sub, p, target in zip(row["subquestions"], prediction["parts"], gold["parts"], strict=True):
        if not (p["id"] == target["id"] == sub["id"] and
                sub["text"] == p["question"] == target["question"]):
            raise ValueError("part mismatch")
        attempted = is_substantive(p)
        refs = p["citations"]
        for ref in refs:
            chart = ref["chart_id"]
            oid = ref.get("obs_id")
            if chart not in allowed or chart not in p["provided_charts"] or (
                oid is not None and (oid not in charts[chart] or oid not in p["provided_observation_ids"])
            ):
                raise ValueError(f"invalid citation: {ref}")
        expected = target["expected"]
        actual = numbers(p["answer"])
        comparison = expected == "equal"
        correct = attempted and (str(p["answer"]).lower().strip() in {"equal", "no change", "unchanged"}
                                 if comparison else actual == numbers(expected))
        if comparison:
            # The comparison must cite both operands, even when values are identical.
            operands = [gold["parts"][0], gold["parts"][-1]]
            matches = [{i for i, t in enumerate(operands) if matches_ref(ref, t)} for ref in refs]
            support = correct and all(matches) and set().union(*matches) == {0, 1}
        else:
            values = []
            support = attempted and bool(refs) and bool(actual)
            for ref in refs:
                if not matches_ref(ref, target):
                    support = False
                    break
                if "obs_id" in ref:
                    values.extend(numbers(charts[ref["chart_id"]][ref["obs_id"]]["reading"]))
                else:
                    values.extend(numbers(expected))
            support = support and Counter(actual) == Counter(values)
        single = len(numbers(expected)) == 1
        top = old_top(row, p) if baseline and "candidates" not in p else next(
            (group[0]["obs_id"] for group in p["candidates"] if group), None)
        if top and not any(top in charts[c] for c in allowed):
            raise ValueError("candidate outside frozen charts")
        covered = attempted and (correct if comparison else len(actual) == len(numbers(expected)))
        results.append(dict(id=p["id"], answer=p["answer"], expected=expected, attempted=attempted,
                            covered=covered,
                            correct=correct, supported=support, top=top, citations=refs,
                            localized=top in target["observations"] if single else None))
    return dict(id=row["id"], correct=all(x["correct"] for x in results),
                parts=results, note=gold["note"])


def matches_ref(ref, target):
    if "obs_id" in ref:
        return ref["obs_id"] in target["observations"]
    return ref["chart_id"] in target["images"]


def summary(rows):
    parts = [p for row in rows for p in row["parts"]]
    def metric(flags):
        return dict(hits=sum(flags), total=len(flags), rate=sum(flags)/len(flags) if flags else None)
    return dict(localization_at_1=metric([p["localized"] for p in parts if p["localized"] is not None]),
                answer_accuracy=metric([r["correct"] for r in rows]),
                part_accuracy=metric([p["correct"] for p in parts]),
                attempted=metric([p["attempted"] for p in parts]),
                complete_format=metric([p["covered"] for p in parts]),
                citation_support=metric([p["supported"] for p in parts if p["attempted"]]),
                support_all=metric([p["supported"] for p in parts]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("expanded", "index", "baseline", "answers", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, file in (("targets", "chart_cross15_targets.json"), ("context", "chart_simple_v3_context.json")):
        parser.add_argument("--" + name, type=Path, default=Path(__file__).with_name(file))
    args = parser.parse_args()
    if any(args.output.resolve() == p.resolve() for k, p in vars(args).items() if k != "output"):
        parser.error("output must differ from inputs")
    charts = catalog(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.index, args.context)))
    targets = json.loads(args.targets.read_text(encoding="utf-8"))
    rows = by_id(args.expanded)
    sha = hashlib.sha256(args.expanded.read_bytes()).hexdigest()
    if rows.keys() != targets.keys():
        parser.error("expanded and targets have different IDs")
    for row in rows.values():
        frozen(row, charts)
    report = {"expanded_sha256": sha}
    for name, file in (("before", args.baseline), ("after", args.answers)):
        predictions = by_id(file)
        if predictions.keys() != rows.keys():
            parser.error(f"ID mismatch in {file}")
        if any(p.get("expanded_sha256", sha if name == "before" else None) != sha
               for p in predictions.values()):
            parser.error("expanded checksum mismatch")
        details = [evaluate(row, predictions[k], targets[k], charts, name == "before")
                   for k, row in rows.items()]
        report[name] = dict(metrics=summary(details), questions=details)
        print(name, dump(report[name]["metrics"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
