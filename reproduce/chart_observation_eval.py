"""Evaluate five-field chart observations without model or RAG dependencies."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import unicodedata

FIELDS = ("subject", "metric", "qualifiers", "visual", "value")
LOCATION = FIELDS[:3]
TRANSLATION = str.maketrans("−–—’", "---'")
NUMBER = re.compile(
    r"(?P<prefix>[<>≤≥~≈]?)\s*(?P<currency>[$€£¥]?)\s*"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)"
    r"\s*(?P<unit>%|‰|[a-zμ°][a-zμ° /·^²³-]*)?"
)
UNIT_ALIASES = {"percent": "%", "percentage point": "pp", "percentage points": "pp", "pp": "pp"}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).translate(TRANSLATION).casefold().split())


def numeric_value(text):
    match = NUMBER.fullmatch(normalize(text))
    if match is None:
        return None
    prefix, currency, number, unit = match.groups()
    return prefix, Decimal(number.replace(",", "")), currency, UNIT_ALIASES.get(unit, unit or "")


def valid_row(row):
    return (
        isinstance(row, dict)
        and row.keys() == set(FIELDS)
        and all(isinstance(row[key], str) for key in FIELDS)
        and all(row[key].strip() for key in ("subject", "metric", "value"))
        and numeric_value(row["value"]) is not None
    )


def valid_output(data):
    return (
        isinstance(data, dict)
        and data.keys() == {"observations", "incomplete"}
        and type(data["incomplete"]) is bool
        and isinstance(data["observations"], list)
        and all(valid_row(row) for row in data["observations"])
    )


def parse_output(text):
    def unique_mapping(items):
        mapping = dict(items)
        if len(mapping) != len(items):
            raise ValueError("Duplicate JSON member")
        return mapping

    return json.loads(text, object_pairs_hook=unique_mapping)


def read_jsonl(path):
    return [parse_output(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def location(row):
    return tuple(normalize(row[key]) for key in LOCATION)


def score(gold, predictions, rubric=None, *, json_validity=None):
    """Use registered locations without consulting numeric values to locate predictions."""
    rubric = {} if rubric is None else rubric
    if set(rubric) - set(range(len(gold))):
        raise ValueError("Rubric contains an unknown gold row")
    locations = {}
    approved = []
    for index, row in enumerate(gold):
        entry = rubric.get(index, {})
        aliases = entry.get("field_aliases", {})
        if set(aliases) - set(FIELDS[:-1]):
            raise ValueError("Unsupported field alias")
        texts = {key: {normalize(row[key]), *(normalize(s) for s in aliases.get(key, []))}
                 for key in FIELDS[:-1]}
        approved.append(texts)
        alternatives = [row, *entry.get("locations", [])]
        for alternative in alternatives:
            key = location(alternative)
            if key in locations and locations[key] != index:
                raise ValueError(f"Ambiguous reference location: {key}")
            locations[key] = index

    grouped = defaultdict(list)
    bad_rows = []
    for index, row in enumerate(predictions):
        if not valid_row(row):
            bad_rows.append(index)
            continue
        gold_index = locations.get(location(row))
        if gold_index is not None:
            fields = {key: normalize(row[key]) in approved[gold_index][key] for key in FIELDS[:-1]}
            fields["value"] = numeric_value(row["value"]) == numeric_value(gold[gold_index]["value"])
            grouped[gold_index].append((index, fields))

    selected = []
    for gold_index, options in sorted(grouped.items()):
        prediction, fields = max(
            options,
            key=lambda item: (all(item[1].values()), item[1]["value"], sum(item[1].values()), -item[0]),
        )
        selected.append({"gold": gold_index, "prediction": prediction, "fields": fields})

    counts = Counter(
        gold=len(gold), predicted=len(predictions), locations=len(selected),
        invalid_rows=len(bad_rows), numeric=sum((
            Counter(numeric_value(row["value"]) for row in gold)
            & Counter(numeric_value(row["value"]) for row in predictions if valid_row(row))
        ).values()),
    )
    for match in selected:
        flags = match["fields"]
        counts.update(key for key, passed in flags.items() if passed)
        counts["exact"] += all(flags.values())
        counts["semantic"] += all(flags[key] for key in LOCATION)
        counts["visual_binding"] += flags["visual"] and flags["value"]

    return {
        "json_validity": json_validity, "counts": dict(counts), "metrics": metrics(counts),
        "matches": selected, "invalid_prediction_indices": bad_rows,
        "unmatched_prediction_indices": sorted(set(range(len(predictions))) - {m["prediction"] for m in selected}),
        "unmatched_gold_indices": sorted(set(range(len(gold))) - set(grouped)),
    }


def metrics(counts):
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    gold, predicted, located = (counts[key] for key in ("gold", "predicted", "locations"))
    result = {}
    for label, true_positives in (("numeric", counts["numeric"]), ("point", counts["value"]),
                                  ("exact", counts["exact"])):
        result.update({
            f"{label}_precision": ratio(true_positives, predicted),
            f"{label}_recall": ratio(true_positives, gold),
            f"{label}_f1": ratio(2 * true_positives, predicted + gold),
        })
    result.update({
        "location_recall": ratio(located, gold),
        "visual_binding_recall": ratio(counts["visual_binding"], gold),
        "semantic_recall": ratio(counts["semantic"], gold),
        "value_accuracy_at_location": ratio(counts["value"], located),
        **{f"{key}_accuracy_at_location": ratio(counts[key], located) for key in FIELDS[:-1]},
    })
    return result


def evaluate_case(case, root):
    paths = {key: root / case[key] for key in ("gold", "predictions")}
    gold = parse_output(paths["gold"].read_text(encoding="utf-8-sig"))
    if not valid_output(gold) or gold["incomplete"]:
        raise ValueError(f"Gold must be valid and complete: {paths['gold']}")
    fmt = case.get("format", "model_json")
    parseable = None
    incomplete = None
    if fmt in {"frozen_slots", "frozen_snapshot"}:
        if fmt == "frozen_slots":
            rows = read_jsonl(paths["predictions"])
        else:
            snapshot = parse_output(paths["predictions"].read_text(encoding="utf-8-sig"))[case["chart_id"]]
            rows = [dict(row, chart_id=snapshot["chart_id"]) for row in snapshot["observations"]]
        if any(Path(row["chart_id"]).stem != case["chart_id"] for row in rows):
            raise ValueError("Frozen slots belong to a different chart")
        predictions = [{key: "" if row["slots"].get(key) is None else row["slots"][key]
                        for key in FIELDS} for row in rows]
        validity = None
    elif fmt == "model_json":
        try:
            data = parse_output(paths["predictions"].read_text(encoding="utf-8-sig"))
        except ValueError:
            data = None
            parseable = False
        else:
            parseable = True
        validity = valid_output(data)
        incomplete = data["incomplete"] if validity else None
        predictions = data.get("observations") if isinstance(data, dict) else None
        if not isinstance(predictions, list):
            predictions = []
    else:
        raise ValueError(f"Unsupported prediction format: {fmt}")
    rubric = {}
    if case.get("rubric"):
        paths["rubric"] = root / case["rubric"]
        rubric = {int(index): entry for index, entry in parse_output(
            paths["rubric"].read_text(encoding="utf-8-sig")
        ).items()}
    report = score(gold["observations"], predictions, rubric, json_validity=validity)
    report.update(
        chart_id=case["chart_id"], json_parseable=parseable, incomplete=incomplete, file_sha256={
            key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()
        }, source=case, predictions=predictions,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    cases = parse_output(args.manifest.read_text(encoding="utf-8-sig"))
    ids = [case["chart_id"] for case in cases]
    if not ids or len(set(ids)) != len(ids):
        parser.error("Manifest must contain distinct charts")
    reports = [evaluate_case(case, args.root) for case in cases]
    counts = Counter()
    for report in reports:
        counts.update(report["counts"])
    validities = [r["json_validity"] for r in reports if r["json_validity"] is not None]
    write_json(args.output, {
        "counts": dict(counts), "metrics": metrics(counts),
        "json_validity": sum(validities) / len(validities) if validities else None,
        "cases": reports,
    })


if __name__ == "__main__":
    main()
