"""Compare paired image-only and image-plus-OCR teacher runs with fixed references."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from reproduce.chart_observation_eval import FIELDS, normalize, numeric_value, parse_output, write_json


def load(path):
    return parse_output(path.read_text(encoding="utf-8-sig"))


def point_key(row, dimensions):
    key = []
    for dimension in dimensions:
        text = " ".join(normalize(row.get(field, "")) for field in dimension["fields"])
        matched = [label for label, pattern in dimension["labels"].items() if re.search(pattern, text)]
        if len(matched) != 1:
            return None
        key.append(matched[0])
    return tuple(key)


def magnitude(text):
    parsed = numeric_value(text)
    return parsed[1] if parsed else None


def number_overlap(gold, read):
    wanted = Counter(magnitude(row["value"]) for row in gold)
    found = Counter(value for text in read if (value := magnitude(text)) is not None)
    return sum((wanted & found).values())


def evaluate(gold, artifact, dimensions):
    reference = {point_key(row, dimensions): row for row in gold}
    if None in reference or len(reference) != len(gold):
        raise ValueError(f'{artifact["chart_id"]}: rubric does not identify every reference uniquely')
    annotation = artifact.get("annotation")
    predictions = (annotation or {}).get("observations", [])
    if not isinstance(predictions, list):
        predictions = []
    located = defaultdict(list)
    unmatched = []
    numeric_strings = []
    for index, row in enumerate(predictions):
        if not isinstance(row, dict) or not all(isinstance(row.get(key), str) for key in FIELDS):
            unmatched.append(index)
            continue
        numeric_strings.append(row["value"])
        key = point_key(row, dimensions)
        if key not in reference:
            unmatched.append(index)
            continue
        located[key].append((index, row))
    cells = []
    correct = Counter()
    for key, expected in reference.items():
        value = numeric_value(expected["value"])
        options = located[key]
        actual_index, actual = max(
            options, default=(None, None),
            key=lambda item: (
                numeric_value(item[1]["value"]) == value,
                magnitude(item[1]["value"]) == value[1],
                sum(normalize(item[1][field]) == normalize(expected[field]) for field in FIELDS[:-1]),
            ),
        )
        status = "missing"
        if actual is not None:
            actual_value = numeric_value(actual["value"])
            status = (
                "empty_or_invalid_value" if actual_value is None
                else "value_and_unit_correct" if actual_value == value
                else "number_correct_unit_wrong" if actual_value[1] == value[1]
                else "wrong_number"
            )
            unmatched.extend(index for index, _ in options if index != actual_index)
        correct[status] += 1
        cells.append({"key": key, "reference": expected, "prediction": actual,
                      "prediction_index": actual_index, "status": status})
    ocr = artifact.get("ocr")
    return {
        "reference_count": len(gold), "emitted": len(predictions),
        "numeric_rows": sum(magnitude(text) is not None for text in numeric_strings),
        "number_multiset_overlap": number_overlap(gold, numeric_strings),
        "location_coverage": sum(bool(options) for options in located.values()),
        "correct_number_binding": correct["value_and_unit_correct"] + correct["number_correct_unit_wrong"],
        "correct_number_and_unit_binding": correct["value_and_unit_correct"],
        "statuses": dict(correct), "unmatched_prediction_indices": sorted(unmatched), "cells": cells,
        "finish_reason": artifact.get("finish_reason"), "qc_issues": artifact.get("qc_issues"),
        "usage": artifact.get("response", {}).get("usage"),
        "ocr_number_multiset_overlap_upper_bound": (
            number_overlap(gold, (word["text"] for word in ocr["words"])) if ocr else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "image-run", "ocr-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    cases = load(args.cases)
    image_run, ocr_run = (load(directory / "run.json") for directory in (args.image_run, args.ocr_run))
    shared = ("model", "endpoint", "spec_version", "max_tokens", "temperature", "prompt",
              "manifest_sha256", "expected_counts", "chart_ids")
    if any(image_run[k] != ocr_run[k] for k in shared):
        raise ValueError("Runs used different settings")
    if (image_run["ocr_comparison"], ocr_run["ocr_comparison"]) != ("image", "tesseract"):
        raise ValueError("Expected an image run and a Tesseract run")
    if set(image_run["chart_ids"]) != set(cases):
        raise ValueError("Run chart IDs differ from the evaluation cases")
    reports = {}
    for chart, case in cases.items():
        reference = load(args.cases.parent / case["reference"])["observations"]
        image, ocr = (load(directory / f"{chart}.json") for directory in (args.image_run, args.ocr_run))
        for artifact in (image, ocr):
            if (artifact["chart_id"] != chart or artifact["image_sha256"] != case["image_sha256"]
                    or "annotation" not in artifact):
                raise ValueError(f"{chart}: incomplete run or artifact does not match the reference image")
        if any(image[k] != ocr[k] for k in ("prompt", "input_png_sha256")) or not ocr.get("ocr") or image.get("ocr"):
            raise ValueError(f"{chart}: expected identical prompt and image with OCR only in the OCR run")
        reports[chart] = {name: evaluate(reference, artifact, case["dimensions"])
                          for name, artifact in (("image", image), ("image_ocr", ocr))}
    write_json(args.output, reports)
    for chart, arms in reports.items():
        for arm, result in arms.items():
            print(chart, arm, f'{result["correct_number_binding"]}/{result["reference_count"]} correct bindings',
                  f'{result["correct_number_and_unit_binding"]} with correct units')


if __name__ == "__main__":
    main()
