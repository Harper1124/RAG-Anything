"""Export aligned chart entities and relations without loading LightRAG."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from raganything_chart.alignment import align_observations
from reproduce.chart_pipeline import dump, write


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as fp:
        for line_no, line in enumerate(fp, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc


def build(input_path, output, *, namespace, aliases=None, image_root=None):
    if output.resolve() == input_path.parent.resolve():
        raise ValueError("--work must differ from the stage-one directory")
    chart_path = input_path.with_name("charts.jsonl")
    charts = {}
    if chart_path.is_file():
        for row in read_jsonl(chart_path):
            chart_id = row["chart_id"]
            if chart_id in charts:
                raise ValueError(f"duplicate chart metadata: {chart_id}")
            charts[chart_id] = {
                k: row.get(k) for k in ("slot_mode", "image", "sha256", "status", "doc_id")
            }
    if image_root is not None and not image_root.is_dir():
        raise ValueError("--image-root must be an existing directory")

    def observations():
        checked_charts = set()
        for row in read_jsonl(input_path):
            chart_id = row["chart_id"]
            if chart_path.is_file() and chart_id not in charts:
                raise ValueError(f"missing chart metadata: {chart_id}")
            if image_root is not None and chart_id not in checked_charts:
                root = image_root.resolve()
                path = (root / chart_id).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f"missing image under --image-root: {chart_id}")
                if chart_id not in charts:
                    charts[chart_id] = dict(slot_mode=row["slot_mode"], image=row["image"])
                chart = charts[chart_id]
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if chart.get("sha256") and chart["sha256"] != sha:
                    raise ValueError(f"image SHA-256 mismatch: {chart_id}")
                chart.update(resolved_image=str(path), sha256=sha)
            checked_charts.add(chart_id)
            yield row

    rules = json.loads(aliases.read_text(encoding="utf-8-sig")) if aliases else []
    if not isinstance(rules, list):
        raise ValueError("--aliases must contain a JSON array")
    result = align_observations(
        observations(), namespace=namespace, aliases=rules, charts=charts,
    )
    entities, relations = result["entities"], result["relations"]
    shared = [entity for entity in entities if len(entity["charts"]) > 1]
    summary = dict(
        namespace=namespace, slot_mode=result["slot_mode"],
        charts_with_relations=len({r["source"]["chart_key"] for r in relations}),
        entities=len(entities), relations=len(relations),
        shared_subjects=sum(e["kind"] == "subject" for e in shared),
        shared_metrics=sum(e["kind"] == "metric" for e in shared),
        candidate_groups=len(result["candidates"]),
        review_flags=dict(Counter(flag for r in relations for flag in r["review_flags"])),
        unused_aliases=result["unused_aliases"],
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("entities", entities), ("relations", relations), ("shared_entities", shared),
        ("alignment_candidates", result["candidates"]),
    ):
        write(output / f"{name}.jsonl", "".join(dump(row) + "\n" for row in rows))
    write(output / "summary.json", dump(summary) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Stage-one observations.jsonl")
    parser.add_argument("--work", type=Path, required=True, help="Separate stage-two output directory")
    parser.add_argument("--namespace", default="chart", help="Corpus identifier used in stable IDs")
    parser.add_argument("--aliases", type=Path, help="Optional reviewed aliases JSON array")
    parser.add_argument("--image-root", type=Path, help="Verify original images under this directory")
    args = parser.parse_args()
    try:
        summary = build(
            args.input, args.work, namespace=args.namespace,
            aliases=args.aliases, image_root=args.image_root,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(1, f"chart_align: {exc}\n")
    print(dump(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
