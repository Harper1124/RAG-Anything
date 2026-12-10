"""Export aligned chart entities and relations without loading LightRAG."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from raganything_chart.alignment import align_observations, label_key
from raganything_chart.chart_graph import build_simple_graph
from raganything_chart.reviewed import reviewed_rows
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


def build(input_path, output, *, namespace, aliases=None, image_root=None, context_path=None,
          reviewed_path=None):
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
    contexts = json.loads(context_path.read_text(encoding="utf-8-sig")) if context_path else {}
    reviewed = json.loads(reviewed_path.read_text(encoding="utf-8-sig")) if reviewed_path else {}
    if not isinstance(reviewed, dict):
        raise ValueError("--reviewed must contain a JSON object keyed by chart_id")
    if not isinstance(contexts, dict):
        raise ValueError("--chart-context must contain a JSON object keyed by chart_id")
    for chart_id, context in contexts.items():
        if not isinstance(context, dict):
            raise ValueError(f"invalid chart context for {chart_id}")
        for name in ("population", "metric", "default_answer", "group_scope", "review_reason", "topic"):
            if name in context and (not isinstance(context[name], str) or not context[name].strip()):
                raise ValueError(f"context {name} must be nonempty text for {chart_id}")
        if context.get("subject_role") not in (None, "group", "answer"):
            raise ValueError(f"invalid subject_role for {chart_id}")
        if context.get("subject_type") not in (None, "Population", "Organization", "Model", "ComparisonTarget"):
            raise ValueError(f"invalid subject_type for {chart_id}")
        answers = context.get("answers", {})
        if not isinstance(answers, dict) or not all(isinstance(v, str) and v.strip() for v in answers.values()):
            raise ValueError(f"invalid answers for {chart_id}")
        context["answers"] = {label_key(key): value for key, value in answers.items()}

    def check_source(chart_id, mode, image):
        if image_root is not None:
            root = image_root.resolve()
            path = (root / chart_id).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"missing image under --image-root: {chart_id}")
            chart = charts.setdefault(chart_id, dict(slot_mode=mode, image=image))
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if chart.get("sha256") and chart["sha256"] != sha:
                raise ValueError(f"image SHA-256 mismatch: {chart_id}")
            chart.update(resolved_image=str(path), sha256=sha)
        if mode == "simple":
            expected = contexts.get(chart_id, {}).get("image_sha256")
            if expected and charts.get(chart_id, {}).get("sha256") != expected:
                raise ValueError(f"chart context does not match image SHA-256: {chart_id}")

    def observations():
        checked_charts = set()
        for row in read_jsonl(input_path):
            if "reviewed_roles" in row:
                raise ValueError("reviewed observations must be supplied through --reviewed")
            chart_id = row["chart_id"]
            if chart_path.is_file() and chart_id not in charts:
                raise ValueError(f"missing chart metadata: {chart_id}")
            if chart_id not in checked_charts:
                check_source(chart_id, row["slot_mode"], row["image"])
                checked_charts.add(chart_id)
            yield row
        for chart_id, chart in charts.items():
            if chart_id not in checked_charts and chart["slot_mode"] == "simple":
                check_source(chart_id, chart["slot_mode"], chart["image"])
        yield from reviewed_rows(reviewed, charts)

    rules = json.loads(aliases.read_text(encoding="utf-8-sig")) if aliases else []
    if not isinstance(rules, list):
        raise ValueError("--aliases must contain a JSON array")
    result = align_observations(
        observations(), namespace=namespace, aliases=rules, charts=charts, contexts=contexts,
    )
    entities, relations = result["entities"], result["relations"]
    graph_edges = []
    if result["slot_mode"] == "simple" or (
        result["slot_mode"] is None and charts and all(c["slot_mode"] == "simple" for c in charts.values())
    ):
        entities, graph_edges = build_simple_graph(
            result, namespace=namespace, charts=charts, contexts=contexts,
        )
    shared = [entity for entity in entities if len(entity["charts"]) > 1]
    summary = dict(
        namespace=namespace, slot_mode=result["slot_mode"],
        charts_with_relations=len({r["source"]["chart_key"] for r in relations}),
        entities=len(entities), relations=len(relations),
        entity_types=dict(Counter(e.get("entity_type", e["kind"]) for e in entities)),
        graph_edges=len(graph_edges),
        input_observations=len(relations) + len(result["unresolved"]),
        unresolved_observations=len(result["unresolved"]),
        shared_subjects=sum(e["kind"] == "subject" for e in shared),
        shared_metrics=sum(e["kind"] == "metric" for e in shared),
        shared_answer_categories=sum(e["kind"] == "answer_category" for e in shared),
        shared_respondent_groups=sum(e["kind"] == "respondent_group" for e in shared),
        shared_topics=sum(e["kind"] == "topic" for e in shared),
        chart_context=str(context_path) if context_path else None,
        reviewed_relations=sum(r["source"].get("extraction_origin") ==
                               "reviewed_image_transcription" for r in relations),
        candidate_groups=len(result["candidates"]),
        review_flags=dict(Counter(flag for r in relations for flag in r["review_flags"])),
        unused_aliases=result["unused_aliases"],
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("entities", entities), ("relations", relations), ("shared_entities", shared),
        ("alignment_candidates", result["candidates"]),
        ("unresolved_observations", result["unresolved"]),
        ("graph_edges", graph_edges),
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
    parser.add_argument("--chart-context", type=Path, help="Reviewed chart metadata for Simple mode")
    parser.add_argument("--reviewed", type=Path, help="Image-verified observations to add")
    args = parser.parse_args()
    try:
        summary = build(
            args.input, args.work, namespace=args.namespace,
            aliases=args.aliases, image_root=args.image_root, context_path=args.chart_context,
            reviewed_path=args.reviewed,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(1, f"chart_align: {exc}\n")
    print(dump(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
