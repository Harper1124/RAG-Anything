"""Generate teacher drafts, validate review records, and export approved SFT data."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from reproduce.chart_observation_eval import location, parse_output, read_jsonl, valid_output, write_json

SPEC_VERSION = "chart-five-fields-v1"
SFT_PROMPT = """Extract the chart's printed observations and return only a JSON object with
"observations" (an array of five-field objects) and "incomplete" (boolean).
Each observation must use string fields subject, metric, qualifiers, visual, and value.
Use the primary row, category, or tracked entity as subject. Use the full measurement
from the title, subtitle, axes or panel header, plus the legend series or response group,
as metric. Use qualifiers for time, relevant conditions, and panel disambiguation.
Describe the actual mark and printed color in visual. Use an empty string for an
inapplicable qualifier or visual mark. Keep one scalar printed value and its unit per
observation. Include printed primary totals and components, time points and panels.
Do not infer values from shapes or ticks. Omit secondary arithmetic difference columns,
axis ticks, margins of error and sample sizes. Mark incomplete if an in-scope label
or its binding cannot be verified. Preserve the chart's language and reading order."""
CHECKS = frozenset(("coverage", "numeric_units", "object_binding", "visual_binding", "measurement_semantics"))


def image_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_review(record, manifest):
    chart = manifest["chart_id"]
    if (record.get("spec_version"), record.get("image_sha256"), record.get("status")) != (
        SPEC_VERSION, manifest["sha256"], "approved"
    ):
        raise ValueError(f"{chart}: specification, image revision, or approval mismatch")
    output = record.get("annotation")
    if not valid_output(output) or output["incomplete"] or not output["observations"]:
        raise ValueError(f"{chart}: expected complete, nonempty five-field annotations")
    observations = output["observations"]
    if len({location(row) for row in observations}) != len(observations):
        raise ValueError(f"{chart}: duplicate point identities")
    sources = record.get("point_sources", [])
    if len(sources) != len(observations):
        raise ValueError(f"{chart}: source list must align with observations")
    for point in sources:
        if not isinstance(point, list) or not any(item.get("kind") == "image" for item in point):
            raise ValueError(f"{chart}: each point needs a verified image locator")
        if any(not all(str(item.get(key, "")).strip() for key in ("kind", "ref", "locator")) for item in point):
            raise ValueError(f"{chart}: each source needs kind, ref and locator")
        if manifest["split"] in {"validation", "test"} and any(item["kind"] != "image" for item in point):
            raise ValueError(f"{chart}: holdout annotation must be independently image-grounded")
    drafts = record.get("draft_refs")
    if not isinstance(drafts, list) or any(not isinstance(ref, str) or not ref.strip() for ref in drafts):
        raise ValueError(f"{chart}: retain draft references or explicitly record an empty list")
    if manifest["split"] in {"validation", "test"} and drafts:
        raise ValueError(f"{chart}: holdout annotation must be independent of teacher drafts")
    reviewers = set()
    for review in record.get("reviews", []):
        reviewer = review.get("reviewer_id", "").strip()
        checks = review.get("checks", {})
        if (not reviewer or review.get("decision") != "approved" or checks.keys() != CHECKS
                or any(value is not True for value in checks.values())):
            raise ValueError(f"{chart}: invalid review record")
        reviewed_at = datetime.fromisoformat(review.get("reviewed_at", ""))
        if reviewed_at.tzinfo is None:
            raise ValueError(f"{chart}: review timestamp needs a time zone")
        reviewers.add(reviewer)
    required = 2 if manifest["split"] != "train" or manifest["difficulty"] == "high" else 1
    if len(reviewers) < required:
        raise ValueError(f"{chart}: needs {required} distinct approving reviewers")
    return output


def export(args):
    rows = read_jsonl(args.manifest)
    manifest = {row["chart_id"]: row for row in rows}
    if len(manifest) != len(rows):
        raise ValueError("Duplicate chart in split manifest")
    allowed = {key for key, row in manifest.items() if row["split"] in {"train", "validation", "test"}
               and (not args.pilot or row["split"] != "train" or row["pilot"])}
    batches = {split: [] for split in ("train", "validation", "test")}
    doc_splits = {}
    hashes = set()
    for chart in sorted(allowed):
        row = manifest[chart]
        doc, split, sha = (row[key] for key in ("document_id", "split", "sha256"))
        if doc_splits.setdefault(doc, split) != split or sha in hashes:
            raise ValueError(f"Document leakage or duplicate image: {chart}")
        hashes.add(sha)
    seen = set()
    for record in read_jsonl(args.reviews):
        chart = record["chart_id"]
        if chart in seen or chart not in allowed:
            raise ValueError(f"Review outside the export selection or duplicate revision: {chart}")
        seen.add(chart)
        row = manifest[chart]
        annotation = validate_review(record, row)
        if image_sha(args.root / row["image"]) != row["sha256"]:
            raise ValueError(f"{chart}: image digest changed")
        batches[row["split"]].append({
            "chart_id": chart,
            "images": [row["image"]],
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SFT_PROMPT}]},
                {"role": "assistant", "content": [{"type": "text", "text": json.dumps(annotation, ensure_ascii=False)}]},
            ],
        })
    if seen != allowed:
        missing = sorted(allowed - seen)
        raise ValueError(f"{len(missing)} charts lack approved reviews, including {', '.join(missing[:5])}")
    args.output.mkdir(exist_ok=False)
    for split, items in batches.items():
        with (args.output / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    write_json(args.output / "export_manifest.json", {
        "spec_version": SPEC_VERSION, "split_manifest_sha256": image_sha(args.manifest),
        "review_manifest_sha256": image_sha(args.reviews),
        "sizes": {split: len(items) for split, items in batches.items()},
    })


def image_url(path):
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        rgba = ImageOps.exif_transpose(img).convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    with BytesIO() as buffer:
        rgb.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def teacher(args):
    rows = [row for row in read_jsonl(args.manifest) if row["split"] == "train"
            and (not args.pilot or row["pilot"])]
    if args.chart:
        rows = [row for row in rows if row["chart_id"] in args.chart]
        if {row["chart_id"] for row in rows} != set(args.chart):
            raise ValueError("Explicit charts must belong to the selected training pool")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("Limit must be positive")
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No training images selected for teacher drafts")
    args.output.mkdir(exist_ok=False)
    run = {
        "model": args.model, "endpoint": args.endpoint, "spec_version": SPEC_VERSION,
        "max_tokens": args.max_tokens, "temperature": 0, "image_encoding": "png-rgb",
        "prompt": SFT_PROMPT, "manifest_sha256": image_sha(args.manifest),
        "chart_ids": [row["chart_id"] for row in rows],
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(args.output / "run.json", run)
    summary = {}
    for row in rows:
        chart = row["chart_id"]
        path = args.root / row["image"]
        if image_sha(path) != row["sha256"]:
            raise ValueError(f"{chart}: image digest changed")
        payload = {
            "model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_url(path)}},
                {"type": "text", "text": SFT_PROMPT},
            ]}],
        }
        request = Request(args.endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        artifact = {"chart_id": chart, "image_sha256": row["sha256"], "status": "draft", "run": "run.json"}
        try:
            with urlopen(request, timeout=args.timeout) as reply:
                artifact["response"] = json.load(reply)
            choice = artifact["response"]["choices"][0]
            try:
                parsed = parse_output(choice["message"]["content"])
            except (ValueError, TypeError):
                parsed = None
            artifact.update(annotation=parsed, finish_reason=choice.get("finish_reason"))
            artifact["qc_pass"] = (
                choice.get("finish_reason") == "stop" and valid_output(parsed) and not parsed["incomplete"]
                and bool(parsed["observations"])
                and len({location(point) for point in parsed["observations"]}) == len(parsed["observations"])
            )
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as error:
            artifact.update(status="error", error=str(error), qc_pass=False)
        write_json(args.output / f"{chart}.json", artifact)
        summary[chart] = artifact["qc_pass"]
    write_json(args.output / "summary.json", {"structural_pass": summary})
    if not all(summary.values()):
        raise SystemExit("Some drafts require repair or retry. Per-chart artifacts were saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    draft = subcommands.add_parser("teacher")
    approved = subcommands.add_parser("export")
    for command in (draft, approved):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--root", type=Path, default=Path.cwd())
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--pilot", action="store_true")
    draft.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    draft.add_argument("--model", required=True)
    draft.add_argument("--chart", action="append", metavar="CHART_ID")
    draft.add_argument("--limit", type=int)
    draft.add_argument("--max-tokens", type=int, default=8192)
    draft.add_argument("--timeout", type=int, default=300)
    approved.add_argument("--reviews", type=Path, required=True)
    args = parser.parse_args()
    (teacher if args.command == "teacher" else export)(args)


if __name__ == "__main__":
    main()
