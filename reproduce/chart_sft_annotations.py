"""Generate teacher drafts, validate review records, and export approved SFT data."""

import argparse
import base64
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen

from reproduce.chart_observation_eval import location, parse_output, read_jsonl, valid_output, write_json

SPEC_VERSION = "chart-five-fields-v1"
SFT_PROMPT = """Extract the chart's printed observations and return only a JSON object with
"observations" (an array of five-field objects) and "incomplete" (boolean).
Each observation must use string fields subject, metric, qualifiers, visual, and value.
Read the title, subtitle, axis labels, legend, and footnotes before assigning roles.
Use the population that answers a survey as subject if the printed categories are
response options and there is no separate row population. When rows identify distinct
populations or objects, use the row population or object as subject. For a distribution
of one measured attribute, use that attribute and its population as subject, the bin
as metric, and the observation period as qualifiers. For other charts, use the full
measurement and the response group or series as metric. Use qualifiers for relevant
time periods, conditions, and panel disambiguation. Assign dates to individual points
only if the chart identifies that association.
Describe the actual mark and printed color in visual. Use an empty string for an
inapplicable qualifier or visual mark. Keep one scalar printed value and its unit per
observation. Include printed primary totals and components, time points and panels.
Do not infer values from shapes or ticks. Omit secondary arithmetic difference columns,
axis ticks, margins of error and sample sizes. Mark incomplete if an in-scope label
or its binding cannot be verified. For dense charts, inventory every panel, every
row, and every legend category, including those whose visual order varies by row.
Then enumerate every printed cell, even if it is a minority response. Traverse every
row and panel before setting incomplete to false. Leave out unlabelled segments.
Preserve the chart's language and reading order."""
OCR_INSTRUCTION = (
    "If an OCR transcript is attached, treat it as fallible evidence. Use coordinates to locate text "
    "and verify each reading, legend binding, and unit against the image. "
    "Each printed in-scope reading yields one observation, even when the same number occurs elsewhere. "
    "Axis ticks, footnote numbers, and unlabelled marks are not readings."
)
CHECKS = frozenset(("coverage", "numeric_units", "object_binding", "visual_binding", "measurement_semantics"))
JSON_FENCE = re.compile(r"```(?:json)?[^\S\r\n]*\r?\n(.*?)\r?\n```", re.I | re.S)


def assess_teacher_response(response, expected_count=None):
    choice = response["choices"][0]
    content = choice["message"]["content"]
    fenced = JSON_FENCE.fullmatch(content.strip()) if isinstance(content, str) else None
    try:
        annotation = parse_output(fenced[1] if fenced else content)
    except (ValueError, TypeError):
        annotation = None
    valid = valid_output(annotation)
    raw_rows = annotation.get("observations") if isinstance(annotation, dict) else None
    observation_count = len(raw_rows) if isinstance(raw_rows, list) else 0
    rows = annotation["observations"] if valid else []
    issues = []
    if choice.get("finish_reason") != "stop":
        issues.append("unexpected_finish")
    if not valid:
        issues.append("invalid_annotation")
    elif annotation["incomplete"] or not rows:
        issues.append("incomplete_annotation")
    if len({location(row) for row in rows}) != len(rows):
        issues.append("duplicate_location")
    if expected_count is not None and observation_count != expected_count:
        issues.append("unexpected_observation_count")
    return dict(annotation=annotation, finish_reason=choice.get("finish_reason"),
                json_fence_removed=fenced is not None, observation_count=observation_count,
                expected_count=expected_count, qc_issues=issues, qc_pass=not issues)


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


def image_png(path):
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        rgba = ImageOps.exif_transpose(img).convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    with BytesIO() as buffer:
        rgb.save(buffer, format="PNG")
        return buffer.getvalue()


def ocr_words(tsv, width, height, scale):
    words = []
    for row in csv.DictReader(StringIO(tsv), delimiter="\t"):
        if row["level"] != "5" or not row["text"].strip():
            continue
        x, y, w, h = (int(row[field]) for field in ("left", "top", "width", "height"))
        words.append({
            "text": row["text"].strip(),
            "bbox": [round(x / scale), round(y / scale),
                     min(width, round((x + w) / scale)), min(height, round((y + h) / scale))],
            "confidence": round(float(row["conf"]), 1),
        })
    return words


def chart_ocr(png, executable):
    from PIL import Image

    scale = 2
    with Image.open(BytesIO(png)) as image, BytesIO() as enlarged:
        width, height = image.size
        image.resize((width * scale, height * scale), Image.Resampling.LANCZOS).save(enlarged, "PNG")
        result = subprocess.run(
            [executable, "stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"],
            input=enlarged.getvalue(), capture_output=True, timeout=120, check=True,
        )
    tsv = result.stdout.decode("utf-8")
    words = ocr_words(tsv, width, height, scale)
    if not words:
        raise ValueError("Tesseract returned no text")
    return {"width": width, "height": height, "scale": scale, "words": words, "raw_tsv": tsv}


def ocr_transcript(ocr):
    lines = [
        f'OCR word boxes in original image pixels, top-left origin, image {ocr["width"]}x{ocr["height"]}.',
        "Each line gives left,top,right,bottom and recognized text.",
    ]
    # Compact coordinate lines leave room for the full observation JSON.
    lines.extend(",".join(map(str, w["bbox"])) + " " + json.dumps(w["text"], ensure_ascii=False)
                 for w in ocr["words"])
    return "\n".join(lines)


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
    counts_path = getattr(args, "expected_counts", None)
    counts = parse_output(counts_path.read_text(encoding="utf-8-sig")) if counts_path else {}
    if not isinstance(counts, dict) or any(type(count) is not int or count < 1 for count in counts.values()):
        raise ValueError("Expected counts must be a JSON object mapping chart IDs to positive integers")
    compare_ocr = getattr(args, "ocr_comparison", None)
    base_prompt = SFT_PROMPT + ("\n" + OCR_INSTRUCTION if compare_ocr else "")
    executable = getattr(args, "tesseract", "tesseract")
    ocr_version = None
    if compare_ocr == "tesseract":
        ocr_version = subprocess.check_output([executable, "--version"], timeout=20).decode().splitlines()[0]
    args.output.mkdir(exist_ok=False)
    run = {
        "model": args.model, "endpoint": args.endpoint, "spec_version": SPEC_VERSION,
        "max_tokens": args.max_tokens, "temperature": 0, "image_encoding": "png-rgb",
        "prompt": base_prompt, "manifest_sha256": image_sha(args.manifest), "expected_counts": counts,
        "ocr_comparison": compare_ocr, "ocr_engine_version": ocr_version,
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
        expected = counts.get(chart)
        prompt = base_prompt
        if expected is not None:
            prompt += (f" An independent visual inventory found {expected} printed in-scope observations. "
                       "Cross-check coverage and mark incomplete if you cannot verify all of them.")
        artifact = {"chart_id": chart, "image_sha256": row["sha256"], "status": "draft", "run": "run.json"}
        try:
            png = image_png(path)
            artifact.update(prompt=prompt, input_png_sha256=hashlib.sha256(png).hexdigest())
            content = [
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
                }},
                {"type": "text", "text": prompt},
            ]
            if compare_ocr == "tesseract":
                artifact["ocr"] = chart_ocr(png, executable)
                content[1]["text"] += "\n\n" + ocr_transcript(artifact["ocr"])
            payload = {"model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                       "messages": [{"role": "user", "content": content}]}
            request = Request(args.endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            with urlopen(request, timeout=args.timeout) as reply:
                artifact["response"] = json.load(reply)
            artifact.update(assess_teacher_response(artifact["response"], expected))
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError) as error:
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
    draft.add_argument("--expected-counts", type=Path, help="Optional independently inventoried printed counts")
    draft.add_argument("--ocr-comparison", choices=("image", "tesseract"))
    draft.add_argument("--tesseract", default="tesseract", help="Path to the Tesseract OCR executable")
    draft.add_argument("--max-tokens", type=int, default=8192)
    draft.add_argument("--timeout", type=int, default=300)
    approved.add_argument("--reviews", type=Path, required=True)
    args = parser.parse_args()
    (teacher if args.command == "teacher" else export)(args)


if __name__ == "__main__":
    main()
