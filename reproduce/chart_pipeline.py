"""Extract chart assertions without loading LightRAG or building an index."""

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from raganything_chart import (
    MODES, PROMPTS, SYSTEM, TABLE_RETRY, VERSION, digest, extract, parse_response, slot_mode,
)


def write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def report(record):
    reasons = Counter(error["reason"] for error in record["errors"])
    detail = " | ".join(f"{reason[:220]} (x{count})" for reason, count in reasons.most_common(2))
    print(record["chart_id"], record["status"], len(record["observations"]), detail, flush=True)


def matching_caches(work, manifest):
    for path in sorted((work / "cache").glob("*.json")):
        cache = json.loads(path.read_text(encoding="utf-8"))
        record = cache["record"]
        key = record["chart_id"]
        if path.stem != digest([manifest, key, record["sha256"]]):
            continue
        yield cache


def diagnose(work, limit):
    """Inspect cached requests even if the extraction batch was interrupted."""
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    found = 0
    for cache in matching_caches(work, manifest):
        record = cache["record"]
        key = record["chart_id"]
        if record["status"] == "ok":
            continue
        report(record)
        print("Cached responses:", len(cache["raw"]))
        for attempt, raw in enumerate(cache["raw"], 1):
            try:
                rebuilt = parse_response(raw, key, mode=manifest["slot_mode"])
            except ValueError as exc:
                print(f"Attempt {attempt}: {exc}")
            else:
                print(f"Attempt {attempt} reparsed:", end=" ")
                report(rebuilt)
            if isinstance(raw, str):
                print("Preview:", repr(raw[:600]), "...", repr(raw[-120:]) if len(raw) > 600 else "")
        found += 1
        if limit and found >= limit:
            break
    if not found:
        print("No failed or partial charts found for this manifest.")
    return 0


def export(work, records):
    def lines(name, items):
        write(work / name, "".join(dump(item) + "\n" for item in items))

    lines("charts.jsonl", records)
    lines("observations.jsonl", (
        dict(chart_id=r["chart_id"], image=r["image"], slot_mode=r["slot_mode"], **row)
        for r in records for row in r["observations"]
    ))
    lines("errors.jsonl", (
        dict(chart_id=r["chart_id"], **err)
        for r in records for err in r["errors"]
    ))
    counts = Counter(r["status"] for r in records)
    summary = dict(slot_mode=records[0]["slot_mode"], charts=len(records), observations=sum(
        len(r["observations"]) for r in records), **counts)
    write(work / "summary.json", dump(summary))
    print(dump(summary))
    return int(bool(counts["failed"]))


def offline(work, replay):
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("slot_mode") not in MODES or manifest.get("schema") != VERSION:
        raise ValueError("Incompatible chart schema. Run extract with a new --work directory.")
    mode = manifest["slot_mode"]
    records = []
    charts = work / "charts.jsonl"
    if replay and not charts.exists():
        print("Interrupted run: recovering available cached charts only.")
        inputs = sorted((c["record"] for c in matching_caches(work, manifest)),
                        key=lambda r: r["chart_id"])
    else:
        inputs = map(json.loads, charts.read_text(encoding="utf-8").splitlines())
    for record in inputs:
        key = record["chart_id"]
        if record.get("schema_version") != VERSION or record.get("slot_mode") != mode:
            raise ValueError("Incompatible chart schema. Run extract with a new --work directory.")
        cache = json.loads((work / record["cache"]).read_text(encoding="utf-8"))
        if (cache["record"]["slot_mode"] != mode or cache["record"]["chart_id"] != key
                or cache["record"]["sha256"] != record["sha256"]):
            raise ValueError(f"Wrong cache for {key}")
        choices = []
        parse_errors = []
        for raw in cache["raw"]:
            try:
                choices.append(parse_response(raw, key, mode=mode))
            except ValueError as exc:
                parse_errors.append({"reason": str(exc)})
        if choices:
            rebuilt = max(choices, key=lambda r: (r["status"] == "ok", len(r["observations"])))
            if replay:
                record.update(rebuilt)
            elif any(rebuilt[field] != record.get(field) for field in ("observations", "extraction")):
                raise ValueError(f"Invalid assertion in {key}")
        elif record["observations"]:
            raise ValueError(f"Missing raw response for {key}")
        elif replay and parse_errors:
            record["errors"] = parse_errors
        if replay:
            report(record)
        expected = "failed" if not record["observations"] else "partial" if record["errors"] else "ok"
        if record["status"] != expected or record["schema_version"] != VERSION:
            raise ValueError(f"Invalid status or schema in {key}")
        records.append(record)
    if not records or len({r["chart_id"] for r in records}) != len(records):
        raise ValueError("Empty export or duplicate chart IDs")
    if replay:
        return export(work, records)
    print(f"Validated {len(records)} charts; failed={sum(r['status']=='failed' for r in records)}")
    return int(any(r["status"] == "failed" for r in records))


def compare(work, other):
    """Pair the same input images for human review, including failed extractions."""
    runs = {}
    for path in (work, other):
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        mode = manifest.get("slot_mode")
        if mode not in MODES or mode in runs or manifest.get("schema") != VERSION:
            raise ValueError("Use one simple and one hierarchical run of the current schema")
        records = {}
        for line in (path / "charts.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["chart_id"]
            if key in records or row["slot_mode"] != mode:
                raise ValueError(f"Duplicate chart or inconsistent slot mode: {key}")
            records[key] = row
        runs[mode] = records
    if not runs["simple"] or runs["simple"].keys() != runs["hierarchical"].keys():
        raise ValueError("Both runs must use the same nonempty chart set and --limit")
    for key in sorted(runs["simple"]):
        if runs["simple"][key]["sha256"] != runs["hierarchical"][key]["sha256"]:
            raise ValueError(f"Different source image for {key}")
        pair = {"chart_id": key, "image": runs["simple"][key]["image"]}
        for mode in MODES:
            row = runs[mode][key]
            pair[mode] = dict(status=row["status"], count=len(row["observations"]),
                              errors=dict(Counter(e["reason"] for e in row["errors"])),
                              table_retry="panels" in (row.get("extraction") or {}),
                              assertions=[obs["assertion"] for obs in row["observations"]])
        print(dump(pair))
    return 0


async def run(args, vision):
    source = args.data.resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    root = source.parent if source.is_file() else source
    paths = [source] if source.is_file() else sorted(
        p for p in source.rglob("*") if p.is_file()
        and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if not paths:
        raise ValueError("No PNG/JPEG/WebP images found")
    work = args.work
    mode = slot_mode(getattr(args, "slot_mode", None))
    manifest = work / "manifest.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing.get("slot_mode") != mode or existing.get("schema") != VERSION:
            raise ValueError("Different slot mode or legacy schema. Use a separate --work directory.")
    (work / "cache").mkdir(parents=True, exist_ok=True)
    config = dict(model=args.model, host=args.host, max_tokens=args.max_tokens,
                  image_format=args.image_format, image_encoder="rgb-v1",
                  slot_mode=mode, schema=VERSION, prompt=digest([SYSTEM, PROMPTS[mode], TABLE_RETRY]),
                  retries=args.retries,
                  root=str(root))
    write(work / "manifest.json", dump(config))
    records = []
    for path in paths[:args.limit]:
        key = path.relative_to(root).as_posix()
        raw = []
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rel = f"cache/{digest([config, key, sha])}.json"
        cache = work / rel
        record = None
        if cache.exists() and not args.force:
            old = json.loads(cache.read_text(encoding="utf-8"))["record"]
            if old["status"] == "ok" or (
                    old["status"] == "partial" and not args.retry_partial):
                record = old
        if record is None:
            try:
                record = await extract(data, key, vision, retries=args.retries, log=raw,
                                       image_format=args.image_format, mode=mode)
            except Exception as exc:
                record = dict(schema_version=VERSION, chart_id=key, slot_mode=mode, status="failed",
                              observations=[], errors=[{"reason": f"{type(exc).__name__}: {exc}"[:500]}])
            record.update(image=str(path), sha256=sha, cache=rel)
            write(cache, dump(dict(record=record, raw=raw)))
        report(record)
        records.append(record)
    return export(work, records)


async def online(args):
    from openai import AsyncOpenAI

    async with AsyncOpenAI(base_url=args.host, api_key=os.getenv("LLM_BINDING_API_KEY") or "EMPTY",
                           timeout=180, max_retries=1) as client:
        async def vision(prompt, *, messages):
            reply = await client.chat.completions.create(
                model=args.model, messages=messages, temperature=0,
                max_tokens=args.max_tokens,
            )
            choice = reply.choices[0]
            if choice.finish_reason == "length":
                # Keep the original response for diagnosis, never accept truncated JSON.
                return (choice.message.content or "") + "\n[truncated: increase --max-tokens]"
            return choice.message.content

        return await run(args, vision)


def main():
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(".env", override=False)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "validate", "replay", "compare", "diagnose"])
    parser.add_argument("--data", type=Path, help="one chart or a directory of charts")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--other-work", type=Path, help="Second experiment for compare")
    parser.add_argument("--model", default=os.getenv("VISION_MODEL"))
    parser.add_argument("--host", default=os.getenv("LLM_BINDING_HOST"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--slot-mode", choices=MODES, help="Override CHART_SLOT_MODE for extract")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--image-format", choices=["auto", "png", "jpeg"], default="auto",
                        help="Wire format. Auto converts WebP to PNG and keeps JPEG.")
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--retry-partial", action="store_true")
    args = parser.parse_args()
    if args.stage == "diagnose":
        return diagnose(args.work, args.limit)
    if args.stage == "compare":
        if not args.other_work:
            parser.error("compare requires --other-work")
        return compare(args.work, args.other_work)
    if args.stage != "extract":
        return offline(args.work, args.stage == "replay")
    if not args.data or not args.host or not args.model:
        parser.error("extract requires --data, --host and --model (or LLM_BINDING_HOST and VISION_MODEL)")
    if args.retries < 0 or args.max_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid retries, max-tokens or limit")
    return asyncio.run(online(args))


if __name__ == "__main__":
    raise SystemExit(main())
