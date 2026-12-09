"""Extract chart assertions without loading LightRAG or building an index."""

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from raganything_chart import (
    PROMPT, SYSTEM, VERSION, assertion, digest, extract, normalize, observation_id,
    parse_response,
)


def write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def export(work, records):
    def lines(name, items):
        write(work / name, "".join(dump(item) + "\n" for item in items))

    lines("charts.jsonl", records)
    lines("observations.jsonl", (
        dict(chart_id=r["chart_id"], image=r["image"], **row)
        for r in records for row in r["observations"]
    ))
    lines("errors.jsonl", (
        dict(chart_id=r["chart_id"], **err)
        for r in records for err in r["errors"]
    ))
    counts = Counter(r["status"] for r in records)
    summary = dict(charts=len(records), observations=sum(
        len(r["observations"]) for r in records), **counts)
    write(work / "summary.json", dump(summary))
    print(dump(summary))
    return int(bool(counts["failed"]))


def offline(work, replay):
    records = []
    for line in (work / "charts.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key = record["chart_id"]
        if record.get("schema_version") != VERSION:
            raise ValueError("Incompatible chart schema. Run extract with a new --work directory.")
        if replay:
            cache = json.loads((work / record["cache"]).read_text(encoding="utf-8"))
            choices = []
            for raw in cache["raw"]:
                try:
                    choices.append(parse_response(raw, key))
                except ValueError:
                    continue
            if choices:
                record.update(max(choices, key=lambda r: (
                    r["status"] == "ok", len(r["observations"]))))
        seen = set()
        for obs in record["observations"]:
            slots = normalize(obs["slots"])
            oid = observation_id(key, slots)
            if (slots["source"]["chart_id"] != key or obs["obs_id"] != oid
                    or oid in seen or slots != obs["slots"]
                    or assertion(slots) != obs["assertion"]):
                raise ValueError(f"Invalid assertion in {key}")
            seen.add(oid)
        expected = "failed" if not seen else "partial" if record["errors"] else "ok"
        if record["status"] != expected or record["schema_version"] != VERSION:
            raise ValueError(f"Invalid status or schema in {key}")
        records.append(record)
    if not records or len({r["chart_id"] for r in records}) != len(records):
        raise ValueError("Empty export or duplicate chart IDs")
    if replay:
        return export(work, records)
    print(f"Validated {len(records)} charts; failed={sum(r['status']=='failed' for r in records)}")
    return int(any(r["status"] == "failed" for r in records))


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
    (work / "cache").mkdir(parents=True, exist_ok=True)
    config = dict(model=args.model, host=args.host, max_tokens=args.max_tokens,
                  image_format=args.image_format, image_encoder="rgb-v1",
                  schema=VERSION, prompt=digest([SYSTEM, PROMPT]), root=str(root))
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
                                       image_format=args.image_format)
            except Exception as exc:
                record = dict(schema_version=VERSION, chart_id=key, status="failed",
                              observations=[], errors=[{"reason": f"{type(exc).__name__}: {exc}"[:500]}])
            record.update(image=str(path), sha256=sha, cache=rel)
            write(cache, dump(dict(record=record, raw=raw)))
        print(key, record["status"], len(record["observations"]), flush=True)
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
    parser.add_argument("stage", choices=["extract", "validate", "replay"])
    parser.add_argument("--data", type=Path, help="one chart or a directory of charts")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", default=os.getenv("VISION_MODEL"))
    parser.add_argument("--host", default=os.getenv("LLM_BINDING_HOST"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--image-format", choices=["auto", "png", "jpeg"], default="auto",
                        help="Wire format. Auto converts WebP to PNG and keeps JPEG.")
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--retry-partial", action="store_true")
    args = parser.parse_args()
    if args.stage != "extract":
        return offline(args.work, args.stage == "replay")
    if not args.data or not args.host or not args.model:
        parser.error("extract requires --data, --host and --model (or LLM_BINDING_HOST and VISION_MODEL)")
    if args.retries < 0 or args.max_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid retries, max-tokens or limit")
    return asyncio.run(online(args))


if __name__ == "__main__":
    raise SystemExit(main())
