"""Compare first-pass Simple prompts on identical chart images, without enrichment."""

import argparse
import asyncio
from collections import Counter
import hashlib
from html import escape
import json
import os
from pathlib import Path

from raganything_chart import COMMON, PROMPTS, SYSTEM, image_payload, parse_response
from reproduce.chart_pipeline import dump, write


# Restore exactly the optional chart_context instruction in 90d3679.
HISTORICAL = PROMPTS["simple"].replace(
    "Each observation has exactly",
    """You may include chart_context with an entities array of names (strings only).
Copy explicitly named chart-wide entities from titles, subtitles, or source notes,
such as the surveyed population, evaluated dataset, or reporting company.
Keep per-row labels in the observations. Omit unknown names.
Each observation has exactly""", 1)

JOINT = COMMON + """Read the title and subtitle first. Identify WHAT is measured,
including the outcome, comparison or condition that gives the numbers meaning.
Use the relevant panel heading when panels measure different things. A headline
may describe a trend. Do not assign its conclusion to each point.

Return one compact JSON object with chart_context, observations and incomplete.
chart_context must contain title, subtitle, source_note and entities.
Transcribe the title, subtitle and source note from the image. Use null if absent.
entities must be an array of names explicitly applying to the chart as a whole,
such as the surveyed population (including eligibility), evaluated dataset or
organization being measured. Check the source note for the population. Exclude
publishers cited only as sources, row groups, legend entries and answer options.
Use [] when no chart-wide entity is supported.

observations is an array. For each printed reading output exactly five flat fields:
subject: the point-level entity, copied from its row, category, bar or named line.
Keep its own label even when a broader chart-wide entity exists.
metric: state the measured quantity from the title, subtitle or panel in a short
standalone phrase. Preserve the specific outcome, polarity and response option.
A group, legend label, date or unit alone cannot explain what the number measures.
qualifiers: the point's date, additional group or series label and conditions.
Keep each label bound to the correct reading. Use null if absent.
visual: short locator for the mark, including its row and legend or column label.
value: exactly one printed number with its unit as a string.
Before returning, check that each point identifies who or what it concerns and
what was measured, even when read without the chart title. Do not invent labels.
"""

ARMS = {"p1_historical": HISTORICAL, "p2_current": PROMPTS["simple"], "p3_joint": JOINT}


def inspect_response(raw, key, reference):
    """Keep model fields separate from the parser's filtered entity list."""
    try:
        record = parse_response(raw, key, mode="simple")
    except (ValueError, OverflowError) as exc:
        return dict(status="failed", errors=[dict(reason=str(exc))], observations=[]), {}
    native = record["extraction"]
    context = native.get("chart_context")
    entities = context.get("entities") if isinstance(context, dict) else None
    rows = record["observations"]
    expected = reference.get("study_population") or reference.get("population")
    points = native.get("observations")
    stats = dict(
        raw_rows=len(points) if isinstance(points, list) else None,
        raw_chart_context=context,
        subjects=list(dict.fromkeys(r["slots"]["subject"] for r in rows)),
        metrics=list(dict.fromkeys(r["slots"]["metric"] for r in rows)),
        population_exact_match=(isinstance(entities, list) and expected in entities) if expected else None,
        population_reference=expected,
    )
    return record, stats


def review_html(key, image, records):
    parts = [f"<h2>{escape(key)}</h2><img src='{image}' alt='{escape(key)}'><section>"]
    for arm, record, stats in records:
        rows = record["observations"]
        parts.append(f"<article><h3>{arm} · {record['status']} · {len(rows)}</h3>")
        parts.append("<pre>" + escape(dump(stats.get("raw_chart_context"))) + "</pre>")
        if record["errors"]:
            parts.append("<pre>" + escape(dump(record["errors"])) + "</pre>")
        for row in rows:
            slots = row["slots"]
            parts.append("<p><b>" + escape(slots["subject"]) + " · " + escape(slots["value"])
                         + "</b><br>" + escape(slots["metric"]) + "<br><small>"
                         + escape(" | ".join(filter(None, (slots["qualifiers"], slots["visual"]))))
                         + "</small></p>")
        parts.append("</article>")
    return "".join(parts) + "</section>"


async def run(data, work, complete, config):
    paths = [data] if data.is_file() else sorted(
        p for p in data.rglob("*") if p.suffix.lower() in {".png", ".webp", ".jpeg", ".jpg"} and p.is_file())
    if not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("Expected one image per unique filename")
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "manifest.json"
    prompts = {name: prompt + "Context: {}" for name, prompt in ARMS.items()}
    settings = dict(config, system=SYSTEM, prompts=prompts, temperature=0, image_format="jpeg",
                    images={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise ValueError("Images, model or prompts changed. Use a new --work directory.")
    write(manifest, dump(settings))
    references = json.loads(Path(__file__).with_name("chart_simple_v3_context.json").read_text(encoding="utf-8"))
    comparison = {}
    report = ["""<!doctype html><meta charset="utf-8"><title>Simple prompt comparison</title>
<style>body{font:15px/1.5 system-ui;margin:2%;color:#18354b}img{max-width:100%}
section{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1em}
article{overflow-wrap:anywhere}h3{position:sticky;top:0;background:#deefed;padding:8px}
pre{white-space:pre-wrap}p{border-top:1px solid #ccd;padding:6px}small{color:#546678}</style>
<h1>首次读图对照</h1>各列显示模型返回的图级信息和解析后的点。逐项核对测量内容、对象、分组、时间与数值。各列按原顺序展示，行号不代表跨组匹配。"""]
    for path in paths:
        key = path.name
        image = image_payload(path.read_bytes(), "jpeg")
        sha = settings["images"][key]
        ref = references.get(key, {})
        comparison[key] = {}
        records = []
        for arm, prompt in prompts.items():
            directory = work / arm
            directory.mkdir(exist_ok=True)
            cache = directory / (key + ".json")
            if cache.exists():
                saved = json.loads(cache.read_text(encoding="utf-8"))
                if saved["sha256"] != sha or saved["prompt"] != prompt:
                    raise ValueError(f"Inconsistent cache: {cache}")
                raw, finish = saved["raw"], saved["finish_reason"]
            else:
                messages = [dict(role="system", content=SYSTEM), dict(role="user", content=[
                    dict(type="text", text=prompt), dict(type="image_url", image_url=dict(url=image))])]
                raw, finish = await complete(messages)
            record, stats = inspect_response(
                raw + "\n[truncated: increase --max-tokens]" if finish == "length" and raw else raw,
                key, ref if ref.get("image_sha256") == sha else {})
            write(cache, dump(dict(sha256=sha, chart_id=key, prompt=prompt, raw=raw,
                                   finish_reason=finish, record=record)))
            rows = record["observations"]
            readings = Counter(r["slots"]["value"] for r in rows)
            if not records:
                baseline = readings
            records.append((arm, record, stats))
            comparison[key][arm] = dict(stats, status=record["status"], points=len(rows),
                                        readings_equal_p1=readings == baseline if readings and baseline else None,
                                        errors=record["errors"])
            print(key, arm, record["status"], len(rows), "points", flush=True)
        report.append(review_html(key, image, records))
    write(work / "comparison.json", json.dumps(comparison, indent=2, ensure_ascii=False))
    write(work / "review.html", "\n".join(report))
    return comparison


def main():
    from dotenv import load_dotenv

    load_dotenv(".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Image directory or one image")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--model", default=os.getenv("VISION_MODEL"))
    parser.add_argument("--host", default=os.getenv("LLM_BINDING_HOST"))
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()
    if not args.model or not args.host or args.max_tokens < 1:
        parser.error("Provide VISION_MODEL, LLM_BINDING_HOST and a positive token budget")
    asyncio.run(online(args))


async def online(args):
    from openai import AsyncOpenAI

    async with AsyncOpenAI(base_url=args.host, api_key=os.getenv("LLM_BINDING_API_KEY") or "EMPTY",
                           timeout=180, max_retries=1) as client:
        async def complete(messages):
            reply = await client.chat.completions.create(
                model=args.model, messages=messages, temperature=0, max_tokens=args.max_tokens)
            choice = reply.choices[0]
            return choice.message.content, choice.finish_reason

        await run(args.data, args.work, complete,
                  dict(model=args.model, host=args.host, max_tokens=args.max_tokens))


if __name__ == "__main__":
    main()
