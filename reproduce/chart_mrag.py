"""Chart-MRAG benchmark CLI. See CHART_MRAG.md for server setup."""
import argparse
import asyncio
import base64
import hashlib
import json
import mimetypes
import os
import random
import re
import sqlite3
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit


def read_corpus(root):
    images = defaultdict(list)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            images[path.name].append(path.resolve())
    corpus = {}
    for kind in ("chart", "text"):
        with (root / f"{kind}_corpus.jsonl").open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["id"]
                if key in corpus:
                    raise ValueError(f"Duplicate corpus ID: {key}")
                if kind == "chart":
                    name = Path(row["chart"]).name
                    if len(images[name]) != 1:
                        raise ValueError(f"Expected one extracted image for {key}: {name}")
                    block = {"type": "image", "img_path": str(images[name][0])}
                    if os.getenv("ENABLE_CHART_PROCESSING", "").lower() == "true":
                        block.update(is_chart=True, chart_id=key)
                else:
                    if not row["text"].strip():
                        raise ValueError(f"Empty paragraph: {key}")
                    block = {"type": "text", "text": row["text"]}
                corpus[key] = dict(block, page_idx=0)
    if not images or not corpus:
        raise ValueError("Empty corpus or missing extracted images")
    return corpus


def questions(root, gold=False):
    from datasets import Dataset

    columns = ["id", "query"]
    if gold:
        columns += ["gt_keypoints", "gt_answer"]
    rows = {}
    for shard in sorted((root / "data").glob("*.arrow")):
        for row in Dataset.from_file(str(shard)).select_columns(columns):
            key = row["id"]
            if key in rows:
                raise ValueError(f"Duplicate question ID: {key}")
            rows[key] = row
    if not rows:
        raise ValueError(f"No questions found under {root}/data")
    return rows


def get_points(row):
    points = row["gt_keypoints"]
    if isinstance(points, str):
        points = json.loads(points)
    if not isinstance(points, dict) or not points:
        raise ValueError(f"Invalid gt_keypoints for {row['id']}")
    return points


def result_json(value):
    text = json.dumps(value, ensure_ascii=False)
    # Model output may contain UTF-16 code units. Join valid pairs and
    # replace only unpaired surrogates before SQLite or UTF-8 file writes.
    if re.search(r"[\ud800-\udfff]", text):
        text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return text


def save(db, stage, key, value):
    with db:
        db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)",
                   (stage, key, result_json(value)))


def records(db, stage):
    return {key: json.loads(value) for key, value in db.execute(
        "SELECT id, value FROM records WHERE stage=? ORDER BY id", (stage,)
    )}


def bind(db, key, value):
    previous = records(db, "config").get(key)
    if previous is not None and previous != value:
        if key == "index":
            saved, saved_digest = previous
            current, current_digest = value
            differences = []
            for field in sorted(saved.keys() | current.keys()):
                if saved.get(field) != current.get(field):
                    differences.append(f"{field}: saved={saved.get(field)!r}, current={current.get(field)!r}")
            if saved_digest != current_digest:
                differences.append(f"Corpus fingerprint (includes image paths and bytes): saved={saved_digest}, current={current_digest}")
            raise ValueError("Index configuration changed:\n" + "\n".join(differences))
        raise ValueError(f"{key} changed. Use a fresh --work directory.")
    save(db, "config", key, value)


def evidence_ids(result, corpus):
    # LightRAG can return {} or None when keyword extraction yields no context.
    if result is None:
        return []
    if result.get("status") in {"failure", "error"}:
        raise RuntimeError(result.get("message") or "LightRAG retrieval failed")
    data = result.get("data") or {}
    evidence = []
    for chunk in data.get("chunks") or []:
        source = chunk["file_path"]
        if source not in corpus:
            raise ValueError(f"Unmapped chunk source: {source}")
        if source not in evidence:
            evidence.append(source)
    return evidence


def evaluate(points, retrieved, verdict):
    matched = verdict.get("matched") if isinstance(verdict, dict) else None
    if (not isinstance(matched, list) or not all(isinstance(v, str) for v in matched)
            or len(set(matched)) != len(matched) or not set(matched) <= points.keys()
            or type(verdict.get("extra")) is not bool):
        raise ValueError("Expected unique reference IDs in matched and a boolean extra")
    scores = {"coverage": len(matched) / len(points),
              "correctness": int(len(matched) == len(points) and not verdict["extra"])}
    for k in (5, 10):
        n = len(points.keys() & set(retrieved[:k]))
        scores[f"all_evidence@{k}"] = int(n == len(points))
        scores[f"fraction_recalled@{k}"] = n / len(points)
    return scores


def prepare_chart_images(corpus, work):
    """Create real JPEGs for the RAG vision adapters' image/jpeg data URLs."""
    from PIL import Image

    cache = (work / "chart_images").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    for block in corpus.values():
        if block["type"] != "image":
            continue
        source = Path(block["img_path"])
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        target = cache / f"{source.stem}-{digest}.jpg"
        if not target.exists():
            temp = target.with_suffix(f".{os.getpid()}.tmp")
            try:
                with Image.open(source) as image:
                    rgba = image.convert("RGBA")
                    rgb = Image.new("RGB", image.size, "white")
                    rgb.paste(rgba, mask=rgba.getchannel("A"))
                    rgb.save(temp, format="JPEG", quality=98, subsampling=0)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        block["img_path"] = str(target)


async def check_services(corpus):
    from openai import AsyncOpenAI

    chat_host = os.getenv("LLM_BINDING_HOST")
    embed_host = os.getenv("EMBEDDING_BINDING_HOST") or chat_host
    chat_key = os.getenv("LLM_BINDING_API_KEY")
    embed_key = os.getenv("EMBEDDING_BINDING_API_KEY") or chat_key
    image = next(Path(b["img_path"]) for b in corpus.values() if b["type"] == "image")
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    mime = mimetypes.guess_type(image.name)[0] or "image/png"
    failures = []
    for role, host, key in (("LLM", chat_host, chat_key), ("VISION", chat_host, chat_key),
                            ("EMBEDDING", embed_host, embed_key)):
        try:
            model = os.environ[f"{role}_MODEL"]
            if not host:
                raise ValueError("missing service URL")
            url = urlsplit(host)
            print(f"{role}: {url.hostname}:{url.port or (443 if url.scheme == 'https' else 80)}"
                  f"{url.path}  model={model}", flush=True)
            async with AsyncOpenAI(base_url=host, api_key=key, timeout=180, max_retries=0) as client:
                if role == "EMBEDDING":
                    result = await client.embeddings.create(model=model, input=["Chart"])
                    dimension = len(result.data[0].embedding)
                    if dimension != int(os.environ["EMBEDDING_DIM"]):
                        raise ValueError(f"returned dimension {dimension} differs from EMBEDDING_DIM")
                else:
                    content = "Reply OK."
                    if role == "VISION":
                        content = [{"type": "text", "text": "Briefly describe the chart."},
                                   {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}]
                    result = await client.chat.completions.create(
                        model=model, messages=[{"role": "user", "content": content}])
                    if not result.choices[0].message.content:
                        raise ValueError("empty response")
            print(f"{role}: OK", flush=True)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, (ValueError, KeyError)) else type(exc).__name__
            body = getattr(exc, "body", None)
            if isinstance(body, dict):
                detail = body.get("error", body)
                if isinstance(detail, dict):
                    detail = detail.get("message")
                if isinstance(detail, str):
                    reason += ": " + re.sub(r"[A-Za-z0-9+/=]{64,}", "[omitted]", detail)[:350]
            cause = type(exc.__cause__).__name__ if exc.__cause__ else ""
            failures.append(f"{role}: {reason} {cause} HTTP={getattr(exc, 'status_code', None)}")
    if failures:
        raise SystemExit("\n".join(failures))


def write_chart_graph(graph, file_name, workspace=""):
    """Publish a GraphML snapshot only after the entire graph serializes."""
    import networkx as nx

    for attributes in (graph.nodes.values(), graph.edges.values()):
        for data in attributes:
            for key, value in data.items():
                if isinstance(value, (list, dict)):
                    data[key] = json.dumps(value, ensure_ascii=False)
    target = Path(file_name)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".graphml", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        nx.write_graphml(graph, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


async def run(args):
    from dotenv import load_dotenv
    load_dotenv(".env", override=False)
    corpus = read_corpus(args.data)
    if args.stage in {"services", "index", "query"}:
        prepare_chart_images(corpus, args.work)
    if args.stage in {"services", "index"}:
        await check_services(corpus)
        if args.stage == "services":
            return
    qa = questions(args.data, gold=args.stage in {"check", "score"})
    if args.stage in {"check", "score"}:
        for row in qa.values():
            unknown = get_points(row).keys() - corpus.keys()
            if unknown:
                raise ValueError(f"{row['id']} references absent evidence: {unknown}")
    if args.stage == "check":
        print(f"{len(corpus)} evidence items, {len(qa)} questions, all gold IDs resolved")
        return

    args.work.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.work / "chart_mrag.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS records(stage TEXT,id TEXT,value TEXT,PRIMARY KEY(stage,id))")
    rag = None
    writer_patch = None
    write_errors = []
    try:
        if args.stage == "score":
            await score(args, db, qa)
            return
        from reproduce.query_mmlongbench_doc import build_rag
        from lightrag import QueryParam

        digest = hashlib.sha256()
        for key, block in sorted(corpus.items()):
            digest.update(json.dumps([key, block], sort_keys=True).encode())
            if block["type"] == "image":
                digest.update(Path(block["img_path"]).read_bytes())
        settings = {k: os.environ[k] for k in ("LLM_MODEL", "VISION_MODEL", "EMBEDDING_MODEL", "EMBEDDING_DIM")}
        settings.update({k: os.getenv(k) for k in ("LLM_BINDING_HOST", "EMBEDDING_BINDING_HOST")})
        settings["EMBEDDING_BINDING_HOST"] = settings["EMBEDDING_BINDING_HOST"] or settings["LLM_BINDING_HOST"]
        if os.getenv("ENABLE_CHART_PROCESSING", "").lower() == "true":
            from raganything_chart import VERSION, slot_mode
            settings.update(chart_slot_mode=slot_mode(), chart_schema=VERSION)
        bind(db, "index", [settings, digest.hexdigest()])
        index = args.work / "index"
        if args.stage == "query" and not index.is_dir():
            raise ValueError("Run the index stage first")
        index.mkdir(exist_ok=True)
        if args.stage == "index":
            from unittest.mock import patch
            from lightrag.kg.networkx_impl import NetworkXStorage

            def checked_write(*args, **kwargs):
                try:
                    write_chart_graph(*args, **kwargs)
                except Exception as exc:
                    write_errors.append(exc)
                    raise

            writer_patch = patch.object(NetworkXStorage, "write_nx_graph", staticmethod(checked_write))
            writer_patch.start()
        rag = await build_rag(index, "mineru", os.getenv("LLM_BINDING_API_KEY"),
                              settings["LLM_BINDING_HOST"], os.getenv("EMBEDDING_BINDING_API_KEY") or os.getenv("LLM_BINDING_API_KEY"),
                              settings["EMBEDDING_BINDING_HOST"])
        init = await rag._ensure_lightrag_initialized()
        if not init["success"]:
            raise RuntimeError(init.get("error"))
        graph_path = getattr(rag.lightrag.chunk_entity_relation_graph, "_graphml_xml_file", None)
        for key, block in corpus.items():
            if await rag.is_document_fully_processed(key):
                continue
            if args.stage == "query":
                raise ValueError(f"Index incomplete at {key}; resume the index stage")
            await rag.insert_content_list([block], file_path=key, doc_id=key)
            if write_errors:
                raise RuntimeError(f"GraphML write failed while indexing {key}") from write_errors[0]
            if graph_path and Path(graph_path).exists() and Path(graph_path).stat().st_size == 0:
                raise RuntimeError(f"Empty GraphML after indexing {key}: {graph_path}")
            if not await rag.is_document_fully_processed(key):
                raise RuntimeError(f"Insertion incomplete for {key}")
        if args.stage == "index":
            await rag.finalize_storages()
            rag = None
            if write_errors:
                raise RuntimeError("Final GraphML write failed") from write_errors[0]
            if graph_path:
                verify_graph(graph_path)
            print(f"Indexed {len(corpus)} evidence items")
            return

        query_digest = hashlib.sha256(json.dumps({k: r["query"] for k, r in qa.items()}, sort_keys=True).encode()).hexdigest()
        bind(db, "query", [args.mode, args.seed, query_digest])
        keys = sorted(qa)
        random.Random(args.seed).shuffle(keys)
        done = records(db, "answers")
        for key in keys[:args.limit]:
            if key in done:
                continue
            question = qa[key]["query"]
            options = dict(chunk_top_k=10, enable_rerank=False)
            result = await rag.lightrag.aquery_data(question, QueryParam(mode=args.mode, **options))
            evidence = evidence_ids(result, corpus)
            if not evidence:
                print(f"{key}: no retrieval chunks; continuing with {args.mode} generation", flush=True)
            answer = await rag.aquery(question, mode=args.mode, extra_safe_dirs=[str((args.work / "chart_images").resolve())], **options)
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError(f"Empty model answer for {key}")
            save(db, "answers", key, dict(id=key, query=question, answer=answer, retrieved=evidence))
        export(db, "answers", args.work)
    finally:
        db.close()
        try:
            if rag is not None:
                await rag.finalize_storages()
        finally:
            if writer_patch is not None:
                writer_patch.stop()


def verify_graph(path):
    has_nodes = False
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == "{http://graphml.graphdrawing.org/xmlns}node":
            has_nodes = True
        element.clear()
    if not has_nodes:
        raise ValueError(f"No nodes in persisted graph: {path}")


def export(db, stage, work):
    path = work / f"{stage}.jsonl"
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as out:
        for row in records(db, stage).values():
            print(result_json(row), file=out)
    temp.replace(path)


async def score(args, db, qa):
    from openai import AsyncOpenAI, BadRequestError, APIConnectionError, InternalServerError, RateLimitError
    answers = records(db, "answers")
    if not answers:
        raise ValueError("Run query first")
    model = os.getenv("JUDGE_MODEL", "").strip() or os.getenv("EVALUATION_MODEL", "").strip()
    if not model:
        raise SystemExit("Set JUDGE_MODEL or EVALUATION_MODEL in .env before running score.")
    print(f"Scoring {len(answers)} answers with {model}", flush=True)
    host = os.getenv("JUDGE_BINDING_HOST") or os.getenv("LLM_BINDING_HOST")
    bind(db, "judge", [model, host, hashlib.sha256(json.dumps(qa, sort_keys=True).encode()).hexdigest()])
    done = records(db, "scores")
    print(f"Resuming with {len(done)} saved scores", flush=True)
    consecutive_failures = 0
    failures = []
    response_mode = os.getenv("JUDGE_RESPONSE_FORMAT", "json_schema").strip().lower()
    if response_mode not in {"json_schema", "json_object", "text"}:
        raise SystemExit("JUDGE_RESPONSE_FORMAT must be json_schema, json_object or text")
    print(f"Judge response format: {response_mode}", flush=True)
    instruction = ("Compare the answer's distinct factual keypoints with the reference keypoints. "
                   "Match each answer fact to at most one reference ID. Require correct values, units, "
                   "groups and comparisons. Return JSON with matched (list of fully matched reference "
                   "IDs) and extra (boolean: any additional unmatched or erroneous answer keypoint).")
    async with AsyncOpenAI(
        base_url=host, max_retries=0,
        api_key=os.getenv("JUDGE_BINDING_API_KEY") or os.getenv("LLM_BINDING_API_KEY"),
    ) as client:
        for key, prediction in answers.items():
            if key in done:
                continue
            row = qa[key]
            if prediction["query"] != row["query"]:
                raise ValueError(f"Question changed for {key}")
            points = get_points(row)
            payload = dict(question=row["query"], reference=row["gt_answer"], keypoints=points,
                           answer=prediction["answer"])
            schema = {
                "type": "object",
                "properties": {
                    "matched": {"type": "array", "items": {"type": "string", "enum": list(points)}},
                    "extra": {"type": "boolean"},
                },
                "required": ["matched", "extra"],
                "additionalProperties": False,
            }
            messages = [{"role": "system", "content": instruction},
                        {"role": "user", "content": json.dumps(payload)}]
            raw = None
            service_error = None
            for attempt in range(3):
                options = {}
                if response_mode == "json_schema":
                    options["response_format"] = {"type": "json_schema", "json_schema": {
                        "name": "verdict", "strict": True, "schema": schema}}
                elif response_mode == "json_object":
                    options["response_format"] = {"type": "json_object"}
                try:
                    result = await client.chat.completions.create(
                        model=model, temperature=0, messages=messages, **options)
                except (InternalServerError, APIConnectionError, RateLimitError) as exc:
                    service_error = f"{type(exc).__name__}: {str(exc)[:350]}"
                    print(f"{key} (attempt {attempt + 1}/3): {service_error}", flush=True)
                    if attempt < 2:
                        await asyncio.sleep(10 * 2**attempt)
                    continue
                except BadRequestError:
                    if response_mode != "json_schema":
                        raise
                    response_mode = "json_object"
                    print("Retrying with JSON object mode", flush=True)
                    continue
                service_error = None
                consecutive_failures = 0
                raw = result.choices[0].message.content if result.choices else None
                try:
                    content = (raw or "").strip()
                    if content.startswith("```") and content.endswith("```"):
                        content = re.sub(r"^```(?:json)?\s*", "", content[:-3], flags=re.I)
                    verdict = json.loads(content)
                    metrics = evaluate(points, prediction["retrieved"], verdict)
                except ValueError as exc:
                    print(f"{key}: invalid verdict (attempt {attempt + 1}): {exc}", flush=True)
                    messages.append({"role": "user", "content":
                        'Return only JSON with keys "matched" (array of IDs, [] if none) '
                        'and "extra" (true or false). Allowed IDs: ' + json.dumps(list(points))})
                    continue
                save(db, "scores", key, dict(id=key, verdict=verdict, metrics=metrics,
                                            response_format=response_mode))
                break
            else:
                if service_error:
                    failures.append(dict(id=key, error=service_error))
                    consecutive_failures += 1
                    if consecutive_failures >= 3:
                        print("Judge unavailable for three consecutive questions. Stopping.", flush=True)
                        break
                else:
                    failures.append(dict(id=key, response=raw))
    export(db, "scores", args.work)
    with (args.work / "judge_errors.jsonl").open("w", encoding="utf-8") as out:
        for failure in failures:
            print(result_json(failure), file=out)
    scores = list(records(db, "scores").values())
    summary = {metric: sum(s["metrics"][metric] for s in scores) / len(scores)
               for metric in scores[0]["metrics"]} if scores else {}
    report = dict(total_questions=len(qa), answers=len(answers), scored=len(scores),
                  empty_retrieval=sum(not row["retrieved"] for row in answers.values()),
                  failed=len(failures), pending=len(answers) - len(scores) - len(failures),
                  judge=model, means=summary)
    (args.work / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit("Incomplete scoring. See judge_errors.jsonl and rerun score to retry.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "services", "index", "query", "score"])
    parser.add_argument("--data", type=Path, default=Path("data/chart-mrag"))
    parser.add_argument("--work", type=Path, default=Path("exp/chart_mrag"))
    parser.add_argument("--limit", type=int, help="query a reproducible subset of this size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["mix", "hybrid", "naive"], default="mix")
    args = parser.parse_args()
    if args.limit is not None and (args.stage != "query" or args.limit <= 0):
        parser.error("--limit requires the query stage and a positive integer")
    asyncio.run(run(args))

