"""Compare native LightRAG retrieval with frozen Chart-MRAG evidence at 3+3."""

import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

from raganything_chart import digest, image_payload, SIMPLE_EXTRACTION_VERSION, slot_mode, VERSION
from raganything_chart.assertions import assertion_mode
from reproduce.chart_expand import by_id
from reproduce.chart_mrag import bind, export, read_corpus, records, save, score
from reproduce.chart_pipeline import dump, write


SEPARATOR = "\n<<<CHART_MRAG_PARAGRAPH>>>\n"
ARMS = ("native", "bm25", "fusion")
LIMIT = 3
SYSTEM = (
    "Answer the whole question using the supplied charts and paragraphs. "
    "Preserve the source population, metric, date and units for each claim. "
    "Cite its evidence ID. If any part lacks evidence, state that explicitly."
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_snapshot(charts, corpus):
    images = {key: Path(item["img_path"]) for key, item in corpus.items() if item["type"] == "image"}
    if charts.keys() != images.keys():
        raise ValueError("Frozen charts must cover the image corpus exactly")
    for key, image in images.items():
        record = charts[key]
        points = [(row["obs_id"], row["slots"]) for row in record["observations"]]
        if (record["slot_mode"] != "simple" or record["chart_id"] != image.name
                or record["sha256"] != hashlib.sha256(image.read_bytes()).hexdigest()
                or not points or record["points_digest"] != digest(points)
                or "assertion_responses" in record or "reviewed_context" in record):
            raise ValueError(f"Invalid frozen chart for {key}")
    return digest(charts)


def source_ids(row, corpus):
    charts = [Path(value["chart_id"]).stem for value in row["ranked"]]
    texts = [value["id"] for value in row["paragraphs"]]
    if (len(charts) > LIMIT or len(texts) > LIMIT
            or len(set(charts + texts)) != len(charts + texts)
            or any(corpus[key]["type"] != "image" for key in charts)
            or any(corpus[key]["type"] != "text" for key in texts)):
        raise ValueError(f"Invalid evidence budget for {row['id']}")
    return charts, texts


def graph_paths(relationships, node_sources, chunk_sources):
    """Collect source-backed shared entities and bridges in the supplied edges."""
    charts_by_entity = defaultdict(set)
    charts_by_population = defaultdict(set)
    bridges = []
    for edge in relationships:
        left, right = edge["src_id"], edge["tgt_id"]
        words = {value.strip() for value in edge["keywords"].split(",")}
        if words & {"about_subject", "measures", "applies_to_group", "has_answer_category",
                    "survey_population", "mentions_chart_entity", "evaluates"}:
            for obs, entity in ((left, right), (right, left)):
                charts_by_entity[entity].update(node_sources.get(obs, ()))
                if "survey_population" in words:
                    charts_by_population[entity].update(node_sources.get(obs, ()))
        if "chart_text_related_entity" in words:
            bridges.append((left, right, edge["source_id"]))
    shared = {key: sorted(ids) for key, ids in charts_by_entity.items() if len(ids) > 1}
    linked = []
    for left, right, sources in bridges:
        paragraphs = {chunk_sources[key] for key in sources.split("<SEP>")
                      if key in chunk_sources and chunk_sources[key].startswith("paragraph_")}
        charts = charts_by_entity[left] | charts_by_entity[right]
        linked.append(dict(endpoints=sorted([left, right]), charts=sorted(charts),
                           paragraphs=sorted(paragraphs)))
    shared_populations = {key: sorted(ids) for key, ids in charts_by_population.items() if len(ids) > 1}
    return dict(shared_entities=shared, shared_populations=shared_populations, text_bridges=linked)


async def index_corpus(rag, corpus, data, chart_context):
    # The middle numeric component identifies the Chart-MRAG source document.
    documents = defaultdict(list)
    for key, item in corpus.items():
        documents[key.split("_")[1]].append(key)
    for document, keys in sorted(documents.items()):
        doc_id = f"chart-mrag-{document}"
        if await rag.is_document_fully_processed(doc_id):
            continue
        texts = [corpus[key]["text"] for key in keys if corpus[key]["type"] == "text"]
        if any(SEPARATOR in text for text in texts):
            raise ValueError(f"Paragraph separator collision in {doc_id}")
        blocks = [dict(type="text", text=SEPARATOR.join(texts), page_idx=0)] if texts else []
        for key in keys:
            if corpus[key]["type"] == "image":
                image = Path(corpus[key]["img_path"])
                blocks.append(dict(corpus[key], is_chart=True, chart_id=key,
                                   chart_context=chart_context.get(image.name, {})))
        await rag.insert_content_list(
            blocks, file_path=doc_id, doc_id=doc_id, display_stats=False,
            split_by_character=SEPARATOR, split_by_character_only=True,
        )
        if not await rag.is_document_fully_processed(doc_id):
            raise RuntimeError(f"Incomplete native indexing: {doc_id}")

    chunk_sources = {}
    for document, keys in sorted(documents.items()):
        doc_id = f"chart-mrag-{document}"
        texts = {corpus[key]["text"].strip(): key for key in keys if corpus[key]["type"] == "text"}
        images = {key for key in keys if corpus[key]["type"] == "image"}
        if len(texts) + len(images) != len(keys):
            raise ValueError(f"Duplicate paragraph text within {doc_id}")
        status = await rag.lightrag.doc_status.get_by_id(doc_id)
        for chunk_id in status["chunks_list"]:
            chunk = await rag.lightrag.text_chunks.get_by_id(chunk_id)
            content = chunk["content"]
            if chunk.get("is_multimodal"):
                matches = [key for key in images if corpus[key]["img_path"] in content]
                if len(matches) != 1:
                    raise ValueError(f"Unmapped image chunk {chunk_id} in {doc_id}")
                source = matches[0]
            else:
                source = texts[content.strip()]
            chunk_sources[chunk_id] = source
    if sorted(chunk_sources.values()) != sorted(corpus):
        raise ValueError(f"Expected one chunk per chart and paragraph in {data}")
    return chunk_sources


async def inventory(storage, chunk_sources):
    graph = storage.chunk_entity_relation_graph
    nodes = await graph.get_all_nodes()
    observations = {node["id"] for node in nodes if node["entity_type"].casefold() == "observation"}
    node_sources = {
        node["id"]: sorted({chunk_sources[key] for key in (node.get("source_id") or "").split("<SEP>")
                            if key in chunk_sources and chunk_sources[key].startswith("chart_")})
        for node in nodes if node["id"] in observations or node["entity_type"].casefold() == "chart"
    }
    edges = [dict(edge, src_id=edge["source"], tgt_id=edge["target"])
             for edge in await graph.get_all_edges()]
    result = graph_paths(edges, node_sources, chunk_sources)
    pairs = {pair for ids in result["shared_entities"].values() for pair in combinations(ids, 2)}
    shared_observation_edges = sum(
        (edge["src_id"] in observations and edge["tgt_id"] in result["shared_entities"])
        or (edge["tgt_id"] in observations and edge["src_id"] in result["shared_entities"])
        for edge in edges
    )
    result.update(charts=sum(key.startswith("chart_") for key in chunk_sources.values()),
                  paragraphs=sum(key.startswith("paragraph_") for key in chunk_sources.values()),
                  observations=len(observations), shared_entity_count=len(result["shared_entities"]),
                  shared_population_count=len(result["shared_populations"]),
                  shared_observation_edges=shared_observation_edges,
                  survey_population_edges=sum(
                      "survey_population" in {x.strip() for x in edge["keywords"].split(",")}
                      for edge in edges
                  ),
                  charts_with_observations=sorted({key for obs in observations for key in node_sources[obs]}),
                  connected_chart_pairs=[list(pair) for pair in sorted(pairs)],
                  text_bridge_count=len(result["text_bridges"]))
    return result, node_sources


async def retrieve_native(rag, question, corpus, chunk_sources, node_sources):
    from lightrag import QueryParam

    result = await rag.lightrag.aquery_data(
        question, QueryParam(mode="mix", chunk_top_k=len(corpus), enable_rerank=False)
    )
    data = (result or {}).get("data") or {}
    charts, texts = [], []
    for chunk in data.get("chunks", []):
        key = chunk_sources[chunk["chunk_id"]]
        selected = charts if corpus[key]["type"] == "image" else texts
        if key not in selected and len(selected) < LIMIT:
            selected.append(key)
    paths = graph_paths(data.get("relationships", []), node_sources, chunk_sources)
    paths["selected_shared_entities"] = {
        key: sorted(set(ids) & set(charts))
        for key, ids in paths["shared_entities"].items() if len(set(ids) & set(charts)) >= 2
    }
    paths["selected_shared_populations"] = {
        key: sorted(set(ids) & set(charts))
        for key, ids in paths["shared_populations"].items() if len(set(ids) & set(charts)) >= 2
    }
    paths["selected_text_bridges"] = [
        bridge for bridge in paths["text_bridges"]
        if set(bridge["charts"]) & set(charts) and set(bridge["paragraphs"]) & set(texts)
    ]
    if (result or {}).get("status") in {"failure", "error"}:
        paths["retrieval_error"] = result.get("message")
    return charts, texts, paths


async def answer(rag, question, corpus, charts, texts, images):
    if not charts and not texts:
        return "Insufficient evidence."
    content = [dict(type="text", text=question)]
    for key in charts:
        if key not in images:
            images[key] = image_payload(Path(corpus[key]["img_path"]).read_bytes(), image_format="jpeg")
        content.extend((dict(type="text", text=f"Chart evidence [{key}]"),
                        dict(type="image_url", image_url=dict(url=images[key]))))
    for key in texts:
        content.append(dict(type="text", text=f"Paragraph evidence [{key}]\n{corpus[key]['text']}"))
    value = await rag.vision_model_func(
        question, messages=[dict(role="system", content=SYSTEM), dict(role="user", content=content)],
        temperature=0,
    )
    return (value or "").strip() or "Insufficient evidence."


def summarize(results, questions, gold, refs):
    reports = {}
    for scope in ("all", "charts_only", "charts_and_text"):
        wanted = [qid for qid in questions if scope == "all" or gold[qid]["scope"] == scope]
        reports[scope] = {
            arm: dict(total=len(wanted),
                      questions_with_full_budget=sum(
                          len(pred[k]["charts"]) == len(pred[k]["paragraphs"]) == LIMIT for k in wanted
                      ),
                      complete_evidence=sum(set(refs[k]["gt_keypoints"]) <= set(pred[k]["retrieved"])
                                            for k in wanted),
                      chart_complete=sum(set(gold[k]["subset_chart_ids"]) <= set(pred[k]["charts"])
                                         for k in wanted),
                      text_complete=sum(bool(gold[k]["text_evidence_ids"])
                                        and set(gold[k]["text_evidence_ids"]) <= set(pred[k]["paragraphs"])
                                        for k in wanted),
                      correct=sum(grades[k]["metrics"]["correctness"] for k in wanted),
                      with_selected_shared_population=sum(bool(pred[k]["native_paths"].get("selected_shared_populations"))
                                                          for k in wanted),
                      with_selected_cross_chart_path=sum(bool(pred[k]["native_paths"].get("selected_shared_entities"))
                                                         for k in wanted),
                      with_selected_cross_modal_path=sum(bool(pred[k]["native_paths"].get("selected_text_bridges"))
                                                         for k in wanted),
                      with_selected_gold_cross_modal_path=sum(any(
                          set(gold[k]["subset_chart_ids"]) & set(pred[k]["charts"]) & set(p["charts"])
                          and set(gold[k]["text_evidence_ids"]) & set(pred[k]["paragraphs"]) & set(p["paragraphs"])
                          for p in pred[k]["native_paths"].get("selected_text_bridges", [])
                      ) for k in wanted))
            for arm, (pred, grades) in results.items()
        }
        for metrics in reports[scope].values():
            total = metrics["total"]
            metrics["complete_evidence_rate"] = metrics["complete_evidence"] / total if total else None
            metrics["answer_accuracy"] = metrics["correct"] / total if total else None
    return reports


async def run(args):
    from dotenv import load_dotenv

    load_dotenv(override=False)
    from reproduce.query_mmlongbench_doc import build_rag

    corpus = read_corpus(args.data)
    gold = {k: v for k, v in by_id(args.data / "question_evidence.jsonl").items()
            if v["scope"] in {"charts_only", "charts_and_text"}}
    charts_snapshot = load(args.frozen_charts) if args.frozen_charts else None
    snapshot_id = check_snapshot(charts_snapshot, corpus) if charts_snapshot is not None else None
    render_mode = None
    if args.layered:
        render_mode = "layered"
        for chart_id, record in charts_snapshot.items():
            if not isinstance(record.get("entity_evidence"), dict) or not isinstance(
                    record.get("chart_context", {}).get("entities"), list):
                raise ValueError(f"Missing frozen chart context for {chart_id}")
    elif slot_mode() == "simple":
        render_mode = assertion_mode()
    frozen = {arm: by_id(directory / "contexts.jsonl")
              for arm, directory in (("bm25", args.bm25), ("fusion", args.fusion)) if directory}
    arms = ("native",) if not frozen else ARMS
    for rows in frozen.values():
        if rows.keys() != gold.keys() or any(rows[k]["question"] != gold[k]["query"] for k in rows):
            raise ValueError("Frozen contexts and gold questions must match exactly")
    refs = {k: dict(v, gt_keypoints={Path(source).stem: text
                                    for source, text in v["gt_keypoints"].items()})
            for k, v in gold.items()}
    for row in refs.values():
        if row["gt_keypoints"].keys() - corpus.keys():
            raise ValueError(f"Unmapped gold evidence for {row['id']}")
    questions = list(gold)[:args.limit]
    args.work.mkdir(parents=True, exist_ok=True)
    host, key = os.environ["LLM_BINDING_HOST"], os.environ["LLM_BINDING_API_KEY"]
    embed_host = os.getenv("EMBEDDING_BINDING_HOST") or host
    models = {name: os.environ[name] for name in ("LLM_MODEL", "VISION_MODEL", "EMBEDDING_MODEL", "EMBEDDING_DIM")}
    chart_context = load(Path(__file__).with_name("chart_simple_v3_context.json")) if args.reviewed_context else {}
    fingerprint = hashlib.sha256(dump([corpus, refs, frozen, SYSTEM,
        [hashlib.sha256(Path(item["img_path"]).read_bytes()).hexdigest()
         for item in corpus.values() if item["type"] == "image"],
        chart_context, args.reviewed_context,
        *([snapshot_id] if snapshot_id else []),
        SIMPLE_EXTRACTION_VERSION, render_mode,
    ]).encode()).hexdigest()
    with closing(sqlite3.connect(args.work / "run.sqlite")) as state, state:
        state.execute("CREATE TABLE IF NOT EXISTS records(stage TEXT,id TEXT,value TEXT,PRIMARY KEY(stage,id))")
        bind(state, "configuration", [fingerprint, models, host, embed_host, VERSION, slot_mode(), LIMIT])
    rag = await build_rag(args.work / "index", "mineru", key, host,
                          os.getenv("EMBEDDING_BINDING_API_KEY") or key, embed_host)
    rag.config.enable_chart_processing = True
    try:
        if charts_snapshot is not None:
            initialized = await rag._ensure_lightrag_initialized()
            if not initialized["success"]:
                raise RuntimeError(initialized["error"])
            rag.modal_processors["chart"].frozen_charts = charts_snapshot
            rag.modal_processors["chart"].layered = args.layered
        chunk_sources = await index_corpus(rag, corpus, args.data, chart_context)
        graphs, node_sources = await inventory(rag.lightrag, chunk_sources)
        if charts_snapshot is not None:
            expected = sum(len(record["observations"]) for record in charts_snapshot.values())
            if graphs["observations"] != expected or set(graphs["charts_with_observations"]) != set(charts_snapshot):
                raise RuntimeError("Native observation inventory does not match the frozen charts")
            graphs["snapshot_id"] = snapshot_id
            graphs["retrieval_budget"] = {"charts": LIMIT, "paragraphs": LIMIT}
            if args.layered:
                headers = {}
                for key, frozen_record in charts_snapshot.items():
                    doc_id = "chart-mrag-" + key.split("_")[1]
                    name = digest([doc_id, key]) + ".json"
                    record = load(Path(rag.lightrag.working_dir) / "chart_records" / "simple" / name)
                    points = [(row["obs_id"], row["slots"]) for row in record["observations"]]
                    header = record["chart_context"]
                    if (record.get("assertion_mode") != "layered" or digest(points) != frozen_record["points_digest"]
                            or header["entities"] != frozen_record["chart_context"]["entities"]
                            or any(header[f] != frozen_record["entity_evidence"].get(f)
                                   for f in ("title", "subtitle", "source_note"))):
                        raise RuntimeError(f"Layered index differs from frozen record for {key}")
                    headers[key] = header
                graphs["chart_contexts"] = headers
        graphs["context_mode"] = "reviewed" if args.reviewed_context else "model_only"
        if slot_mode() == "simple":
            graphs["assertion_mode"] = render_mode
        write(args.work / "graph.json", json.dumps(graphs, ensure_ascii=False, indent=2) + "\n")
        print(f"Indexed {len(chunk_sources)} chunks. See {args.work / 'graph.json'}", flush=True)
        images = {}
        results = {}
        for arm in arms:
            directory = args.work / arm
            directory.mkdir(exist_ok=True)
            with closing(sqlite3.connect(directory / "chart_mrag.sqlite")) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS records(stage TEXT,id TEXT,value TEXT,PRIMARY KEY(stage,id))")
                done = records(db, "answers")
                for qid in questions:
                    if qid in done:
                        continue
                    query = gold[qid]["query"]
                    if arm == "native":
                        charts, texts, paths = await retrieve_native(rag, query, corpus, chunk_sources, node_sources)
                        if charts_snapshot is not None and "retrieval_error" in paths:
                            raise RuntimeError(f"Retrieval failed for {qid}: {paths['retrieval_error']}")
                    else:
                        charts, texts = source_ids(frozen[arm][qid], corpus)
                        paths = {}
                    value = await answer(rag, query, corpus, charts, texts, images)
                    save(db, "answers", qid, dict(id=qid, query=query, answer=value,
                                                 retrieved=charts + texts, charts=charts, paragraphs=texts,
                                                 native_paths=paths))
                    print(arm, qid, len(charts), len(texts), flush=True)
                export(db, "answers", directory)
                if args.answers_only:
                    continue
                # An earlier limited run may have scored a prefix already. Bind
                # the judge to the full question set so expanding --limit is resumable.
                await score(SimpleNamespace(work=directory), db, refs)
                results[arm] = (records(db, "answers"), records(db, "scores"))
        if args.answers_only:
            return
        reports = summarize(results, questions, gold, refs)
        write(args.work / "comparison.json", json.dumps(reports, indent=2) + "\n")
        print(dump(reports))
    finally:
        await rag.finalize_storages()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "work"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--answers-only", action="store_true", help="Export answers and skip the legacy judge")
    parser.add_argument("--bm25", type=Path)
    parser.add_argument("--fusion", type=Path)
    parser.add_argument("--frozen-charts", type=Path, help="Shared Simple extraction snapshot for native indexing")
    parser.add_argument("--layered", action="store_true",
                        help="Use frozen chart headers for shared links and keep point labels local")
    parser.add_argument("--limit", type=int, help="answer and score the first N complete questions")
    parser.add_argument("--reviewed-context", action="store_true", help="Add audited chart context during indexing")
    args = parser.parse_args()
    if bool(args.bm25) != bool(args.fusion):
        parser.error("Supply both --bm25 and --fusion, or omit both for native only")
    if args.frozen_charts and slot_mode() != "simple":
        parser.error("--frozen-charts requires Simple mode")
    if args.layered and (not args.frozen_charts or args.reviewed_context):
        parser.error("--layered requires --frozen-charts without --reviewed-context")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
