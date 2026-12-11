"""Index a Simple V3 chart graph and retrieve seed charts with auditable evidence."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from raganything_chart import digest
from raganything_chart.retrieval import custom_kg, prepare_index, retrieve, vector_hits
from reproduce.chart_align import read_jsonl
from reproduce.chart_pipeline import dump, write


def load_graph(path):
    return prepare_index(*(list(read_jsonl(path / f"{name}.jsonl"))
                           for name in ("entities", "graph_edges", "relations")))


async def run_online(args, index, questions, aliases):
    from reproduce.query_mmlongbench_doc import build_rag, EMBEDDING_DIM, EMBEDDING_MODEL

    host = os.getenv("LLM_BINDING_HOST")
    key = os.getenv("LLM_BINDING_API_KEY")
    embedding_host = os.getenv("EMBEDDING_BINDING_HOST") or host
    embedding_key = os.getenv("EMBEDDING_BINDING_API_KEY") or key
    if not embedding_host or not embedding_key:
        raise ValueError("configure EMBEDDING_BINDING_HOST and EMBEDDING_BINDING_API_KEY")
    signature = digest([index, EMBEDDING_MODEL, EMBEDDING_DIM, embedding_host])
    path = args.work / "lightrag" / signature
    ready = path / "stage3_ready.json"
    if args.stage == "query" and not ready.exists():
        raise ValueError("Run index with the same embedding settings first")
    path.mkdir(exist_ok=True, parents=True)
    rag = await build_rag(path, "mineru", key, host, embedding_key, embedding_host)
    try:
        graph = rag.lightrag.chunk_entity_relation_graph
        if args.stage == "index" and not ready.exists():
            await rag.lightrag.ainsert_custom_kg(custom_kg(index))
        sample = next(iter(index["records"]))
        if not await graph.has_node(sample):
            raise RuntimeError("LightRAG observation missing, check graph persistence")
        if args.stage == "query":
            answers = []
            for question in questions:
                ids = await vector_hits(rag.lightrag, question, args.vector_k)
                answers.append(search(args, index, question, aliases, ids))
            return answers
    finally:
        await rag.finalize_storages()
    write(ready, dump(dict(signature=signature)))


def search(args, index, question, aliases, ids=()):
    return retrieve(index, question, aliases=aliases, vector_ids=ids,
                    top_k=args.top_k, evidence_k=args.evidence_k)


def run(args):
    snapshot = args.work / "seed_index.json"
    if args.stage == "index":
        if not args.graph:
            raise ValueError("index requires --graph")
        index = load_graph(args.graph)
        args.work.mkdir(exist_ok=True, parents=True)
        if args.backend == "lightrag":
            asyncio.run(run_online(args, index, [], {}))
        write(snapshot, dump(index))
        print(dump(dict(backend=args.backend, nodes=len(index["nodes"]),
                        edges=len(index["edges"]), observations=len(index["records"]))))
        return
    if not snapshot.is_file():
        raise ValueError("Run index first")
    index = json.loads(snapshot.read_text(encoding="utf-8"))
    if args.question is not None:
        items = [dict(query=args.question)]
    elif args.queries:
        items = list(read_jsonl(args.queries))
    else:
        raise ValueError("query requires --question or --queries")
    questions = [item["query"] for item in items]
    aliases = json.loads(args.aliases.read_text(encoding="utf-8"))
    if args.backend == "lightrag":
        answers = asyncio.run(run_online(args, index, questions, aliases))
    else:
        answers = [search(args, index, q, aliases) for q in questions]
    for item, answer in zip(items, answers):
        answer.update(id=item.get("id"), backend=args.backend)
    output = getattr(args, "output", None) or args.work / "seeds.jsonl"
    if output.resolve() in {snapshot.resolve(), args.queries.resolve() if args.queries else None}:
        raise ValueError("--output must differ from the index and queries")
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, "".join(dump(a) + "\n" for a in answers))
    for a in answers:
        print(dump(dict(question=a["question"], slots=a["slots"],
                        charts=[s["chart_id"] for s in a["seeds"]])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("index", "query"))
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backend", choices=("local", "lightrag"), default="local")
    questions = parser.add_mutually_exclusive_group()
    questions.add_argument("--question")
    questions.add_argument("--queries", type=Path, help="JSONL with query and optional id")
    parser.add_argument("--output", type=Path, help="query output (default: --work/seeds.jsonl)")
    parser.add_argument("--aliases", type=Path, default=Path(__file__).with_name("chart_query_aliases.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--evidence-k", type=int, default=3)
    parser.add_argument("--vector-k", type=int, default=40)
    args = parser.parse_args()
    if min(args.top_k, args.evidence_k, args.vector_k) < 1:
        parser.error("retrieval limits must be positive")
    run(args)


if __name__ == "__main__":
    main()
