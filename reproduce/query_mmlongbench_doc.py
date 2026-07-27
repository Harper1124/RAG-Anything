#!/usr/bin/env python
"""Query MMLongBench-Doc with a centralized qa.jsonl file.

The expected dataset layout is:

    mmlongbench_doc/
      qa.jsonl
      pdfs/
        *.pdf

Each qa.jsonl row must contain at least question, answer, doc_id, and pdf_path.
"""

import argparse
import asyncio
import json
import logging
import logging.config
import os
import sys
from contextvars import ContextVar
from pathlib import Path

from dotenv import load_dotenv
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc, logger, set_verbose_debug
from functools import partial

sys.path.append(str(Path(__file__).parent.parent))

from raganything import RAGAnything, RAGAnythingConfig

load_dotenv(dotenv_path=".env", override=False)

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen2.5vl:7b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
LLM_CALL_RECORDER: ContextVar[list[dict] | None] = ContextVar(
    "LLM_CALL_RECORDER", default=None
)


def configure_logging() -> None:
    log_dir = os.getenv("LOG_DIR", os.getcwd())
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.abspath(
        os.path.join(log_dir, "mmlongbench_doc_query.log")
    )

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {"format": "%(levelname)s: %(message)s"},
                "detailed": {
                    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                },
            },
            "handlers": {
                "console": {
                    "formatter": "default",
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stderr",
                },
                "file": {
                    "formatter": "detailed",
                    "class": "logging.handlers.RotatingFileHandler",
                    "filename": log_file_path,
                    "maxBytes": int(os.getenv("LOG_MAX_BYTES", 10485760)),
                    "backupCount": int(os.getenv("LOG_BACKUP_COUNT", 5)),
                    "encoding": "utf-8",
                },
            },
            "loggers": {
                "lightrag": {
                    "handlers": ["console", "file"],
                    "level": "INFO",
                    "propagate": False,
                },
            },
        }
    )
    logger.setLevel(logging.INFO)
    set_verbose_debug(os.getenv("VERBOSE", "false").lower() == "true")
    print(f"\nMMLongBench-Doc query log file: {log_file_path}\n")


def safe_doc_key(pdf_path: str) -> str:
    return Path(pdf_path).stem


def load_qa_by_doc_id(qa_file: Path) -> dict[str, dict]:
    grouped: dict[str, dict] = {}
    with qa_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            doc_id = item.get("doc_id")
            pdf_path = item.get("pdf_path")
            if not doc_id:
                raise ValueError(f"Missing doc_id at {qa_file}:{line_no}")
            if not pdf_path:
                raise ValueError(f"Missing pdf_path at {qa_file}:{line_no}")
            if doc_id not in grouped:
                grouped[doc_id] = {"pdf_path": pdf_path, "items": []}
            elif grouped[doc_id]["pdf_path"] != pdf_path:
                raise ValueError(
                    f"Conflicting pdf_path for doc_id={doc_id}: "
                    f"{grouped[doc_id]['pdf_path']} vs {pdf_path}"
                )
            grouped[doc_id]["items"].append(item)
    return dict(grouped)


def append_jsonl(path: Path, item: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def truncate_text(text: str, max_chars: int | None) -> tuple[str, bool]:
    if not max_chars or max_chars <= 0 or len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


def sanitize_messages(messages):
    if messages is None:
        return None
    sanitized = []
    for message in messages:
        if message is None:
            continue
        if not isinstance(message, dict):
            sanitized.append(str(message))
            continue
        clean_message = dict(message)
        content = clean_message.get("content")
        if isinstance(content, list):
            clean_content = []
            for part in content:
                if not isinstance(part, dict):
                    clean_content.append(part)
                    continue
                clean_part = dict(part)
                image_url = clean_part.get("image_url")
                if isinstance(image_url, dict) and "url" in image_url:
                    clean_part["image_url"] = {
                        **image_url,
                        "url": "<image data omitted>",
                    }
                clean_content.append(clean_part)
            clean_message["content"] = clean_content
        sanitized.append(clean_message)
    return sanitized


def record_model_call(
    model: str,
    prompt,
    system_prompt=None,
    history_messages=None,
    messages=None,
) -> None:
    recorder = LLM_CALL_RECORDER.get()
    if recorder is None:
        return
    prompt_text = "" if prompt is None else str(prompt)
    recorder.append(
        {
            "model": model,
            "prompt": prompt_text,
            "prompt_char_count": len(prompt_text),
            "system_prompt": system_prompt,
            "history_messages": history_messages or [],
            "messages": sanitize_messages(messages),
        }
    )


def truncate_model_calls(calls: list[dict], max_chars: int | None) -> list[dict]:
    truncated_calls = []
    for call in calls:
        truncated_call = dict(call)
        prompt, was_truncated = truncate_text(
            str(truncated_call.get("prompt", "")), max_chars
        )
        truncated_call["prompt"] = prompt
        truncated_call["prompt_truncated"] = was_truncated
        truncated_calls.append(truncated_call)
    return truncated_calls


async def capture_retrieval_evidence(
    rag: RAGAnything,
    question: str,
    mode: str,
    response_type: str,
    max_chars: int | None,
) -> dict:
    evidence = {
        "source": "lightrag.only_need_prompt",
        "mode": mode,
        "response_type": response_type,
        "prompt": "",
        "prompt_char_count": 0,
        "truncated": False,
        "error": None,
    }
    try:
        query_param = QueryParam(
            mode=mode,
            response_type=response_type,
            only_need_prompt=True,
        )
        prompt = await rag.lightrag.aquery(question, param=query_param)
        prompt = "" if prompt is None else str(prompt)
        evidence["prompt_char_count"] = len(prompt)
        evidence["prompt"], evidence["truncated"] = truncate_text(prompt, max_chars)
    except Exception as exc:
        evidence["error"] = str(exc)
        logger.exception(f"Failed to capture retrieval evidence: {exc}")
    return evidence


def load_completed_question_ids(path: Path) -> set[str]:
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            question_id = item.get("question_id")
            if question_id:
                completed.add(str(question_id))
    return completed


def build_model_functions(api_key: str, base_url: str, embedding_api_key: str, embedding_base_url: str):
    def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        record_model_call(LLM_MODEL, prompt, system_prompt, history_messages)
        return openai_complete_if_cache(
            LLM_MODEL,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=api_key,
            base_url=base_url,
            **kwargs,
        )

    def vision_model_func(
        prompt,
        system_prompt=None,
        history_messages=[],
        image_data=None,
        messages=None,
        **kwargs,
    ):
        record_model_call(
            VISION_MODEL,
            prompt,
            system_prompt,
            history_messages,
            messages,
        )
        if messages:
            return openai_complete_if_cache(
                VISION_MODEL,
                "",
                system_prompt=None,
                history_messages=[],
                messages=messages,
                api_key=api_key,
                base_url=base_url,
                **kwargs,
            )
        if image_data:
            return openai_complete_if_cache(
                VISION_MODEL,
                "",
                system_prompt=None,
                history_messages=[],
                messages=[
                    {"role": "system", "content": system_prompt}
                    if system_prompt
                    else None,
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_data}"
                                },
                            },
                        ],
                    },
                ],
                api_key=api_key,
                base_url=base_url,
                **kwargs,
            )
        return llm_model_func(prompt, system_prompt, history_messages, **kwargs)

    embedding_func = EmbeddingFunc(
        embedding_dim=EMBEDDING_DIM,
        max_token_size=8192,
        func=partial(
            openai_embed.func,
            model=EMBEDDING_MODEL,
            api_key=embedding_api_key,
            base_url=embedding_base_url,
        ),
    )

    return llm_model_func, vision_model_func, embedding_func


async def build_rag(
    working_dir: Path,
    parser: str,
    api_key: str,
    base_url: str,
    embedding_api_key: str,
    embedding_base_url: str,
) -> RAGAnything:
    config = RAGAnythingConfig(
        working_dir=str(working_dir),
        parser=parser,
        parse_method="auto",
        enable_image_processing=True,
        enable_table_processing=True,
        enable_equation_processing=True,
    )
    llm_model_func, vision_model_func, embedding_func = build_model_functions(
        api_key, base_url, embedding_api_key, embedding_base_url
    )

    from lightrag.rerank import cohere_rerank

    rerank_model_func = partial(
        cohere_rerank,
        model=os.getenv("RERANK_MODEL"),
        api_key=os.getenv("RERANK_BINDING_API_KEY"),
        base_url=os.getenv("RERANK_BINDING_HOST"),
    )
    lightrag = LightRAG(
        working_dir=str(working_dir),
        llm_model_func=llm_model_func,
        embedding_func=embedding_func,
        enable_llm_cache=False,
        rerank_model_func=rerank_model_func,
    )
    await lightrag.initialize_storages()

    return RAGAnything(
        config=config,
        lightrag=lightrag,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )


async def run(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).resolve()
    qa_file = Path(args.qa_file).resolve() if args.qa_file else data_dir / "qa.jsonl"
    working_root = Path(args.working_root).resolve()
    output_file = Path(args.output).resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    qa_by_doc_id = load_qa_by_doc_id(qa_file)
    completed_question_ids = load_completed_question_ids(output_file)

    doc_items = sorted(qa_by_doc_id.items())
    if args.max_docs:
        doc_items = doc_items[: args.max_docs]

    logger.info(
        f"Loaded {sum(len(v['items']) for v in qa_by_doc_id.values())} QA items"
    )
    logger.info(f"Loaded {len(qa_by_doc_id)} doc_id groups from {qa_file}")
    logger.info(f"Resuming with {len(completed_question_ids)} completed questions")

    for doc_index, (doc_id, doc_group) in enumerate(doc_items, 1):
        relative_pdf_path = doc_group["pdf_path"]
        qa_items = doc_group["items"]
        pdf_file = data_dir / relative_pdf_path
        if not pdf_file.exists():
            logger.warning(f"PDF does not exist, skipped: {pdf_file}")
            continue

        doc_key = safe_doc_key(relative_pdf_path)
        working_dir = working_root / doc_key
        if not working_dir.exists():
            logger.warning(
                f"Working directory does not exist, skipped. Build index first: {working_dir}"
            )
            continue

        logger.info(
            f"\n[{doc_index}/{len(doc_items)}] Querying {doc_id} ({relative_pdf_path}) "
            f"with {len(qa_items)} questions"
        )

        rag = await build_rag(
            working_dir=working_dir,
            parser=args.parser,
            api_key=args.api_key,
            base_url=args.base_url,
            embedding_api_key=args.embedding_api_key,
            embedding_base_url=args.embedding_base_url,
        )

        if args.max_questions_per_doc:
            qa_items = qa_items[: args.max_questions_per_doc]

        for item_index, item in enumerate(qa_items, 1):
            question_id = str(item.get("question_id", ""))
            if question_id and question_id in completed_question_ids:
                logger.info(
                    f"  [{item_index}/{len(qa_items)}] Skipping completed {question_id}"
                )
                continue

            question = str(item.get("question", "")).strip()
            if not question:
                logger.warning(f"  [{item_index}/{len(qa_items)}] Empty question skipped")
                continue

            logger.info(f"  [{item_index}/{len(qa_items)}] {question_id}")
            retrieval_evidence = None
            if args.save_retrieval_evidence:
                retrieval_evidence = await capture_retrieval_evidence(
                    rag=rag,
                    question=question,
                    mode=args.mode,
                    response_type=args.response_type,
                    max_chars=args.retrieval_evidence_max_chars,
                )
            llm_prompt_trace = []
            recorder_token = None
            if args.save_retrieval_evidence:
                recorder_token = LLM_CALL_RECORDER.set(llm_prompt_trace)
            try:
                answer = await rag.aquery(
                    question,
                    mode=args.mode,
                    response_type=args.response_type,
                    vlm_enhanced=args.vlm_enhanced,
                )
                success = True
                error = None
            except Exception as exc:
                answer = ""
                success = False
                error = str(exc)
                logger.exception(f"Query failed for question_id={question_id}: {exc}")
            finally:
                if recorder_token is not None:
                    LLM_CALL_RECORDER.reset(recorder_token)

            result = {
                "question_id": question_id,
                "doc_id": item.get("doc_id", Path(relative_pdf_path).name),
                "prediction": answer,
                "pdf_path": relative_pdf_path,
                "doc_type": item.get("doc_type", ""),
                "question": question,
                # Kept for compatibility with older RAG-Anything tooling. The
                # benchmark scorer consumes the canonical `prediction` field.
                "answer": answer,
                "correct_answer": item.get("answer", ""),
                "expected_answer": item.get("answer", ""),
                "evidence_pages": item.get("evidence_pages", ""),
                "evidence_sources": item.get("evidence_sources", ""),
                "answer_format": item.get("answer_format", ""),
                "method": args.mode,
                "success": success,
                "error": error,
            }
            if retrieval_evidence is not None:
                result["retrieval_evidence"] = retrieval_evidence
                result["llm_prompt_trace"] = truncate_model_calls(
                    llm_prompt_trace,
                    args.retrieval_evidence_max_chars,
                )
            append_jsonl(output_file, result)
            if question_id:
                completed_question_ids.add(question_id)

    logger.info(f"Results saved to {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query MMLongBench-Doc using the centralized qa.jsonl file"
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="MMLongBench-Doc root directory containing qa.jsonl and pdfs/",
    )
    parser.add_argument("--qa-file", help="Path to qa.jsonl; defaults to data-dir/qa.jsonl")
    parser.add_argument(
        "--working-root",
        required=True,
        help="Root directory containing per-PDF RAGAnything indexes",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL file for generated answers",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("LLM_BINDING_API_KEY"),
        help="OpenAI-compatible API key",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BINDING_HOST"),
        help="OpenAI-compatible base URL",
    )
    parser.add_argument(
        "--embedding-api-key",
        default=os.getenv("EMBEDDING_BINDING_API_KEY") or os.getenv("LLM_BINDING_API_KEY"),
        help="Embedding API key",
    )
    parser.add_argument(
        "--embedding-base-url",
        default=os.getenv("EMBEDDING_BINDING_HOST") or os.getenv("LLM_BINDING_HOST"),
        help="Embedding base URL",
    )
    parser.add_argument(
        "--parser",
        default=os.getenv("PARSER", "mineru"),
        help="Parser name used by RAGAnything",
    )
    parser.add_argument("--mode", default="mix", choices=["local", "global", "hybrid", "naive", "mix"])
    parser.add_argument("--response-type", default="One Sentence")
    parser.add_argument("--vlm-enhanced", action="store_true")
    parser.add_argument(
        "--save-retrieval-evidence",
        action="store_true",
        help=(
            "Save the LightRAG only_need_prompt output for each question. "
            "This is the retrieved evidence text assembled before answer generation."
        ),
    )
    parser.add_argument(
        "--retrieval-evidence-max-chars",
        type=int,
        default=0,
        help=(
            "Maximum characters of retrieval_evidence.prompt to write per row. "
            "Use 0 to keep the full prompt."
        ),
    )
    parser.add_argument("--max-docs", type=int, help="Limit documents for smoke tests")
    parser.add_argument(
        "--max-questions-per-doc",
        type=int,
        help="Limit questions per document for smoke tests",
    )

    args = parser.parse_args()
    if not args.api_key:
        raise SystemExit("LLM_BINDING_API_KEY or --api-key is required")
    if not args.base_url:
        raise SystemExit("LLM_BINDING_HOST or --base-url is required")

    configure_logging()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
