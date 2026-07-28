#!/usr/bin/env python
"""LeanRAG-compatible MMLongBench-Doc answer extraction and scoring."""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional


PROMPT_PATH = Path(__file__).with_name("prompt_for_answer_extraction.md")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
SCORE_KEYS = (
    "answer_score",
    "official_raw_answer_score",
    "official_extracted_answer_score",
    "exact_match",
    "token_f1",
    "numeric_match",
    "list_f1",
    "list_partial_f1",
    "anls",
    "page_hit",
    "page_precision",
    "page_recall",
    "page_f1",
    "page_hit_near",
    "page_precision_near",
    "page_recall_near",
    "page_f1_near",
    "missing_workspace_rate",
    "answer_extraction_error_rate",
)


def load_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        if path.suffix.lower() == ".jsonl":
            rows = []
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected an object at {path}:{line_number}")
                rows.append(row)
            return rows
        rows = json.load(stream)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a JSON array of objects: {path}")
    return rows


def load_gold(dataset_dir: str | Path) -> list[dict[str, Any]]:
    qa_path = Path(dataset_dir) / "qa.jsonl"
    if not qa_path.exists():
        raise FileNotFoundError(f"MMLongBench-Doc qa.jsonl not found: {qa_path}")
    return load_records(qa_path)


def normalize_answer_format(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    normalized = text.lower()
    return {
        "integer": "Int",
        "int": "Int",
        "float": "Float",
        "double": "Float",
        "number": "Float",
        "string": "Str",
        "str": "Str",
        "list": "List",
        "array": "List",
        "none": "None",
        "unknown": "Unknown",
    }.get(normalized, text or "Unknown")


def clean_answer(value: Any) -> str:
    text = str(value if value is not None else "").lower().strip()
    for suffix in ("miles", "mile", "million"):
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
    text = re.sub(r"\s*\([^)]*\)", "", text).strip()
    text = re.sub(r"^['\"]|['\"]$", "", text).strip()
    return text.lstrip("$").strip().rstrip("%").strip()


def canonicalize_extracted_answer(value: Any) -> str:
    """Apply only transport-level cleanup; official scoring does normalization."""
    text = "" if value is None else str(value).strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
    return text


def is_exact_match_type(text: str) -> bool:
    return bool(
        "https://" in text
        or text.endswith(".py")
        or text.endswith("ipynb")
        or text.startswith("page")
        or re.fullmatch(r"\b\d+(-\d+|\s\d+)?\b", text)
        or "a.m." in text
        or "p.m." in text
        or re.fullmatch(r"\b\d{4}[-\s]\d{2}[-\s]\d{2}\b", text)
        or re.fullmatch(r"\b\d{4}[-\s]\d{2}\b", text)
        or re.fullmatch(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    )


def levenshtein(left: str, right: str) -> int:
    if len(left) > len(right):
        left, right = right, left
    previous = list(range(len(left) + 1))
    for right_index, right_char in enumerate(right, 1):
        current = [right_index]
        for left_index, left_char in enumerate(left, 1):
            current.append(
                previous[left_index - 1]
                if left_char == right_char
                else 1 + min(previous[left_index - 1], previous[left_index], current[-1])
            )
        previous = current
    return previous[-1]


def anls_score(gold: str, prediction: str, threshold: float = 0.5) -> float:
    length = max(len(gold.upper()), len(prediction.upper()))
    if length == 0:
        return 1.0
    score = 1.0 - levenshtein(gold, prediction) / length
    return 0.0 if score <= threshold else score


def _float_precision(value: float) -> int:
    text = str(value)
    return len(text.split(".")[-1]) if "." in text else 3


def float_equal(reference: float, prediction: float) -> bool:
    for candidate in (reference / 100, reference, reference * 100):
        if math.isclose(candidate, prediction, rel_tol=0.01):
            return True
        precision = max(min(_float_precision(prediction), _float_precision(candidate)), 2)
        if round(prediction, precision) == round(candidate, precision):
            return True
    return False


def parse_official_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    text = str(value if value is not None else "").strip()
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            return parsed if isinstance(parsed, list) else [parsed]
        except (SyntaxError, ValueError):
            pass
    return [value]


def official_answer_score(gold: Any, prediction: Any, answer_format: Any) -> float:
    answer_format = normalize_answer_format(answer_format)
    if answer_format == "Int":
        try:
            return float(int(float(clean_answer(gold).replace(",", ""))) == int(float(clean_answer(prediction).replace(",", ""))))
        except (TypeError, ValueError):
            return 0.0
    if answer_format == "Float":
        try:
            gold_value = float(clean_answer(gold).replace(",", ""))
            pred_value = float(clean_answer(prediction).replace(",", ""))
            return float(float_equal(gold_value, pred_value))
        except (TypeError, ValueError):
            return 0.0
    if answer_format != "List":
        gold_text, pred_text = clean_answer(gold), clean_answer(prediction)
        return float(gold_text == pred_text) if is_exact_match_type(gold_text) else anls_score(gold_text, pred_text)

    gold_items, pred_items = parse_official_list(gold), parse_official_list(prediction)
    if len(gold_items) != len(pred_items):
        return 0.0
    if not gold_items:
        return 1.0
    gold_clean = sorted(clean_answer(item) for item in gold_items)
    pred_clean = sorted(clean_answer(item) for item in pred_items)
    try:
        first_is_number = bool(gold_clean) and float(gold_clean[0]) == float(gold_clean[0])
    except ValueError:
        first_is_number = False
    if first_is_number or is_exact_match_type(gold_clean[0]):
        return float(gold_clean == pred_clean)
    return min(anls_score(gold_item, pred_item) for gold_item, pred_item in zip(gold_clean, pred_clean))


def _partial_items(value: Any, split: bool) -> list[str]:
    if isinstance(value, list):
        raw_items = value
    else:
        text = str(value if value is not None else "").strip()
        if not split:
            raw_items = parse_official_list(value)
        else:
            if text.startswith("[") and text.endswith("]"):
                text = text[1:-1]
            raw_items = re.split(r"[,;\n]|\band\b", text, flags=re.IGNORECASE)
    return [item for item in (clean_answer(raw) for raw in raw_items) if item]


def list_partial_f1(gold: Any, prediction: Any) -> float:
    gold_items = _partial_items(gold, split=False)
    pred_items = _partial_items(prediction, split=True)
    if not gold_items or not pred_items:
        return float(gold_items == pred_items)
    adjacency = [
        [index for index, pred in enumerate(pred_items) if gold == pred or gold in pred or pred in gold]
        for gold in gold_items
    ]
    matched_prediction: dict[int, int] = {}

    def augment(gold_index: int, seen: set[int]) -> bool:
        for pred_index in adjacency[gold_index]:
            if pred_index in seen:
                continue
            seen.add(pred_index)
            if pred_index not in matched_prediction or augment(matched_prediction[pred_index], seen):
                matched_prediction[pred_index] = gold_index
                return True
        return False

    matched = sum(augment(index, set()) for index in range(len(gold_items)))
    precision, recall = matched / len(pred_items), matched / len(gold_items)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def exact_match(gold: Any, prediction: Any) -> float:
    return float(clean_answer(gold) == clean_answer(prediction))


def token_f1(gold: Any, prediction: Any) -> float:
    normalize = lambda value: re.findall(r"\w+", clean_answer(value))
    gold_tokens, pred_tokens = normalize(gold), normalize(prediction)
    if not gold_tokens or not pred_tokens:
        return float(gold_tokens == pred_tokens)
    common = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
    if not common:
        return 0.0
    precision, recall = common / len(pred_tokens), common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def numeric_match(gold: Any, prediction: Any) -> Optional[float]:
    def numbers(value: Any) -> list[float]:
        result = []
        for raw in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?", str(value)):
            scale = 0.01 if raw.endswith("%") else 1.0
            result.append(float(raw.rstrip("%").replace(",", "")) * scale)
        return result

    gold_numbers, pred_numbers = numbers(gold), numbers(prediction)
    if not gold_numbers or not pred_numbers:
        return 0.0
    return float(any(float_equal(gold_value, pred_value) for gold_value in gold_numbers for pred_value in pred_numbers))


def parse_sequence(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, list) else [parsed]
    except (SyntaxError, ValueError):
        return [value]


def extract_pages(prediction: dict[str, Any]) -> set[int]:
    pages: set[int] = set()
    trace = prediction.get("trace") or {}
    groups = [prediction.get(key, []) for key in ("text_evidence", "visual_evidence", "table_evidence")]
    groups += [trace.get(key, []) for key in ("text_evidence", "visual_evidence", "table_evidence")]
    for group in groups:
        for item in group or []:
            if not isinstance(item, dict):
                continue
            for key in ("page", "page_start", "page_end"):
                try:
                    pages.add(int(item[key]))
                except (KeyError, TypeError, ValueError):
                    pass
            try:
                start, end = int(item["page_start"]), int(item["page_end"])
                if end >= start and end - start <= 20:
                    pages.update(range(start, end + 1))
            except (KeyError, TypeError, ValueError):
                pass
    return pages


def evidence_metrics(gold_pages: Any, predicted_pages: set[int]) -> dict[str, Optional[float]]:
    parsed_gold = set()
    for page in parse_sequence(gold_pages):
        try:
            parsed_gold.add(int(page))
        except (TypeError, ValueError):
            pass
    if not parsed_gold:
        return {key: None for key in ("page_hit", "page_precision", "page_recall", "page_f1", "page_hit_near", "page_precision_near", "page_recall_near", "page_f1_near")}

    def measure(gold: set[int], predicted: set[int]) -> tuple[float, float, float, float]:
        intersection = len(gold & predicted)
        precision = intersection / len(predicted) if predicted else 0.0
        recall = intersection / len(gold)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return float(bool(intersection)), precision, recall, f1

    exact = measure(parsed_gold, predicted_pages)
    expanded_pred = {near for page in predicted_pages for near in range(max(1, page - 1), page + 2)}
    expanded_gold = {near for page in parsed_gold for near in range(max(1, page - 1), page + 2)}
    near_hit = float(bool(parsed_gold & expanded_pred))
    near_precision = len(predicted_pages & expanded_gold) / len(predicted_pages) if predicted_pages else 0.0
    near_recall = len(parsed_gold & expanded_pred) / len(parsed_gold)
    near_f1 = 2 * near_precision * near_recall / (near_precision + near_recall) if near_precision + near_recall else 0.0
    names = ("page_hit", "page_precision", "page_recall", "page_f1", "page_hit_near", "page_precision_near", "page_recall_near", "page_f1_near")
    return dict(zip(names, (*exact, near_hit, near_precision, near_recall, near_f1)))


def parse_extraction(response: str) -> dict[str, Any]:
    answer_match = re.search(r"Extracted\s+answer\s*:\s*(.*?)(?=\s*Answer\s+format\s*:|$)", response, re.I | re.S)
    format_match = re.search(r"Answer\s+format\s*:\s*([^\n`]*)", response, re.I)
    if not answer_match or not format_match:
        raise ValueError("evaluation model response does not contain both required fields")
    return {
        "extracted_answer": canonicalize_extracted_answer(answer_match.group(1).strip().strip("`")),
        "extracted_answer_format": normalize_answer_format(format_match.group(1)),
        "answer_extraction_raw": response,
        "answer_extraction_error": None,
    }


async def extract_answer(
    question: str,
    prediction: str,
    model_config: dict[str, Any],
    prompt: str,
) -> dict[str, Any]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=model_config["api_key"], base_url=model_config.get("base_url"))
    retries = int(model_config.get("max_retries", 3))
    raw = ""
    error: Optional[str] = None
    user_prompt = f"{prompt}\n\nQuestion: {question}\nAnalysis: {prediction}\n"
    for attempt in range(retries):
        try:
            response = await client.chat.completions.create(
                model=model_config["model"],
                messages=[{"role": "user", "content": user_prompt}],
                temperature=float(model_config.get("temperature", 0.0)),
                max_tokens=int(model_config.get("max_tokens", 256)),
                timeout=float(model_config.get("request_timeout", 60)),
            )
            raw = response.choices[0].message.content or ""
            return parse_extraction(raw)
        except Exception as exc:
            error = str(exc)
            if attempt + 1 < retries:
                await asyncio.sleep(2**attempt)
    return {
        "extracted_answer": "",
        "extracted_answer_format": "Unknown",
        "answer_extraction_raw": raw,
        "answer_extraction_error": error or "answer extraction failed",
    }


def _gold_indexes(gold_rows: list[dict[str, Any]]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    by_id, by_question = {}, {}
    for row in gold_rows:
        id_key = (str(row.get("doc_id", "")), str(row.get("question_id", "")))
        question_key = (str(row.get("doc_id", "")), str(row.get("question", "")))
        if id_key in by_id:
            raise ValueError(f"Duplicate gold doc_id + question_id: {id_key}")
        by_id[id_key] = row
        by_question[question_key] = row
    return by_id, by_question


def match_gold(prediction: dict[str, Any], indexes: tuple[dict, dict]) -> dict[str, Any]:
    by_id, by_question = indexes
    id_key = (str(prediction.get("doc_id", "")), str(prediction.get("question_id", "")))
    sample = by_id.get(id_key)
    if sample is None:
        question_key = (str(prediction.get("doc_id", "")), str(prediction.get("question", "")))
        sample = by_question.get(question_key)
    if sample is None:
        raise ValueError(f"Prediction cannot be aligned to gold: doc_id={id_key[0]!r}, question_id={id_key[1]!r}")
    return sample


def raw_prediction_value(row: dict[str, Any]) -> Any:
    """Read either LeanRAG-style or native RAG-Anything prediction output."""
    if "prediction" in row:
        return row.get("prediction")
    return row.get("answer", "")


async def score_predictions(
    dataset_dir: str | Path,
    predictions_file: str | Path,
    *,
    extract_answers: bool = False,
    model_config: Optional[dict[str, Any]] = None,
    prompt_path: str | Path = PROMPT_PATH,
) -> dict[str, Any]:
    gold_rows, predictions = load_gold(dataset_dir), load_records(predictions_file)
    for index, prediction in enumerate(predictions, 1):
        missing = [
            key for key in ("doc_id", "question_id")
            if key not in prediction
        ]
        if "prediction" not in prediction and "answer" not in prediction:
            missing.append("prediction or answer")
        if missing:
            raise ValueError(
                f"Prediction row {index} is missing required field(s): {', '.join(missing)}"
            )
    indexes = _gold_indexes(gold_rows)
    aligned = [(prediction, match_gold(prediction, indexes)) for prediction in predictions]
    needs_extraction = [
        (prediction, gold)
        for prediction, gold in aligned
        if extract_answers and "extracted_answer" not in prediction
    ]
    extracted_by_identity: dict[int, dict[str, Any]] = {}
    if needs_extraction:
        if not model_config or not model_config.get("model") or not model_config.get("api_key"):
            raise ValueError("evaluation_model.model and evaluation_model.api_key are required for answer extraction")
        prompt = Path(prompt_path).read_text(encoding="utf-8").strip()
        # Keep requests sequential, matching the reference evaluation flow and
        # avoiding nondeterministic overload behavior on local Ollama servers.
        extracted_rows = []
        for prediction, gold in needs_extraction:
            extracted_rows.append(await extract_answer(
                str(gold.get("question", "")),
                str(raw_prediction_value(prediction)),
                model_config,
                prompt,
            ))
        extracted_by_identity = {id(pair[0]): extracted for pair, extracted in zip(needs_extraction, extracted_rows)}

    items = []
    for prediction, gold in aligned:
        raw_prediction = raw_prediction_value(prediction)
        if "extracted_answer" in prediction:
            extraction = {
                "extracted_answer": canonicalize_extracted_answer(prediction.get("extracted_answer")),
                "extracted_answer_format": normalize_answer_format(prediction.get("extracted_answer_format")),
                "answer_extraction_raw": prediction.get("answer_extraction_raw"),
                "answer_extraction_error": prediction.get("answer_extraction_error"),
            }
        else:
            extraction = extracted_by_identity.get(id(prediction))
        scored_prediction = extraction["extracted_answer"] if extract_answers and extraction is not None else raw_prediction
        answer_format = normalize_answer_format(gold.get("answer_format"))
        gold_answer = gold.get("answer", "")
        raw_score = official_answer_score(gold_answer, raw_prediction, answer_format)
        extracted_score = official_answer_score(gold_answer, extraction["extracted_answer"], answer_format) if extraction is not None else None
        partial_f1 = list_partial_f1(gold_answer, scored_prediction) if answer_format == "List" else None
        main_score = partial_f1 if answer_format == "List" else official_answer_score(gold_answer, scored_prediction, answer_format)
        trace_error = (prediction.get("trace") or {}).get("error") or prediction.get("error")
        row = {
            "doc_id": gold.get("doc_id"),
            "question_id": gold.get("question_id"),
            "question": gold.get("question"),
            "gold_answer": gold_answer,
            "answer_format": answer_format,
            "evidence_pages": parse_sequence(gold.get("evidence_pages")),
            "evidence_sources": parse_sequence(gold.get("evidence_sources")),
            "doc_type": gold.get("doc_type") or "Unknown",
            "raw_prediction": raw_prediction,
            "input_prediction_field": (
                "prediction" if "prediction" in prediction else "answer"
            ),
            "scored_prediction": scored_prediction,
            "extracted_answer": extraction.get("extracted_answer") if extraction else None,
            "extracted_answer_format": extraction.get("extracted_answer_format") if extraction else None,
            "answer_extraction_raw": extraction.get("answer_extraction_raw") if extraction else None,
            "answer_extraction_error": extraction.get("answer_extraction_error") if extraction else None,
            "answer_score": main_score,
            "official_raw_answer_score": raw_score,
            "official_extracted_answer_score": extracted_score,
            "exact_match": exact_match(gold_answer, scored_prediction),
            "token_f1": token_f1(gold_answer, scored_prediction),
            "numeric_match": numeric_match(gold_answer, scored_prediction) if answer_format in {"Int", "Float"} else None,
            "list_f1": list_partial_f1(gold_answer, scored_prediction) if answer_format == "List" else None,
            "list_partial_f1": partial_f1,
            "anls": anls_score(clean_answer(gold_answer), clean_answer(scored_prediction)),
            "missing_workspace_rate": float(bool(trace_error)),
            "answer_extraction_error_rate": float(bool(extraction and extraction.get("answer_extraction_error"))),
        }
        row.update(evidence_metrics(gold.get("evidence_pages"), extract_pages(prediction)))
        items.append(row)

    output = {
        "overall": aggregate(items),
        "by_answer_format": aggregate_groups(items, "answer_format"),
        "by_doc_type": aggregate_groups(items, "doc_type"),
        "num_predictions": len(predictions),
        "num_gold": len(gold_rows),
        "extract_answers": extract_answers,
        "items": items,
    }
    return output


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"count": len(rows)}
    for key in SCORE_KEYS:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = sum(values) / len(values) if values else None
    return result


def aggregate_groups(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key) or "Unknown")].append(row)
    return {name: aggregate(group) for name, group in sorted(groups.items())}


def load_config(path: Optional[str | Path]) -> dict[str, Any]:
    if not path:
        return {}
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required when --config is used") from exc
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a mapping")
    return config


def load_env_file() -> None:
    if not ENV_PATH.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(dotenv_path=ENV_PATH, override=False)


def env_float(name: str) -> Optional[float]:
    value = os.getenv(name)
    if value in (None, ""):
        return None
    return float(value)


def env_int(name: str) -> Optional[int]:
    value = os.getenv(name)
    if value in (None, ""):
        return None
    return int(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", "--dataset-dir", required=True)
    parser.add_argument(
        "--predictions_file",
        "--predictions-file",
        required=True,
        help=(
            "JSON/JSONL predictions containing `prediction` (LeanRAG style) "
            "or `answer` (native RAG-Anything style)"
        ),
    )
    parser.add_argument("--output_file", "--output-file", required=True)
    parser.add_argument("--config")
    parser.add_argument("--extract_answers", "--extract-answers", action="store_true")
    parser.add_argument("--evaluation_model", "--evaluation-model")
    parser.add_argument("--api_key", "--api-key")
    parser.add_argument("--base_url", "--base-url")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max_tokens", "--max-tokens", type=int)
    parser.add_argument("--request_timeout", "--request-timeout", type=float)
    parser.add_argument("--max_retries", "--max-retries", type=int)
    parser.add_argument("--extraction_prompt", "--extraction-prompt", default=str(PROMPT_PATH))
    return parser


def main() -> None:
    load_env_file()
    args = build_parser().parse_args()
    config = load_config(args.config)
    model_config = dict(config.get("evaluation_model") or {})
    overrides = {
        "model": args.evaluation_model,
        "api_key": args.api_key,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_timeout": args.request_timeout,
        "max_retries": args.max_retries,
    }
    model_config.update({key: value for key, value in overrides.items() if value is not None})
    model_config.setdefault("model", os.getenv("EVALUATION_MODEL") or os.getenv("LLM_MODEL"))
    model_config.setdefault("api_key", os.getenv("EVALUATION_API_KEY") or os.getenv("LLM_BINDING_API_KEY"))
    model_config.setdefault("base_url", os.getenv("EVALUATION_BASE_URL") or os.getenv("LLM_BINDING_HOST"))
    model_config.setdefault("temperature", env_float("EVALUATION_TEMPERATURE") or 0.0)
    model_config.setdefault("max_tokens", env_int("EVALUATION_MAX_TOKENS") or 256)
    output = asyncio.run(score_predictions(
        args.dataset_dir,
        args.predictions_file,
        extract_answers=args.extract_answers,
        model_config=model_config,
        prompt_path=args.extraction_prompt,
    ))
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
