import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multimodal.score_mmlongbench_doc import (
    list_partial_f1,
    official_answer_score,
    parse_extraction,
    score_predictions,
)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class MMLongBenchDocScorerTests(unittest.TestCase):
    def test_official_numeric_string_and_list_rules(self):
        self.assertEqual(official_answer_score("12", "12.0", "Int"), 1.0)
        self.assertEqual(official_answer_score("1,250", "1250", "Int"), 1.0)
        self.assertEqual(official_answer_score("25", "0.25", "Float"), 1.0)
        self.assertEqual(official_answer_score("Page 7", "page 7", "Str"), 1.0)
        self.assertEqual(official_answer_score(["alpha", "beta"], "['alpha']", "List"), 0.0)

    def test_list_partial_f1_gives_partial_credit(self):
        self.assertAlmostEqual(list_partial_f1(["alpha", "beta"], "alpha"), 2 / 3)
        self.assertEqual(list_partial_f1(["alpha", "beta"], "alpha, beta"), 1.0)

    def test_extraction_parser_requires_both_fields(self):
        parsed = parse_extraction("Extracted answer: 7\nAnswer format: Integer")
        self.assertEqual(parsed["extracted_answer"], "7")
        self.assertEqual(parsed["extracted_answer_format"], "Int")
        with self.assertRaises(ValueError):
            parse_extraction("7")

    def test_preextracted_answer_is_reused_and_list_is_main_score(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            write_jsonl(dataset / "qa.jsonl", [{
                "doc_id": "doc-1", "question_id": "q-1", "question": "Name both items",
                "answer": ["alpha", "beta"], "answer_format": "List",
                "evidence_pages": [2], "evidence_sources": ["table"], "doc_type": "report",
            }])
            predictions = root / "predictions.jsonl"
            write_jsonl(predictions, [{
                "doc_id": "doc-1", "question_id": "q-1",
                "prediction": "The answer is alpha only.", "extracted_answer": "alpha",
                "extracted_answer_format": "String", "answer_extraction_raw": "cached",
            }])
            with patch("multimodal.score_mmlongbench_doc.extract_answer", side_effect=AssertionError):
                output = asyncio.run(score_predictions(dataset, predictions, extract_answers=True))
            item = output["items"][0]
            self.assertEqual(item["scored_prediction"], "alpha")
            self.assertEqual(item["official_raw_answer_score"], 0.0)
            self.assertEqual(item["official_extracted_answer_score"], 0.0)
            self.assertAlmostEqual(item["answer_score"], 2 / 3)
            self.assertAlmostEqual(output["overall"]["list_partial_f1"], 2 / 3)

    def test_extraction_failure_does_not_fall_back_to_raw(self):
        async def fail(*args, **kwargs):
            return {
                "extracted_answer": "", "extracted_answer_format": "Unknown",
                "answer_extraction_raw": "bad response", "answer_extraction_error": "parse failed",
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            write_jsonl(dataset / "qa.jsonl", [{
                "doc_id": "doc-1", "question_id": "q-1", "question": "Count?",
                "answer": "7", "answer_format": "Int", "doc_type": "report",
            }])
            predictions = root / "predictions.jsonl"
            write_jsonl(predictions, [{"doc_id": "doc-1", "question_id": "q-1", "prediction": "7"}])
            with patch("multimodal.score_mmlongbench_doc.extract_answer", side_effect=fail):
                output = asyncio.run(score_predictions(
                    dataset, predictions, extract_answers=True,
                    model_config={"model": "test", "api_key": "test"},
                ))
            item = output["items"][0]
            self.assertEqual(item["official_raw_answer_score"], 1.0)
            self.assertEqual(item["scored_prediction"], "")
            self.assertEqual(item["answer_score"], 0.0)
            self.assertEqual(output["overall"]["answer_extraction_error_rate"], 1.0)

    def test_doc_question_fallback_alignment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            write_jsonl(dataset / "qa.jsonl", [{
                "doc_id": "doc-1", "question_id": "gold-id", "question": "Where?",
                "answer": "Paris", "answer_format": "Str", "doc_type": "report",
            }])
            predictions = root / "predictions.jsonl"
            write_jsonl(predictions, [{
                "doc_id": "doc-1", "question_id": "wrong-id",
                "question": "Where?", "prediction": "Paris",
            }])
            output = asyncio.run(score_predictions(dataset, predictions))
            self.assertEqual(output["items"][0]["question_id"], "gold-id")
            self.assertEqual(output["overall"]["answer_score"], 1.0)

    def test_native_raganything_answer_field_is_supported(self):
        extracted_inputs = []

        async def extract_native_answer(question, prediction, *args):
            extracted_inputs.append((question, prediction))
            return {
                "extracted_answer": "Paris",
                "extracted_answer_format": "Str",
                "answer_extraction_raw": "Extracted answer: Paris\nAnswer format: String",
                "answer_extraction_error": None,
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            write_jsonl(dataset / "qa.jsonl", [{
                "doc_id": "doc-1", "question_id": "q-1", "question": "Where?",
                "answer": "Paris", "answer_format": "Str", "doc_type": "report",
            }])
            predictions = root / "qa_results_mix_mm.jsonl"
            write_jsonl(predictions, [{
                "doc_id": "doc-1", "question_id": "q-1", "question": "Where?",
                "answer": "Paris", "correct_answer": "Paris", "success": True,
            }])
            with patch(
                "multimodal.score_mmlongbench_doc.extract_answer",
                side_effect=extract_native_answer,
            ):
                output = asyncio.run(score_predictions(
                    dataset,
                    predictions,
                    extract_answers=True,
                    model_config={"model": "test", "api_key": "test"},
                ))
            item = output["items"][0]
            self.assertEqual(extracted_inputs, [("Where?", "Paris")])
            self.assertEqual(item["raw_prediction"], "Paris")
            self.assertEqual(item["input_prediction_field"], "answer")
            self.assertEqual(output["overall"]["answer_score"], 1.0)

    def test_prediction_schema_is_validated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            dataset.mkdir()
            write_jsonl(dataset / "qa.jsonl", [{
                "doc_id": "doc-1", "question_id": "q-1", "question": "Where?",
                "answer": "Paris", "answer_format": "Str", "doc_type": "report",
            }])
            predictions = root / "predictions.jsonl"
            write_jsonl(predictions, [{"doc_id": "doc-1", "question_id": "q-1"}])
            with self.assertRaisesRegex(ValueError, "prediction or answer"):
                asyncio.run(score_predictions(dataset, predictions))


if __name__ == "__main__":
    unittest.main()
