import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from reproduce.chart_mrag import bind, evaluate, evidence_ids, export, get_points, read_corpus, records, save


class ChartMRAGTests(unittest.TestCase):
    def test_missing_retrieval_data(self):
        corpus = {"chart": {}, "paragraph": {}}
        for result in (None, {}, {"data": None}, {"data": {}}, {"data": {"chunks": None}}):
            self.assertEqual(evidence_ids(result, corpus), [])
        chunks = [{"file_path": key} for key in ("chart", "paragraph", "chart")]
        self.assertEqual(evidence_ids({"data": {"chunks": chunks}}, corpus), ["chart", "paragraph"])
        with self.assertRaisesRegex(RuntimeError, "offline"):
            evidence_ids({"status": "failure", "message": "offline"}, corpus)
        metrics = evaluate({"chart": "A"}, [], {"matched": ["chart"], "extra": False})
        self.assertEqual(metrics["fraction_recalled@10"], 0)
        self.assertEqual(metrics["correctness"], 1)

    def test_corpus_and_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "chart_1.png"
            image.touch()
            (root / "chart_corpus.jsonl").write_text(json.dumps(
                {"id": "chart_1", "chart": "/authors/server/chart_1.png"}))
            (root / "text_corpus.jsonl").write_text(json.dumps(
                {"id": "paragraph_1", "text": "Example"}))
            corpus = read_corpus(root)
            self.assertEqual(Path(corpus["chart_1"]["img_path"]), image.resolve())
            points = get_points({"gt_keypoints": '{"chart_1":"A","paragraph_1":"B"}'})
            result = evaluate(points, ["chart_1"], {"matched": ["chart_1"], "extra": False})
            self.assertEqual(result["coverage"], 0.5)
            self.assertEqual(result["fraction_recalled@10"], 0.5)
            self.assertEqual(result["all_evidence@5"], 0)
            for extra in (True, False):
                result = evaluate(points, list(points), {"matched": list(points), "extra": extra})
                self.assertEqual(result["correctness"], int(not extra))
            image.unlink()
            with self.assertRaisesRegex(ValueError, "Expected one extracted image"):
                read_corpus(root)

    def test_resume_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = sqlite3.connect(root / "test.sqlite")
            try:
                db.execute("CREATE TABLE records(stage,id,value,PRIMARY KEY(stage,id))")
                bind(db, "query", ["mix", 42, "digest"])
                save(db, "answers", "q", {"id": "q", "answer": "中文\ud83d\udcca\ud800X\udc00"})
                self.assertEqual(records(db, "answers")["q"]["answer"], "中文📊�X�")
                bind(db, "query", ["mix", 42, "digest"])
                with self.assertRaisesRegex(ValueError, "changed"):
                    bind(db, "query", ["naive", 42, "digest"])
                export(db, "answers", root)
                self.assertEqual(json.loads((root / "answers.jsonl").read_text(encoding="utf-8")),
                                 records(db, "answers")["q"])
            finally:
                db.close()
