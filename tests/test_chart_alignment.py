import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from raganything_chart.alignment import align_observations
from reproduce.chart_align import build


def observation(chart, subject, metric="Support for the proposal", qualifier="2023"):
    return dict(
        chart_id=chart, image=f"/original/{chart}", slot_mode="simple", obs_id="point",
        assertion=f"{subject} | {metric} = 42% | {qualifier}",
        slots=dict(source=dict(chart_id=chart, page_idx=0, doc_id="report"),
                   subject=subject, metric=metric, qualifiers=qualifier,
                   visual="blue segment", value="42%"),
    )


class ChartAlignmentTests(unittest.TestCase):
    def test_exact_alignment_preserves_distinct_observations(self):
        first = observation("a.png", "Group  adults")
        second = observation("b.png", "GROUP adults", qualifier="2024")
        result = align_observations([first, second], namespace="test")
        self.assertEqual(result, align_observations([second, first], namespace="test"))
        self.assertEqual(len(result["entities"]), 2)
        self.assertTrue(all(len(e["charts"]) == 2 for e in result["entities"]))
        self.assertEqual({r["qualifiers"] for r in result["relations"]}, {"2023", "2024"})
        self.assertEqual({r["source"]["image"] for r in result["relations"]},
                         {"/original/a.png", "/original/b.png"})
        self.assertTrue(all(r["source"]["page_idx"] == 0 for r in result["relations"]))

    def test_generic_labels_and_reviewed_aliases(self):
        rows = [observation("a.png", "Urban", "Total"),
                observation("b.png", "Urban", "Total"),
                observation("c.png", "Urban residents", "Total")]
        aliases = [
            dict(kind="subject", chart_id="a.png", label="Urban", canonical="US urban residents"),
            dict(kind="subject", chart_id="c.png", label="Urban residents",
                 canonical="US urban residents"),
        ]
        result = align_observations(rows, namespace="test")
        self.assertEqual(len(result["entities"]), 6)
        self.assertTrue(any(c["label"] == "urban" for c in result["candidates"]))
        result = align_observations(rows, aliases=aliases, namespace="test")
        shared = [e for e in result["entities"] if len(e["charts"]) > 1]
        self.assertEqual(len(shared), 1)
        self.assertEqual({c["chart_id"] for c in shared[0]["charts"]}, {"a.png", "c.png"})
        self.assertTrue(all("underspecified_metric" in r["review_flags"]
                            for r in result["relations"]))

    def test_nested_geographic_scope_and_direction(self):
        rows = []
        for chart, geo, direction in [("a.png", "US", "favorable"),
                                      ("b.png", "Canada", "unfavorable")]:
            row = observation(chart, "Adults")
            row["slot_mode"] = "hierarchical"
            row["slots"].update(subject={"name": "Adults"},
                                metric={"target": "Opinion", "direction": direction},
                                qualifiers={"time": "2023", "geography": geo},
                                value={"number": 42, "unit": "%"})
            rows.append(row)
        result = align_observations(rows, namespace="test")
        self.assertEqual(len(result["entities"]), 4)
        self.assertEqual({r["metric_label"] for r in result["relations"]},
                         {"Opinion / favorable", "Opinion / unfavorable"})

    def test_export_checks_image_hash_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "a.png"
            image.write_bytes(b"fixture")
            row = observation("a.png", "Adults")
            source = root / "observations.jsonl"
            source.write_text(json.dumps(row), encoding="utf-8")
            meta = dict(chart_id="a.png", slot_mode="simple", image=row["image"],
                        sha256=hashlib.sha256(b"fixture").hexdigest(), status="partial")
            (root / "charts.jsonl").write_text(json.dumps(meta), encoding="utf-8")
            output = root / "aligned"
            summary = build(source, output, namespace="test", image_root=root)
            relation = json.loads((output / "relations.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(summary["relations"], 1)
            self.assertEqual(relation["review_flags"], ["partial_chart"])
            self.assertEqual(relation["source"]["assertion"], row["assertion"])
            self.assertEqual(relation["source"]["resolved_image"], str(image.resolve()))
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                build(source, output, namespace="test", image_root=root)
            (root / "charts.jsonl").unlink()
            build(source, output, namespace="test", image_root=root)
            standalone = json.loads((output / "relations.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(standalone["source"]["resolved_image"], str(image.resolve()))
            self.assertEqual(standalone["source"]["image_sha256"],
                             hashlib.sha256(b"changed").hexdigest())
