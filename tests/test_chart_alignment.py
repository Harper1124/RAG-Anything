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
    def test_reviewed_points_restore_a_held_chart_with_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = observation("a.png", "Education", "Unknown")
            (root / "a.png").write_bytes(b"fixture")
            manifest = dict(chart_id="a.png", image=original["image"], slot_mode="simple",
                            status="partial", sha256=hashlib.sha256(b"fixture").hexdigest())
            source = root / "observations.jsonl"
            source.write_text(json.dumps(original), encoding="utf-8")
            (root / "charts.jsonl").write_text(json.dumps(manifest), encoding="utf-8")
            metadata = root / "context.json"
            metadata.write_text(json.dumps({"a.png": {"review_reason": "known_binding_error"}}),
                                encoding="utf-8")
            annotations = root / "reviewed.json"
            declarations = {"a.png": dict(image_sha256=manifest["sha256"], points=[
                dict(subject="Adults", metric="Educational attainment", value="42%",
                     answer_category="College degree", groups=[["age", "30-49"]], mark="Left panel"),
            ])}
            annotations.write_text(json.dumps(declarations), encoding="utf-8")
            out = root / "out"
            summary = build(source, out, namespace="test", context_path=metadata,
                            reviewed_path=annotations, image_root=root)
            self.assertEqual(summary["reviewed_relations"], 1)
            self.assertEqual(summary["unresolved_observations"], 1)
            relation = json.loads((out / "relations.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(relation["source"]["extraction_origin"], "reviewed_image_transcription")
            self.assertEqual(relation["source"]["chart_status"], "partial")
            self.assertEqual(relation["answer_category"], "College degree")
            declarations["a.png"]["image_sha256"] = "wrong"
            annotations.write_text(json.dumps(declarations), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reviewed chart does not match"):
                build(source, out, namespace="test", context_path=metadata, reviewed_path=annotations)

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
        rows = [observation("a.png", "Urban"),
                observation("b.png", "Urban"),
                observation("c.png", "Urban residents")]
        aliases = [
            dict(kind="subject", chart_id="a.png", label="Urban", canonical="US urban residents"),
            dict(kind="subject", chart_id="c.png", label="Urban residents",
                 canonical="US urban residents"),
        ]
        result = align_observations(rows, namespace="test")
        self.assertEqual(len(result["entities"]), 4)
        self.assertTrue(any(c["label"] == "urban" for c in result["candidates"]))
        result = align_observations(rows, aliases=aliases, namespace="test")
        shared = [e for e in result["entities"] if e["kind"] == "subject" and len(e["charts"]) > 1]
        self.assertEqual(len(shared), 1)
        self.assertEqual({c["chart_id"] for c in shared[0]["charts"]}, {"a.png", "c.png"})

    def test_simple_roles_and_shared_groups(self):
        rows = [observation("a.png", "Urban", "Large homes"),
                observation("b.png", "Urban", "Rep/Lean Rep"),
                observation("c.png", "Age", "Ages 18-29 preference for less walkable communities")]
        common = {"population": "U.S. adults", "metric": "Housing preference"}
        contexts = {
            "a.png": dict(common, answers={"large homes": "Large homes"}),
            "b.png": dict(common, default_answer="Large homes"),
            "c.png": dict(common, default_answer="Large homes"),
        }
        result = align_observations(rows, namespace="test", contexts=contexts)
        self.assertFalse(result["unresolved"])
        edges = {r["source"]["chart_id"]: r for r in result["relations"]}
        self.assertEqual(len({r["metric_id"] for r in edges.values()}), 1)
        self.assertEqual(len({r["answer_category_id"] for r in edges.values()}), 1)
        self.assertEqual(edges["a.png"]["respondent_groups"][0],
                         edges["b.png"]["respondent_groups"][0])
        self.assertEqual(edges["b.png"]["metric_slots"], "Rep/Lean Rep")
        self.assertEqual(edges["b.png"]["respondent_groups"][1]["dimension"], "party")
        self.assertEqual(edges["c.png"]["respondent_groups"][0]["label"], "18-29")
        self.assertEqual(edges["c.png"]["subject_label"], "U.S. adults")

    def test_simple_unresolved_rows_keep_original_source(self):
        rows = [observation("a.png", "Urban", "Dem/Lean Dem"),
                observation("b.png", "Education", "Preference for less walkable communities"),
                observation("c.png", "Age", "Ages 18-29 preference for less walkable communities",
                            "Sep '19, Apr '23")]
        result = align_observations(rows, namespace="test", contexts={
            "c.png": dict(population="U.S. adults", point_dates=True),
        })
        self.assertEqual(result["entities"], [])
        self.assertEqual(result["relations"], [])
        held = {r["source"]["chart_id"]: r for r in result["unresolved"]}
        self.assertIn("missing_base_metric", held["a.png"]["reasons"])
        self.assertIn("panel_title_without_respondent_group", held["b.png"]["reasons"])
        self.assertIn("multiple_periods_for_value", held["c.png"]["reasons"])
        self.assertEqual(held["a.png"]["source"]["assertion"], rows[0]["assertion"])
        self.assertEqual(held["a.png"]["slots"], rows[0]["slots"])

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

    def test_simple_graph_exports_roles_without_promoting_unresolved_values(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "observations.jsonl"
            a = observation("a.png", "Urban", "Total")
            b = observation("b.png", "Education", "Unknown measure")
            source.write_text("\n".join(map(json.dumps, (a, b))), encoding="utf-8")
            empty_chart = dict(slot_mode="simple", chart_id="c.png",
                               image="/original/c.png", status="failed")
            (root / "charts.jsonl").write_text("\n".join(map(json.dumps, (
                dict(slot_mode="simple", chart_id=r["chart_id"], image=r["image"])
                for r in (a, b)
            ))) + "\n" + json.dumps(empty_chart), encoding="utf-8")
            context = root / "context.json"
            context.write_text(json.dumps({
                r: dict(topic="Housing", population="U.S. adults",
                        metric="Housing preference", default_answer="Large homes")
                for r in ("a.png", "b.png", "c.png")
            }), encoding="utf-8")
            out = root / "aligned"
            result = build(source, out, namespace="test", context_path=context)
            self.assertEqual(result["entity_types"]["Chart"], 3)
            self.assertEqual(result["entity_types"]["Observation"], 2)
            self.assertEqual(result["entity_types"]["Topic"], 1)
            self.assertEqual(result["relations"], 1)

            def exported(name):
                return [json.loads(r) for r in (out / f"{name}.jsonl").read_text(
                    encoding="utf-8",
                ).splitlines()]

            nodes = {e["entity_id"]: e for e in exported("entities")}
            edges = exported("graph_edges")
            self.assertTrue(all(e["source_id"] in nodes and e["target_id"] in nodes for e in edges))
            held, = exported("unresolved_observations")
            held_id = held["observation_entity_id"]
            self.assertEqual(nodes[held_id]["status"], "unresolved")
            self.assertFalse(any(e["source_id"] == held_id for e in edges))
            self.assertEqual([e["predicate"] for e in edges if e["target_id"] == held_id],
                             ["has_observation"])
            relation, = exported("relations")
            self.assertEqual(nodes[relation["observation_entity_id"]]["source"]["assertion"],
                             a["assertion"])
            self.assertEqual(
                {e["predicate"] for e in edges if e["source_id"] == relation["observation_entity_id"]},
                {"about_subject", "measures", "has_answer_category", "applies_to_group"},
            )
