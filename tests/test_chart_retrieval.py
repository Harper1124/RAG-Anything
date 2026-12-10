import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from raganything_chart.expansion import expand
from raganything_chart.retrieval import custom_kg, prepare_index, retrieve, vector_hits
from raganything_chart.subquestions import clause_matches, observation_years
from reproduce.chart_answer import generate_question, parse_answer, part_messages
from reproduce.chart_answer_eval import summarize, validate_judgment


def fixture():
    ref = {"chart_id": "a.png", "image": "/images/a.png", "chart_key": "chart"}
    nodes = []
    for key, kind, label in [
        ("chart", "chart", "a.png"), ("metric", "metric", "Housing preference"),
        ("group", "respondent_group", "Urban"), ("population", "subject", "Adults"),
        ("answer", "answer_category", "Large homes"), ("obs", "observation", "Urban = 42%"),
        ("held", "observation", "Unverified = 90%"),
    ]:
        nodes.append(dict(entity_id=key, kind=kind, entity_type=kind.title(), canonical_label=label,
                          source=ref, charts=[ref]))
    nodes[-1].update(status="unresolved")
    source = dict(ref, assertion="Urban = 42%", obs_id="original")
    nodes[-2].update(status="roles_extracted", source=source, value="42%", qualifiers="2023")
    edges = [dict(source_id=a, predicate=p, target_id=b) for a, p, b in [
        ("chart", "has_observation", "obs"), ("chart", "has_observation", "held"),
        ("obs", "measures", "metric"), ("obs", "about_subject", "population"),
        ("obs", "applies_to_group", "group"), ("obs", "has_answer_category", "answer"),
    ]]
    row = dict(observation_entity_id="obs", chart_entity_id="chart", subject_id="population",
               metric_id="metric", source=source, answer_category_id="answer", value="42%",
               qualifiers="2023", respondent_groups=[dict(entity_id="group")])
    return nodes, edges, [row]


class RetrievalTests(unittest.TestCase):
    def test_complementary_clause_evidence_with_independent_years(self):
        nodes, edges, rows = fixture()
        index = prepare_index(nodes, edges, rows)
        index["nodes"]["rent"] = dict(kind="metric", canonical_label="Apartment preference")

        def add_chart(key, metric, text, year):
            chart = key + "-chart"
            row = dict(rows[0], chart_entity_id=chart, observation_entity_id=key, metric_id=metric,
                       answer_category_id=None, qualifiers=year)
            row["source"] = dict(row["source"], chart_id=key + ".png", chart_key=chart, assertion=text)
            index["nodes"][chart] = dict(kind="chart", source=row["source"])
            index["nodes"][key] = dict(kind="observation")
            index["records"][key] = dict(
                row=row, ids=["population", "group", metric], text=text,
                tokens=text.casefold().split(),
            )

        add_chart("redundant", "metric", "Urban Housing preference", "2023")
        add_chart("complement", "rent", "Urban Apartment preference", "2019–2021")
        question = "Urban housing preference in 2023? What was apartment preference?"
        initial = retrieve(index, question, top_k=2)
        self.assertEqual({s["chart_id"] for s in initial["seeds"]}, {"a.png", "redundant.png"})
        result = expand(index, initial, top_k=2)
        self.assertEqual([c["slots"]["time"] for c in result["subquestions"]], [["2023"], []])
        self.assertEqual(result["ranked"][1]["chart_id"], "complement.png")
        self.assertEqual(set(result["ranked"][1]["evidence"][0]["subquestion_scores"]), {2})
        clauses, matches = clause_matches(index, question.replace("preference?", "preference that year?"))
        self.assertEqual(clauses[1]["slots"]["time"], ["2023"])
        self.assertNotIn("complement", matches)
        self.assertIn("2020", observation_years("2019–2021"))

    def test_bridge_adds_independent_chart_and_preserves_source(self):
        nodes, edges, rows = fixture()
        second = dict(rows[0], observation_entity_id="obs2", chart_entity_id="chart2")
        source = dict(second["source"], chart_id="b.png", chart_key="chart2",
                      image="/images/b.png", obs_id="second", assertion="Urban = 48%")
        second.update(source=source, value="48%")
        nodes.extend([
            dict(entity_id="chart2", kind="chart", canonical_label="b.png", source=source),
            dict(entity_id="obs2", kind="observation", status="roles_extracted",
                 source=source, value="48%", qualifiers="2023"),
        ])
        edges.extend(dict(
            source_id=e["source_id"].replace("obs", "obs2").replace("chart", "chart2"),
            predicate=e["predicate"], target_id="obs2" if e["target_id"] == "obs" else e["target_id"],
        ) for e in list(edges) if e["target_id"] != "held")
        index = prepare_index(nodes, edges, rows + [second])
        initial = retrieve(index, "Urban housing in 2023", top_k=1)
        result = expand(index, initial, top_k=2)
        self.assertEqual(len(result["ranked"]), 2)
        self.assertEqual(result["ranked"][0]["chart_id"], initial["seeds"][0]["chart_id"])
        new = result["ranked"][1]
        self.assertEqual(new["origin"], "expanded")
        paths = new["evidence"][0]["expansion_paths"]
        self.assertTrue(any(p["entity_id"] == "metric" for p in paths))
        self.assertTrue(all(p["target_chart_id"] == new["chart_id"] for p in paths))

    def test_answer_rejects_refs_outside_retrieved_charts(self):
        with self.assertRaisesRegex(ValueError, "citations"):
            parse_answer('{"answer":"42%","status":"supported","citations":["missing.png"]}', {"a.png"})
        raw = '{"answer":"42%","status":"partial","citations":["a.png"]}'
        self.assertEqual(parse_answer(raw, {"a.png"})["citations"], ["a.png"])

    def test_judge_cannot_credit_unanswered_parts(self):
        answer = dict(id="q", parts=[
            dict(id=1, status="supported", citations=[{"chart_id": "a.png"}]),
            dict(id=2, status="partial", answer="partial", citations=[]),
        ])
        answer["parts"][0]["answer"] = "42%"
        raw = json.dumps(dict(question_correct=True, parts=[
            dict(id=i, covered=True, correct=True, citations_support=True) for i in (1, 2)
        ]))
        judgment = validate_judgment(raw, answer)
        score = summarize([answer], {"q": judgment})
        self.assertEqual(score["answer_accuracy"], 0)
        self.assertEqual(score["subquestion_coverage"], 0.5)
        self.assertEqual(score["citation_support_rate"], 1)
        self.assertEqual(score["counts"]["subquestions"]["placeholder"], 1)

    def test_subquestion_filter_and_image_only_fallback(self):
        def pair(chart, obs, scores):
            candidate = dict(chart_id=chart, evidence=[
                dict(source=dict(obs_id=obs, assertion="relevant assertion"),
                     value="44%", subquestion_scores=scores),
            ])
            return candidate, {"type": "image_url"}

        charts = [pair("a.png", "a", {"1": 2}), pair("b.png", "b", {"2": 2})]
        question = "First value? What was the second?"
        _, refs = part_messages(question, dict(id=2, text="Second"), charts)
        self.assertEqual(set(refs), {"C1", "C1.E1", "b.png"})
        self.assertEqual(refs["C1.E1"]["obs_id"], "b")
        _, refs = part_messages(question, dict(id=3, text="Third"), charts)
        self.assertEqual(set(refs), {"C1", "C2", "a.png", "b.png"})


class AnswerTests(unittest.IsolatedAsyncioTestCase):
    async def test_independent_parts_retry_and_resolve_local_citations(self):
        candidate = dict(chart_id="a.png", evidence=[
            dict(source=dict(obs_id="raw-a", assertion="a relevant assertion"), value="44%",
                 subquestion_scores={"1": 2, "2": 1}),
        ])
        charts = [(candidate, dict(type="image_url", image_url={"url": "data:image/jpeg;base64,AA=="}))]
        question = dict(id="q", question="First value? What was the second?",
                        subquestions=[dict(id=1, text="First value", slots={"time": ["1989"]}),
                                      dict(id=2, text="What was the second", slots={"time": []})])
        seen = []

        async def complete(messages, max_tokens):
            target = json.loads(messages[1]["content"][0]["text"])
            seen.append((target["target_id"], target["target_years"]))
            if len(seen) == 1:
                return "44%"
            if len(seen) == 2:
                return '{"answer":"56%","status":"supported","citations":["C1.E1"]}'
            if target["target_id"] == 1:
                return 'Here is the result: {"answer":"44%","status":"supported","citations":["C1.E1"]}'
            return '```json\n{"answer":"60%","status":"supported","citations":["C1"]}\n```'

        result = await generate_question(question, charts, complete)
        self.assertEqual(seen, [(1, ["1989"]), (1, ["1989"]), (1, ["1989"]), (2, [])])
        self.assertEqual(result["status"], "supported")
        self.assertEqual([p["answer"] for p in result["parts"]], ["44%", "60%"])
        self.assertEqual(result["parts"][0]["citations"], [{"chart_id": "a.png", "obs_id": "raw-a"}])
        self.assertEqual(result["parts"][1]["citations"], [{"chart_id": "a.png"}])
        self.assertIn("numeric claim", result["parts"][0]["validation_errors"][1]["error"])

    def test_slots_time_and_provenance(self):
        index = prepare_index(*fixture())
        self.assertNotIn("held", index["nodes"])
        output = retrieve(index, "Urban housing in 2023")
        self.assertEqual(output["slots"]["respondent_group"][0]["entity_id"], "group")
        self.assertEqual(output["seeds"][0]["evidence"][0]["source"]["obs_id"], "original")
        self.assertEqual(retrieve(index, "Urban housing in 2020")["seeds"], [])
        self.assertEqual(retrieve(index, "suburban")["seeds"], [])
        self.assertEqual(retrieve(index, "unrelated", vector_ids=["obs"])["seeds"][0]["chart_id"], "a.png")

    def test_invalid_edge_and_custom_sources(self):
        nodes, edges, rows = fixture()
        kg = custom_kg(prepare_index(nodes, edges, rows))
        ids = {c["source_id"] for c in kg["chunks"]}
        self.assertTrue(all(r["source_id"] in ids for r in kg["relationships"] + kg["entities"]))
        self.assertNotIn("Unverified", json.dumps(kg))
        with self.assertRaises(ValueError):
            prepare_index(nodes, edges[:-1], rows)


@unittest.skipUnless(importlib.util.find_spec("lightrag"), "requires LightRAG")
class StorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_reopen_custom_graph(self):
        import numpy as np
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        class Tokenizer:
            def encode(self, text):
                return list(text.encode())

        async def embed(texts, **kwargs):
            return np.ones((len(texts), 8), dtype=np.float32)

        async def llm(*args, **kwargs):
            raise AssertionError("LLM should not run")

        with tempfile.TemporaryDirectory() as work:
            for inserting in (True, False):
                rag = LightRAG(working_dir=work, tokenizer=Tokenizer(), llm_model_func=llm,
                               embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=512, func=embed))
                await rag.initialize_storages()
                try:
                    if inserting:
                        await rag.ainsert_custom_kg(custom_kg(prepare_index(*fixture())))
                    self.assertTrue(await rag.chunk_entity_relation_graph.has_edge("chart", "obs"))
                    self.assertIn("obs", await vector_hits(rag, "housing", 10))
                finally:
                    await rag.finalize_storages()
