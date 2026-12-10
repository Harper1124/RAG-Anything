import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from raganything_chart.retrieval import custom_kg, prepare_index, retrieve, vector_hits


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
