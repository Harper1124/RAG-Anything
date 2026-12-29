import atexit
import hashlib
import importlib.util
import json
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch


def bar_image(percent):
    def png_chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    bar = b"\x25\x63\xeb" * percent + b"\xff\xff\xff" * (100 - percent)
    return (b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 100, 12, 8, 2, 0, 0, 0))
            + png_chunk(b"IDAT", zlib.compress((b"\x00" + bar) * 12))
            + png_chunk(b"IEND", b""))


@unittest.skipUnless(importlib.util.find_spec("lightrag"), "requires LightRAG")
class NativeChartIngestTest(unittest.IsolatedAsyncioTestCase):
    async def test_shared_entity_retrieves_both_charts_and_original_text(self):
        await self.check_ingestion()

    async def test_individual_fallback_keeps_chart_and_text_links(self):
        await self.check_ingestion(individual=True)

    async def test_frozen_simple_charts(self):
        for mode in ("context", "structured"):
            with self.subTest(mode=mode), patch.dict(os.environ, CHART_ASSERTION_MODE=mode, CHART_SLOT_MODE="simple"):
                await self.check_ingestion(frozen=mode)

    async def test_layered_header_and_point_provenance(self):
        with patch.dict(os.environ, CHART_SLOT_MODE="simple"):
            await self.check_ingestion(frozen="layered")

    async def check_ingestion(self, *, individual=False, frozen=None):
        import numpy as np
        from lightrag import LightRAG, QueryParam
        from lightrag.kg.shared_storage import initialize_pipeline_status, set_default_workspace
        from lightrag.utils import EmbeddingFunc, Tokenizer
        from raganything import RAGAnything, RAGAnythingConfig

        class ByteTokenizer:
            def encode(self, text):
                return list(text.encode())

            def decode(self, tokens):
                return bytes(tokens).decode(errors="replace")

        async def embed(texts):
            return np.tile([1.0, 0.0, 0.0, 0.0], (len(texts), 1))

        async def text_model(prompt, **kwargs):
            from raganything_chart.assertions import ASSERTION_SYSTEM

            if kwargs.get("system_prompt") == ASSERTION_SYSTEM:
                point = json.loads(prompt)["point"]
                age = point["subject"].removeprefix("Ages ")
                return f"In 2024, {point['value']} of Canadian adults aged {age} reported {point['metric']}."
            if kwargs.get("keyword_extraction") or "high_level_keywords" in prompt:
                return json.dumps(dict(high_level_keywords=["Community survey"],
                                       low_level_keywords=["Canadian adults"]))
            return (
                "entity<|#|>Canadian adults<|#|>group<|#|>Adults in Canada.\n"
                "entity<|#|>Community survey<|#|>event<|#|>A survey about community life.\n"
                "relation<|#|>Canadian adults<|#|>Community survey<|#|>participation<|#|>"
                "Canadian adults responded to the community survey.\n<|COMPLETE|>"
            )

        calls = []

        async def vision(prompt, **kwargs):
            calls.append(prompt)
            if "Context: " not in prompt:
                return json.dumps(dict(chart_context={"entities": ["Canadian adults"]}))
            context = json.loads(prompt.split("Context: ", 1)[1])
            transit = context["image_caption"] == ["transit"]
            return json.dumps(dict(incomplete=False, chart_context={"entities": ["Canadian adults"]},
                                   observations=[dict(
                subject="30-49" if transit else "Ages 50+",
                metric="Support for public transit" if transit
                else "Support for public parks", qualifiers="2024", visual="first bar",
                value="63%" if transit else "52%",
            )]))

        paragraph = "Canadian adults responded to the community survey about public parks and transit."
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(tmp)
        working_dir = str(root / "index")
        storage = LightRAG(
            working_dir=working_dir, workspace=root.name,
            tokenizer=Tokenizer("bytes", ByteTokenizer()),
            embedding_func=EmbeddingFunc(embedding_dim=4, max_token_size=4096, func=embed),
            llm_model_func=text_model, entity_extract_max_gleaning=0,
            enable_llm_cache=False,
        )
        await storage.initialize_storages()
        self.addAsyncCleanup(storage.finalize_storages)
        set_default_workspace(storage.workspace)
        await initialize_pipeline_status(workspace=storage.workspace)
        rag = RAGAnything(
            lightrag=storage, vision_model_func=vision,
            config=RAGAnythingConfig(working_dir=working_dir, enable_chart_processing=True,
                                     enable_table_processing=False, enable_equation_processing=False),
        )
        blocks = [dict(type="text", text=paragraph, page_idx=0)]
        for topic, percent in (("parks", 52), ("transit", 63)):
            image = root / f"{topic}.png"
            image.write_bytes(bar_image(percent))
            blocks.append(dict(
                type="image", is_chart=True, img_path=str(image), chart_id=topic,
                image_caption=[topic], page_idx=len(blocks),
            ))
        atexit.unregister(rag.close)
        if individual:
            self.enterContext(patch.object(
                rag, "_process_multimodal_content_batch_type_aware",
                side_effect=RuntimeError("exercise individual fallback"),
            ))
        # Supply a deterministic image encoder at the vision boundary. The
        # public ingestion path, graph merge and retrieval use real storage.
        with (
            patch.object(rag.doc_parser, "check_installation", return_value=True),
            patch("raganything_chart.image_payload", return_value="data:image/png;base64,mock"),
        ):
            if frozen:
                from raganything_chart import parse_response

                snapshot = {}
                for block in blocks[1:]:
                    image = Path(block["img_path"])
                    raw = await vision("Context: " + json.dumps(block))
                    record = parse_response(raw, image.name, mode="simple")
                    record["sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
                    record["chart_context"] = {"entities": ["Canadian adults"]}
                    if frozen == "layered":
                        record["study_population"] = "Canadian adults"
                        record["chart_context"]["entities"].append("Unsupported label")
                        record["entity_evidence"] = dict(
                            title="Community survey" if image.stem == "parks" else "Travel",
                            subtitle="Support by age", source_note="Survey of Canadian adults conducted in 2024.",
                        )
                    snapshot[block["chart_id"]] = record
                calls.clear()
                await rag._ensure_lightrag_initialized()
                rag.modal_processors["chart"].frozen_charts = snapshot
                rag.modal_processors["chart"].layered = frozen == "layered"
            await rag.insert_content_list(blocks, file_path="survey.pdf", doc_id="survey",
                                          display_stats=False)
            if frozen:
                self.assertFalse(calls)
                self.assertEqual(snapshot["parks"]["chart_id"], "parks.png")

        graph = storage.chunk_entity_relation_graph
        text_node = await graph.get_node("Canadian adults")
        self.assertIsNotNone(text_node)
        text_source = text_node["source_id"]
        text_neighbors = await graph.get_node_edges("Canadian adults")
        bridged = []
        for left, right in text_neighbors:
            edge = await graph.get_edge(left, right)
            if edge["keywords"] == "chart_text_related_entity":
                self.assertEqual(edge["source_id"], text_source)
                bridged.append(right if left == "Canadian adults" else left)
        self.assertEqual(len(bridged), 1)
        original = await storage.text_chunks.get_by_id(text_source)
        self.assertIn(paragraph, original["content"])
        self.assertEqual(original["file_path"], "survey.pdf")

        neighborhood = await storage.get_knowledge_graph(bridged[0], max_depth=3)
        observations = [n for n in neighborhood.nodes
                        if n.properties.get("entity_type") == "Observation"]
        charts = [n for n in neighborhood.nodes if n.id.startswith("Chart:")]
        self.assertEqual(len(observations), 2)
        self.assertEqual(len(charts), 2)
        image_sources = set()
        for observation in observations:
            chunk_id = observation.properties["source_id"]
            image_sources.add(chunk_id)
            chunk = await storage.text_chunks.get_by_id(chunk_id)
            self.assertTrue(chunk["is_multimodal"])
            percent = next(percent for topic, percent in (("parks", 52), ("transit", 63))
                           if str(root / f"{topic}.png") in chunk["content"])
            self.assertIn(f"{percent}%", chunk["content"])
            self.assertIn(f"{percent}%", observation.properties["description"])
            age = "50+" if percent == 52 else "30-49"
            if frozen == "layered":
                self.assertIn("Support by age", chunk["content"])
                self.assertIn("Survey of Canadian adults", chunk["content"])
                self.assertNotIn("Canadian adults", observation.properties["description"])
                self.assertIn(age, observation.properties["description"])
                self.assertFalse(await graph.has_edge(bridged[0], observation.id))
                continue
            if frozen == "context":
                self.assertIn("Population: Canadian adults", observation.properties["description"])
                self.assertNotIn("Respondent group:", observation.properties["description"])
            else:
                self.assertIn(f"Population: Canadian adults | Respondent group: {age}", observation.properties["description"])
            self.assertTrue(await graph.has_edge(bridged[0], observation.id))
        self.assertEqual(len(image_sources), 2)
        self.assertEqual({n.properties["source_id"] for n in charts}, image_sources)
        if frozen == "layered":
            self.assertNotIn("title", snapshot["parks"]["chart_context"])
            for chart in charts:
                description = chart.properties["description"]
                self.assertIn("Support by age", description)
                self.assertNotIn("first bar", description)
                self.assertFalse(await graph.has_edge(chart.id, "Community survey"))
        from_first_chart = await storage.get_knowledge_graph(charts[0].id, max_depth=4)
        self.assertIn(charts[1].id, {node.id for node in from_first_chart.nodes})
        status = await storage.doc_status.get_by_id("survey")
        self.assertEqual(set(status["chunks_list"]), image_sources | {text_source})
        self.assertEqual(len(status["chunks_list"]), 3)
        document_entities = await storage.full_entities.get_by_id("survey")
        self.assertIn("Canadian adults", document_entities["entity_names"])
        retrieved = await storage.aquery_data(
            "What does the survey say about Canadian adults?",
            QueryParam(mode="mix", top_k=12, chunk_top_k=3, enable_rerank=False,
                       hl_keywords=["Community survey"], ll_keywords=["Canadian adults"]),
        )
        contents = [c["content"] for c in retrieved["data"]["chunks"]]
        self.assertTrue(any(paragraph in content for content in contents))
        self.assertTrue(any("chart_text_related_entity" in r["keywords"]
                            for r in retrieved["data"]["relationships"]))
        for topic in ("parks", "transit"):
            self.assertTrue(any(str(root / f"{topic}.png") in content for content in contents))

        from reproduce.chart_native_mrag import inventory, retrieve_native

        chunk_sources = {text_source: "paragraph_00001_01"}
        for number, chunk_id in enumerate(sorted(image_sources), 1):
            chunk_sources[chunk_id] = f"chart_00001_0{number}"
        counts, observation_sources = await inventory(storage, chunk_sources)
        self.assertEqual(counts["shared_entity_count"], 1)
        self.assertEqual(len(counts["shared_populations"]), 1)
        self.assertEqual(counts["survey_population_edges"], 2)
        self.assertEqual(counts["text_bridge_count"], 2 if frozen == "layered" else 1)
        if frozen == "layered":
            self.assertEqual(counts["shared_observation_edges"], 0)
            direct, = [b for b in counts["text_bridges"] if "Community survey" in b["endpoints"]]
            self.assertEqual(len(direct["charts"]), 1)
            self.assertEqual(direct["paragraphs"], ["paragraph_00001_01"])
        chart_ids, paragraph_ids, paths = await retrieve_native(
            rag, "What does the survey say about Canadian adults?",
            {key: {"type": "image" if key.startswith("chart_") else "text"}
             for key in chunk_sources.values()},
            chunk_sources, observation_sources,
        )
        self.assertEqual(set(chart_ids + paragraph_ids), set(chunk_sources.values()))
        self.assertEqual(len(paths["selected_shared_entities"]), 1)
        self.assertEqual(len(paths["selected_shared_populations"]), 1)
        self.assertEqual(len(paths["selected_text_bridges"]), 2 if frozen == "layered" else 1)
