"""No dataset or remote service required."""

import base64
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image

from raganything_chart import FIELDS, extract, image_payload, normalize, parse_response
from reproduce.chart_pipeline import offline, online, run

ROW = dict(
    source={"mark": "Total / Economy"},
    visual={"chart_type": "bar", "color": "blue"},
    subject={"name": "U.S. adults", "type": "population"},
    metric={"target": "Economy", "statistic": "share", "direction": "top priority"},
    qualifiers={"time": "2022", "denominator": "All US adults"},
    value={"number": 52, "unit": "%", "read_method": "printed"},
)


def point(number, unit="%"):
    return dict(ROW, value=dict(ROW["value"], number=number, unit=unit))
def fixture(fmt):
    buf = io.BytesIO()
    Image.new("RGBA", (32, 24), (0, 0, 0, 0)).save(buf, format=fmt)
    return buf.getvalue()


PNG = fixture("PNG")


def response(*rows):
    return json.dumps({"observations": rows, "incomplete": False})


class ChartTests(unittest.IsolatedAsyncioTestCase):
    def test_webp_transcode(self):
        for mode, expected in [("auto", "png"), ("jpeg", "jpeg")]:
            prefix, payload = image_payload(fixture("WEBP"), mode).split(",")
            self.assertEqual(prefix, f"data:image/{expected};base64")
            with Image.open(io.BytesIO(base64.b64decode(payload))) as img:
                self.assertEqual(img.format, expected.upper())
                self.assertEqual(img.size, (32, 24))
                self.assertEqual(img.getpixel((0, 0)), (255, 255, 255))

    async def test_corrupt_image(self):
        vision = AsyncMock()
        with self.assertRaises(OSError):
            await extract(PNG[:15], "broken", vision)
        vision.assert_not_awaited()

    def test_slots(self):
        self.assertEqual(normalize(normalize(ROW)), normalize(ROW))
        for value, expected in [(0, 0), ("−1.25", -1.25), ("1,234", 1234), ("52％", 52)]:
            self.assertEqual(normalize(point(value))["value"]["number"], expected)
        for value in [None, True, "10-20", "≈5", "NaN", float("inf")]:
            with self.assertRaises(ValueError):
                normalize(point(value))
        with self.assertRaises(ValueError):
            normalize(point("10%", "USD"))

    def test_no_time_keeps_other_qualifiers(self):
        row = dict(point("52.00"), qualifiers={"filters": ["age 18+"]},
                   source={"mark": "Total", "doc_id": "invented"})
        raw = json.dumps({"shared": {"qualifiers": {
            "geography": "US", "denominator": "All respondents"
        }}, "observations": [row]})
        result = parse_response(raw, "A", doc_id="report", page_idx=0)
        self.assertEqual(result["status"], "ok")
        obs = result["observations"][0]
        self.assertEqual(obs["slots"]["source"], dict(
            doc_id="report", chart_id="A", page_idx=0, mark="Total"))
        self.assertEqual(obs["slots"]["value"]["precision"], 2)
        self.assertEqual(obs["slots"]["qualifiers"], dict(
            time=None, time_status="not_specified", geography="US",
            denominator="All respondents", filters=["age 18+"]))
        self.assertNotIn("time:", obs["assertion"])
        for term in ["US", "All respondents", "age 18+"]:
            self.assertIn(term, obs["assertion"])

    def test_local_scope_and_date_override(self):
        for status in ("not_applicable", "unreadable"):
            local = dict(ROW, qualifiers=dict(time=None, time_status=status, filters=[]))
            slots = normalize(local, shared={"qualifiers": ROW["qualifiers"]})
            self.assertIsNone(slots["qualifiers"]["time"])
            self.assertEqual(slots["qualifiers"]["time_status"], status)
        a = dict(ROW, qualifiers={"geography": "A"})
        b = dict(ROW, qualifiers={"geography": "B"})
        self.assertEqual(len(parse_response(response(a, b), "C")["observations"]), 2)

    def test_identity_conflicts_and_missing_data(self):
        good = parse_response(json.dumps(ROW), "A")["observations"][0]
        other = dict(point(0), qualifiers={"time": 2024})
        result = parse_response(response(ROW, ROW, other, {}, point(None)), "A")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(len(result["observations"]), 2)
        self.assertEqual(result["observations"][0], good)
        self.assertIn("52%", good["assertion"])
        self.assertNotEqual(parse_response(response(ROW), "B")["observations"][0]["obs_id"],
                            good["obs_id"])
        self.assertEqual(parse_response(response(ROW, point(72)), "A")["status"],
                         "failed")
        self.assertEqual(parse_response(response(), "A")["status"], "failed")

    async def test_repair(self):
        vision = AsyncMock(side_effect=["bad", response(ROW)])
        result = await extract(PNG, "A", vision)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(vision.await_count, 2)
        vision = AsyncMock(side_effect=[response(ROW, {}), RuntimeError("offline")])
        self.assertEqual((await extract(PNG, "A", vision))["status"], "partial")

    def setup_paths(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        data = root / "input"
        data.mkdir()
        (data / "a.png").write_bytes(PNG)
        return SimpleNamespace(data=data, work=root / "out", limit=None, model="mock",
                               max_tokens=4096, host="https://mock.invalid/v1",
                               force=False, retry_partial=False, retries=0, image_format="auto")

    async def test_resume_replay_validate(self):
        args = self.setup_paths()
        (args.data / "nested").mkdir()
        (args.data / "nested/a.png").write_bytes(PNG)
        vision = AsyncMock(side_effect=[response(ROW), "bad", response(ROW)])
        self.assertEqual(await run(args, vision), 1)
        self.assertEqual(await run(args, vision), 0)
        self.assertEqual(vision.await_count, 3)
        self.assertEqual(offline(args.work, True), 0)
        self.assertEqual(offline(args.work, False), 0)
        output = args.work / "observations.jsonl"
        rows = [json.loads(s) for s in output.read_text(encoding="utf8").splitlines()]
        self.assertEqual([r["chart_id"] for r in rows], ["a.png", "nested/a.png"])
        self.assertEqual(set(rows[0]["slots"]), set(FIELDS))
        charts = args.work / "charts.jsonl"
        charts.write_text(charts.read_text(encoding="utf8").replace("52%", "91%"),
                          encoding="utf8")
        with self.assertRaises(ValueError):
            offline(args.work, False)

    @unittest.skipUnless(importlib.util.find_spec("openai"), "requires openai SDK")
    async def test_openai_request(self):
        import httpx
        import openai

        args = self.setup_paths()

        def handler(request):
            body = json.loads(request.content)
            self.assertEqual(body["model"], args.model)
            url = body["messages"][1]["content"][1]["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/png;base64,"))
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 1, "model": "mock",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": response(ROW)}}],
            })

        client = openai.AsyncOpenAI(api_key="mock", base_url=args.host,
                                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        with patch("openai.AsyncOpenAI", return_value=client):
            self.assertEqual(await online(args), 0)

    @unittest.skipUnless(importlib.util.find_spec("lightrag"), "requires RAG-Anything dependencies")
    async def test_rag_processor(self):
        from raganything.modalprocessors import ChartModalProcessor
        from raganything.utils import get_processor_for_type

        args = self.setup_paths()
        processor = ChartModalProcessor.__new__(ChartModalProcessor)
        processor.lightrag = SimpleNamespace(working_dir=args.work)
        processor.modal_caption_func = AsyncMock(return_value=response(ROW))
        item = {"type": "image", "img_path": str(args.data / "a.png"), "is_chart": True}
        registry = {"image": object(), "chart": processor}
        self.assertIs(get_processor_for_type(registry, "image", item), processor)
        self.assertIs(get_processor_for_type(registry, "image", {}), registry["image"])
        text, info = await processor.generate_description_only(item, item_info={"doc_id": "A"})
        self.assertIn("52%", text)
        self.assertEqual(info["chart_status"], "ok")
        self.assertEqual(len(list((args.work / "chart_records").glob("*.json"))), 1)
