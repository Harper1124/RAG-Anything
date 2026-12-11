import asyncio
import unittest

from reproduce.chart_execute import REASON_CHART_SHA, answer, catalog, execute, read_points, resolve
from reproduce.chart_execute_eval import evaluate, numbers


def observation(key, value, period, group="fathers", chart="a"):
    source = dict(chart_id=chart, image_sha256="sha", obs_id=key, assertion=f"{group} = {value}")
    return dict(source=source, value=value, qualifiers=period, subject_label="Parents",
                respondent_groups=[dict(label=group)], metric_label="Employment", review_flags=[])


def fixture(*records):
    index = {"records": {i: dict(row=r) for i, r in enumerate(records)}}
    row = dict(id="q", question="Fathers?", ranked=[dict(chart_id="a", evidence=[records[0]])],
               subquestions=[dict(id=1, text="Fathers in July 2021", slots=dict(
                   metric=[dict(label="Employment")], time=["2021"]))])
    return row, catalog(index, {})


class ExecutionTests(unittest.TestCase):
    def test_frozen_chart_and_full_pool(self):
        row, charts = fixture(observation("one", "8%", "Apr 2021"),
                              observation("two", "4%", "Jul 2021"),
                              observation("three", "9%", "Jul 2021", "mothers"),
                              observation("four", "6%", "Jul 2021", chart="b"))
        part = answer(row, charts)["parts"][0]
        self.assertEqual(part["answer"], "4%")
        self.assertEqual(part["citations"], [dict(chart_id="a", obs_id="two")])
        self.assertEqual(part["provided_observation_ids"], ["two"])
        charts["a"]["two"]["source"]["image_sha256"] = "different"
        with self.assertRaises(ValueError):
            answer(row, charts)

    def test_unknown_period_and_conflict(self):
        for period in ("", "Jul 2022"):
            row, charts = fixture(observation("one", "12%", period))
            self.assertEqual(answer(row, charts)["status"], "insufficient")

    def test_selector_cannot_invent_number(self):
        row, charts = fixture(observation("one", "8%", "Jul 2021"),
                              observation("two", "4%", "Jul 2021"))

        async def complete(messages):
            return '{"ref":"E2","answer":"99%"}'

        result = asyncio.run(resolve(row, answer(row, charts), [], complete))
        self.assertEqual(result["parts"][0]["answer"], "4%")
        self.assertEqual(result["parts"][0]["citations"][0]["obs_id"], "two")

    def test_image_only(self):
        row, charts = fixture(observation("one", "8%", ""))

        calls = []
        async def complete(messages):
            calls.append(messages)
            year = 1989 if len(calls) == 1 else 2021
            return ('{"status":"supported","points":[{"panel":"Fathers","series":"Employment",'
                    '"year":%d,"month":"July","percent":15}]}' % year)

        result = asyncio.run(resolve(row, answer(row, charts), [(row["ranked"][0], {})], complete))
        self.assertEqual(result["parts"][0]["citations"], [dict(chart_id="a")])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["parts"][0]["answer"], "15%")
        self.assertEqual(result["parts"][0]["visual_points"][0]["year"], 2021)

    def test_correct_number_wrong_group(self):
        row, charts = fixture(observation("one", "8%", "Jul 2021"),
                              observation("two", "8%", "Jul 2021", "mothers"))
        result = answer(row, charts)
        p = result["parts"][0]
        p["provided_observation_ids"].append("two")
        p["citations"][0]["obs_id"] = "two"
        gold = dict(question=row["question"], note="", parts=[
            dict(id=1, question=p["question"], expected="8", observations=["one"], images=["a"])])
        grade = evaluate(row, result, gold, charts, False)["parts"][0]
        self.assertTrue(grade["correct"])
        self.assertFalse(grade["supported"])
        p["citations"][0]["chart_id"] = "outside"
        with self.assertRaises(ValueError):
            evaluate(row, result, gold, charts, False)

    def test_server_response_arrays_retry_with_enlarged_verified_region(self):
        import base64
        import io

        from PIL import Image

        source = io.BytesIO()
        Image.new("RGB", (840, 1036)).save(source, format="PNG")
        encoded = base64.b64encode(source.getvalue()).decode("ascii")
        image = dict(type="image_url", image_url=dict(url=f"data:image/png;base64,{encoded}"))
        refusal = '''```json
[{"status":"insufficient","blocked_at":["panel","series","year"],"reason":"tick unclear","points":[]}]
```'''
        point = '{"panel":"Mothers","series":"In school","year":"2021","month":null,"percent":4}'
        for first, second, status, expected in (
            (refusal, f"[{point}]", "insufficient", ["4%"]),
            ("unparseable reply", f"[{point}]", "invalid", ["4%"]),
            (refusal, f"[{point},{point}]", "insufficient", []),
        ):
            with self.subTest(first=first, second=second):
                part = dict(target=dict(groups=["mothers"], years=["2021"],
                                        categories=["in school"], months=[]), validation_errors=[])
                calls = []

                async def complete(messages):
                    images = [item for item in messages[-1]["content"] if item["type"] == "image_url"]
                    self.assertEqual(len(images), 1)
                    calls.append(images[0])
                    return first if len(calls) == 1 else second

                result = asyncio.run(read_points(part, {}, image, "03_02", complete,
                                                 source_sha=REASON_CHART_SHA))
                self.assertEqual([p["value"] for p in result], expected)
                initial, retry = part["visual_attempts"]
                self.assertEqual(initial["status"], status)
                if status == "insufficient":
                    self.assertEqual(initial["reported_stages"], ["panel", "series", "year"])
                self.assertEqual(retry["view"], "verified_region")
                crop_data = base64.b64decode(calls[1]["image_url"]["url"].split(",")[1])
                with Image.open(io.BytesIO(crop_data)) as crop:
                    self.assertGreater(crop.height, 1036)
                    self.assertLess(crop.width, crop.height)

    def test_arithmetic_and_placeholders(self):
        pair = [{"value": "12.1%"}, {"value": "12%"}]
        self.assertEqual(execute("difference", pair), "0.1 percentage points")
        self.assertEqual(execute("compare", pair), "higher")
        self.assertEqual(numbers("partial"), ())
        self.assertEqual(numbers("4%, 56%"), (4, 56))
        self.assertEqual(numbers("4 percentage points"), ())
