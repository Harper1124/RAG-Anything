"""No dataset or remote service required."""

import base64
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image

from raganything_chart import FIELDS, extract, image_payload, normalize_nested, parse_response, slot_mode
from raganything_chart import PROMPTS, SYSTEM, TABLE_RETRY
from raganything_chart.response_json import decode
from reproduce.chart_pipeline import compare, diagnose, offline, online, render_cached, run

NESTED = dict(
    source={"mark": "Total / Economy"},
    visual={"chart_type": "bar", "color": "blue"},
    subject={"name": "U.S. adults", "type": "population"},
    metric={"target": "Economy", "statistic": "share", "direction": "top priority"},
    qualifiers={"time": "2022", "denominator": "All US adults"},
    value={"number": 52, "unit": "%", "read_method": "printed"},
)


def point(number, unit="%"):
    return dict(NESTED, value=dict(NESTED["value"], number=number, unit=unit))


ROW = dict(visual="blue bar", subject="U.S. adults", metric="Economy is a top priority",
           qualifiers="All US adults, 2022", value="52%")
HIER = {
    "chart": {"type": "bar", "unit": "%", "metric": "Economy",
              "qualifiers": {"population": "All US adults", "geography": "US", "time": "2022"}},
    "series": [{"id": "S1", "label": "Top priority", "color": "blue",
                "qualifiers": {"time": "2023"}}],
    "observations": [{"subject": "U.S. adults", "series": "S1", "value": "52.00"}],
}


def fixture(fmt):
    buf = io.BytesIO()
    Image.new("RGBA", (32, 24), (0, 0, 0, 0)).save(buf, format=fmt)
    return buf.getvalue()


PNG = fixture("PNG")


def response(*rows):
    return json.dumps({"chart_context": {"entities": ["Example organization"]},
                       "observations": rows, "incomplete": False})


class ChartTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, CHART_SLOT_MODE="simple", CHART_ASSERTION_MODE="structured")
        env.start()
        self.addCleanup(env.stop)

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
        self.assertEqual(normalize_nested(normalize_nested(NESTED)), normalize_nested(NESTED))
        for value, expected in [(0, 0), ("−1.25", -1.25), ("1,234", 1234), ("52％", 52)]:
            self.assertEqual(normalize_nested(point(value))["value"]["number"], expected)
        for value in [None, True, "10-20", "≈5", "NaN", float("inf")]:
            with self.assertRaises(ValueError):
                normalize_nested(point(value))
        with self.assertRaises(ValueError):
            normalize_nested(point("10%", "USD"))

    def test_simple_slots(self):
        row = dict(ROW, qualifiers="Canadian respondents aged 18-29",
                   source={"doc_id": "invented"})
        result = parse_response(response(row), "A", doc_id="report", page_idx=0)
        obs = result["observations"][0]
        self.assertEqual(obs["slots"]["source"], dict(
            doc_id="report", chart_id="A", page_idx=0))
        self.assertEqual(set(obs["slots"]), set(FIELDS))
        for k in ROW:
            self.assertEqual(obs["slots"][k], row[k])
            self.assertIn(row[k], obs["assertion"])
        for bad in [dict(ROW, visual={}), dict(ROW, value="10-20"), NESTED]:
            self.assertEqual(parse_response(response(bad), "A")["status"], "failed")
        for value in ["0", "52.00%", "$1,234.20", "−2.5 million"]:
            item = parse_response(response(dict(ROW, value=value)), "A")["observations"][0]
            self.assertEqual(item["slots"]["value"], value)

    def test_hierarchy_inheritance(self):
        base = HIER["observations"][0]
        points = [base, dict(base, subject="18+", qualifiers={
            "time": None, "filters": ["age 18+"], "denominator": "Adults 18+"}),
            dict(base, series="unknown")]
        raw = json.dumps(dict(HIER, observations=points))
        result = parse_response(raw, "A", mode="hierarchical")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["extraction"]["series"], HIER["series"])
        a, b = result["observations"]
        self.assertEqual(a["slots"]["qualifiers"]["time"], "2023")
        self.assertEqual(a["slots"]["value"]["precision"], 2)
        for term in ("Economy", "Top priority", "blue", "2023", "52.00%"):
            self.assertIn(term, a["assertion"])
        self.assertIsNone(b["slots"]["qualifiers"]["time"])
        self.assertNotIn("time:", b["assertion"])
        for term in ("US", "Adults 18+", "age 18+"):
            self.assertIn(term, b["assertion"])
        with self.assertRaises(ValueError):
            parse_response(json.dumps(dict(HIER, series=HIER["series"] * 2)),
                           "A", mode="hierarchical")

    def test_series_id_variants(self):
        payload = dict(HIER, series=[{"id": 0, "label": "Positive"}],
                       observations=[{"subject": "Adults", "value": "52", "series_id": "0",
                                      "qualifiers": {"filters": "age 18+"}}])
        record = parse_response(json.dumps(payload), "A", mode="hierarchical")
        self.assertEqual(record["status"], "ok")
        self.assertIn("age 18+", record["observations"][0]["assertion"])

    def test_prompts_have_no_example_facts(self):
        for prompt in (*PROMPTS.values(), TABLE_RETRY):
            for token in ("Canada", "transport", "18-29", "52%", "blue bar", "S1"):
                self.assertNotIn(token, SYSTEM + prompt)

    def test_json_repairs_are_string_aware(self):
        literal = 'https://chart.test/a//b /* keep */ "quote" ,} #fff'
        raw = '{"label":' + json.dumps(literal) + ', // note\n"n":[1,/* note */],}'
        value, changes = decode(raw)
        self.assertEqual(value, {"label": literal, "n": [1]})
        self.assertEqual(changes, ["comment", "trailing_comma"])
        self.assertEqual(decode(json.dumps(value)), (value, []))
        with self.assertRaises(json.JSONDecodeError):
            decode('{"observations":[{"subject":"broken" // incomplete')

    def test_cache_period_quote_and_comment(self):
        raw = json.dumps(HIER, indent=2).replace('"2023"', '"Apr \'23\'')
        raw = raw.replace('"blue",', '"blue", // color')
        result = parse_response(raw, "x", mode="hierarchical")
        self.assertEqual(result["json_repairs"], ["comment", "period_quote"])
        self.assertEqual(result["observations"][0]["slots"]["qualifiers"]["time"], "Apr '23")

    def test_label_reference_requires_unique_match(self):
        row = {"subject": "Group", "series": "Total", "value": 3, "mark": 1989}
        payload = dict(HIER, series=[{"id": "T", "label": "Total"}], observations=[row])
        result = parse_response(json.dumps(payload), "x", mode="hierarchical")
        self.assertEqual(result["observations"][0]["slots"]["source"]["mark"], "1989")
        payload["series"] = [{"id": "T", "label": "Total favorable"},
                             {"id": "U", "label": "Total unfavorable"}]
        result = parse_response(json.dumps(payload), "x", mode="hierarchical")
        self.assertEqual(result["status"], "failed")
        self.assertIn("ambiguous", result["errors"][0]["reason"])

    def test_year_axis_requires_point_binding(self):
        chart = dict(type="line", metric="Share", x_axis=["1989", "2000", "2010", "2021"],
                     y_axis=[0, 50], unit="%")
        point = dict(subject=None, series="S1", value=28)
        payload = dict(chart=chart, series=[dict(id="S1", label="Mothers")],
                       observations=[point, dict(point, x=1989), dict(point, mark="2000", value=23)])
        record = parse_response(json.dumps(payload), "line", mode="hierarchical")
        self.assertEqual(record["status"], "partial")
        self.assertIn("exact year", record["errors"][0]["reason"])
        rows = [obs["slots"] for obs in record["observations"]]
        self.assertEqual([s["qualifiers"]["time"] for s in rows], ["1989", "2000"])
        self.assertEqual(rows[0]["visual"]["y_axis"], "0 | 50")
        self.assertEqual(rows[0]["subject"]["name"], "Mothers")

    def test_nested_chart_layout(self):
        nested = {"chart": dict(HIER["chart"], series=HIER["series"],
                                observations=HIER["observations"], incomplete=False)}
        record = parse_response(json.dumps(nested), "A", mode="hierarchical")
        sibling = parse_response(json.dumps(HIER), "A", mode="hierarchical")
        self.assertEqual(record["observations"], sibling["observations"])
        self.assertEqual(record["extraction"], nested)
        nested["chart"]["incomplete"] = True
        self.assertEqual(parse_response(json.dumps(nested), "A", mode="hierarchical")["status"],
                         "partial")
        with self.assertRaisesRegex(ValueError, "conflicting observations"):
            parse_response(json.dumps(dict(nested, observations=[])), "A", mode="hierarchical")

    async def test_recover_nested_failed_cache(self):
        args = self.setup_paths()
        args.slot_mode = "hierarchical"
        nested = {"chart": dict(HIER["chart"], series=HIER["series"],
                                observations=HIER["observations"], incomplete=False)}
        vision = AsyncMock(return_value=json.dumps(nested))
        with patch("raganything_chart.parse_response",
                   side_effect=ValueError("expected an observations array")):
            self.assertEqual(await run(args, vision), 1)
        self.assertEqual(offline(args.work, True), 0)
        self.assertEqual(offline(args.work, False), 0)
        row = json.loads((args.work / "observations.jsonl").read_text(encoding="utf-8"))
        self.assertIn("52.00%", row["assertion"])
        vision.assert_awaited_once()

    async def test_diagnose_without_export(self):
        args = self.setup_paths()
        args.slot_mode = "hierarchical"
        raw = '{"chart":{}\n[truncated: increase --max-tokens]'
        self.assertEqual(await run(args, AsyncMock(return_value=raw)), 1)
        (args.work / "charts.jsonl").unlink()
        with patch("sys.stdout", new_callable=io.StringIO) as stream:
            self.assertEqual(diagnose(args.work, 1), 0)
        self.assertIn("Model output truncated", stream.getvalue())
        self.assertIn("Cached responses: 1", stream.getvalue())
        self.assertEqual(offline(args.work, True), 1)
        self.assertTrue((args.work / "charts.jsonl").exists())

    async def test_mode_isolation(self):
        args = self.setup_paths()
        os.environ["CHART_SLOT_MODE"] = "hierarchical"
        vision = AsyncMock(return_value=json.dumps(HIER))
        self.assertEqual(await run(args, vision), 0)
        self.assertIn("series", vision.await_args.args[0])
        os.environ["CHART_SLOT_MODE"] = "simple"
        self.assertEqual(offline(args.work, True), 0)
        self.assertEqual(offline(args.work, False), 0)
        with self.assertRaisesRegex(ValueError, "separate"):
            await run(args, vision)
        args.slot_mode = "hierarchical"
        self.assertEqual(await run(args, vision), 0)
        self.assertEqual(vision.await_count, 1)
        with self.assertRaises(ValueError):
            slot_mode("typo")

    async def test_compare_same_images(self):
        args = self.setup_paths()
        first = args.work
        await run(args, AsyncMock(return_value=response(ROW)))
        args.work = first.parent / "hierarchical"
        args.slot_mode = "hierarchical"
        await run(args, AsyncMock(return_value=json.dumps(HIER)))
        with patch("sys.stdout", new_callable=io.StringIO) as stream:
            compare(first, args.work)
            pair = json.loads(stream.getvalue())
        self.assertEqual(pair["simple"]["count"], 1)
        self.assertEqual(pair["simple"]["errors"], {})
        self.assertFalse(pair["simple"]["table_retry"])
        self.assertIn("52.00%", pair["hierarchical"]["assertions"][0])
        (args.data / "a.png").write_bytes(fixture("WEBP"))
        await run(args, AsyncMock(return_value=json.dumps(HIER)))
        with self.assertRaisesRegex(ValueError, "Different source"):
            compare(first, args.work)

    def test_identity_conflicts_and_missing_data(self):
        good = parse_response(json.dumps(ROW), "A")["observations"][0]
        other = dict(ROW, value="0%", qualifiers="2024")
        result = parse_response(response(ROW, ROW, other, {}, dict(ROW, value=None)), "A")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(len(result["observations"]), 2)
        self.assertEqual(result["observations"][0], good)
        self.assertIn("52%", good["assertion"])
        self.assertNotEqual(parse_response(response(ROW), "B")["observations"][0]["obs_id"],
                            good["obs_id"])
        self.assertEqual(parse_response(response(ROW, dict(ROW, value="72%")), "A")["status"],
                         "failed")
        self.assertEqual(parse_response(response(), "A")["status"], "failed")

    async def test_stacked_panels_retry(self):
        # Manually transcribed response fixture for chart_00003_03.
        subjects = ["Stay-at-home / To care for home/family",
                    "Stay-at-home / For other reason", "Working"]

        def panel(topic, labels, values):
            return dict(metric=topic, columns=labels, axis="category", unit="%",
                        time="2019-21", population="Fathers",
                        rows=[dict(subject=s, values=v) for s, v in zip(subjects, values)])

        tables = [
            panel("Education", ["Bachelor’s +", "Some college", "HS or less"],
                  [[27, 24, 49], [21, 26, 53], [42, 24, 34]]),
            panel("Poverty", ["Not living in poverty", "Living in poverty"],
                  [[60, 40], [59, 41], [95, 5]]),
        ]
        for mode in ("simple", "hierarchical"):
            bad = (response(ROW, dict(ROW, value="72%")) if mode == "simple" else
                   json.dumps(dict(HIER, observations=HIER["observations"] +
                                   [dict(HIER["observations"][0], value="72")])))
            raw = json.dumps(dict(chart_context={"entities": ["Example organization"]},
                                  panels=tables, incomplete=False))
            vision = AsyncMock(side_effect=[bad, raw])
            record = await extract(PNG, "A", vision, mode=mode)
            self.assertIn(TABLE_RETRY, vision.await_args.args[0])
            self.assertEqual(record.pop("vlm_attempts"), [bad, raw])
            self.assertEqual(record.pop("selected_vlm_attempt"), 1)
            record.pop("visual_checks")
            parsed = parse_response(raw, "A", mode=mode)
            self.assertEqual([o["slots"] for o in record["observations"]],
                             [o["slots"] for o in parsed["observations"]])
            self.assertEqual(record["status"], "ok")
            rows = record["observations"]
            self.assertEqual(len(rows), 15)
            self.assertTrue(all("2019-21" in r["assertion"] for r in rows))
            if mode == "simple":
                self.assertIn("Subject: Working | Metric: Poverty / Not living in poverty", rows[-2]["assertion"])
                self.assertIn("Value: 95%", rows[-2]["assertion"])
                self.assertIn("Value: 5%", rows[-1]["assertion"])
            else:
                self.assertIn("Working | Poverty / Not living in poverty = 95%", rows[-2]["assertion"])
                self.assertIn("Working | Poverty / Living in poverty = 5%", rows[-1]["assertion"])

    async def test_truncation_retry_preserves_date_and_gaps(self):
        panel = dict(axis="time", metric="Rate", unit="%", columns=[2020, 2021],
                     rows=[dict(subject="A", values=[None, "7.00"]),
                           dict(subject="B", values=[6])])
        raw = json.dumps(dict(chart_context={"entities": ["Example organization"]}, panels=[panel]))
        for mode in ("simple", "hierarchical"):
            vision = AsyncMock(side_effect=["{[truncated: increase --max-tokens]", raw])
            result = await extract(PNG, "A", vision, mode=mode)
            self.assertIn(TABLE_RETRY, vision.await_args.args[0])
            self.assertEqual(result["status"], "partial")
            self.assertEqual(len(result["observations"]), 1)
            assertion = result["observations"][0]["assertion"]
            self.assertIn("2021", assertion)
            self.assertIn("7.00%", assertion)
            self.assertEqual(len(result["errors"]), 2)

    async def test_repair(self):
        vision = AsyncMock(side_effect=["bad", response(ROW)])
        result = await extract(PNG, "A", vision)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(vision.await_count, 2)
        vision = AsyncMock(side_effect=[response(ROW, {}), RuntimeError("offline")])
        self.assertEqual((await extract(PNG, "A", vision))["status"], "partial")

    async def test_simple_named_population_and_single_cell_retry(self):
        # Chart-MRAG panel layouts and printed values. Model replies are replayed.
        conflict = "Religious and non-religious people"
        groups = {
            conflict: [55, 60, 67],
            "Arab Israelis and Jewish Israelis": [70, 66, 80],
            "People who support different political parties": [56, 51, 63],
            "People on the political left and right": [74, 74, 75],
        }
        housing = {
            "Total": [42, 57], "Urban": [57, 42], "Suburban": [43, 56], "Rural": [25, 74],
            "White": [39, 60], "Black": [45, 54], "Hispanic": [48, 51], "Asian*": [62, 37],
            "Ages 18-29": [55, 45], "Ages 30-49": [38, 61], "Ages 50-64": [35, 63], "65+": [43, 55],
            "Postgrad": [54, 45], "College grad": [47, 53], "Some college": [37, 62],
            "HS or less": [39, 60], "Rep/Lean Rep": [27, 72], "Conserv": [22, 77],
            "Mod/Lib": [36, 63], "Dem/Lean Dem": [56, 43], "Cons/Mod": [49, 51], "Liberal": [65, 35],
        }
        cases = [
            ("chart_00001_03", "Israeli adults", "group", "Very strong or strong conflicts",
             ["Ages 50+", "30-49", "18-29"], groups, "[55,60]%"),
            ("chart_00002_06", "U.S. adults", "category", "Community preference",
             ["Smaller and closer", "Larger and farther apart"], housing, "42; 57"),
        ]
        for chart_id, population, axis, metric, columns, values, malformed_value in cases:
            with self.subTest(chart=chart_id):
                first = dict(_chart_context={"entities": [f"{population} conducted survey by Pew"]},
                             observations=[dict(ROW, value=malformed_value)], incomplete=True)
                table = dict(panels=[dict(metric=metric, unit="%", axis=axis, columns=columns,
                                          rows=[dict(subject=key, values=row) for key, row in values.items()])],
                             incomplete=False)
                metadata = dict(chart_context={"entities": [population]})
                vision = AsyncMock(side_effect=[json.dumps(r) for r in (first, table, metadata)])
                result = await extract(PNG, chart_id, vision, mode="simple",
                                       context={"_neighbor_text": "Do not copy this context."})
                self.assertEqual(result["study_population"], population)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(vision.await_count, 3)
                self.assertNotIn("Do not copy this context.", vision.await_args_list[-1].args[0])
                self.assertIn(TABLE_RETRY, vision.await_args_list[1].args[0])
                expected = {(f"{row} / {column}", f"{value}%")
                            for row, cells in values.items() for column, value in zip(columns, cells)}
                observed = {(r["slots"]["visual"], r["slots"]["value"]) for r in result["observations"]}
                self.assertEqual(observed, expected)
                if axis == "group":
                    self.assertIn("Population: Israeli adults | Respondent group: 50+", result["observations"][0]["assertion"])
                    self.assertIn("Respondent group: 30-49", result["observations"][1]["assertion"])
                    self.assertIn(conflict, result["observations"][0]["slots"]["qualifiers"])

                if axis == "group":
                    initial = [dict(subject=row, metric=f"{metric} among {column}", value=f"{value}%",
                                    visual="dot", qualifiers=None)
                               for row, cells in values.items() for column, value in zip(columns, cells)]
                    initial[3]["value"], initial[4]["value"] = initial[4]["value"], initial[3]["value"]
                    initial[6]["value"], initial[7]["value"] = initial[7]["value"], initial[6]["value"]
                    initial[-2]["value"] = initial.pop()["value"]
                else:
                    columns = ["Smaller and closer to each other, but schools, stores and restaurants are within walking distance",
                               "Larger and farther apart, but schools, stores and restaurants are several miles away"]
                    initial = [dict(subject=row, metric=option, value=f"{value}%", visual="bar", qualifiers=None)
                               for row, cells in values.items() for option, value in zip(columns, cells)]
                initial_raw = json.dumps(dict(observations=initial, incomplete=False,
                                              chart_context={"entities": cases[0][4] if axis == "group" else list(values)}))
                probe = Path(__file__).resolve().parents[1] / "exp/chart_simple_cell_probe" / chart_id / "cache"
                if cached := next(probe.glob("*.json"), None):
                    initial_raw = json.loads(cached.read_text(encoding="utf-8"))["raw"][0]
                replies = [initial_raw, json.dumps(table), json.dumps(metadata)] if axis == "group" else [
                    initial_raw, json.dumps(metadata)]
                vision = AsyncMock(side_effect=replies)

                async def write_sentence(prompt, **kwargs):
                    request = json.loads(prompt)
                    self.assertEqual(request["chart_context"]["population"], population)
                    self.assertNotIn("data:image", prompt)
                    point = request["point"]
                    if axis == "group":
                        age = point["subject"].removeprefix("Ages ")
                        target = point["visual"].split(" / ")[0]
                        return (f"Among Israeli adults aged {age}, {point['value']} say conflicts "
                                f"between {target} are very strong or strong.")
                    group = point["subject"]
                    return f"Among U.S. adults ({group}), {point['value']} prefer homes described as {point['metric']}."

                text_model = AsyncMock(side_effect=write_sentence)
                image = probe.parents[2].parent / "data/chart-mrag/chart-mrag-00001-00003/images" / (chart_id + ".png")
                result = await extract(image.read_bytes() if image.is_file() else PNG, chart_id, vision,
                                       mode="simple", image_format="jpeg", text_model=text_model)
                self.assertEqual(vision.await_count, len(replies))
                self.assertEqual(text_model.await_count, 12 if axis == "group" else 44)
                self.assertNotIn("chart_context", vision.await_args_list[0].args[0])
                self.assertEqual(list(result["assertion_responses"]),
                                 [row["obs_id"] for row in result["observations"]])
                self.assertEqual(result["status"], "ok", result["errors"])
                for row in result["observations"]:
                    self.assertEqual(row["assertion_status"], "generated")
                    self.assertEqual(row["assertion"], result["assertion_responses"][row["obs_id"]])
                self.assertEqual(result["chart_context"]["entities"], [population])
                self.assertEqual(result["study_population"], population)
                self.assertEqual(result["vlm_attempts"], replies[:-1])
                self.assertTrue(result["visual_checks"][0]["entity_checks"])
                if axis == "group":
                    self.assertIn("possible missing legend cells", vision.await_args_list[1].args[0])
                    points = {(r["slots"]["visual"].split(" / ")[0], r["slots"]["subject"], r["slots"]["value"])
                              for r in result["observations"]}
                    self.assertEqual(points, {(row, col, f"{value}%") for row, cells in values.items()
                                              for col, value in zip(columns, cells)})
                    for row, age, percent in zip(result["observations"], ("50+", "30-49"), (55, 60)):
                        self.assertIn(f"Israeli adults aged {age}", row["assertion"])
                        self.assertIn(f"{percent}% say conflicts", row["assertion"])
                        self.assertIn(conflict, row["assertion"])
                else:
                    points = {(r["slots"]["subject"].removeprefix("Ages "),
                               r["slots"]["metric"], r["slots"]["value"])
                              for r in result["observations"]}
                    self.assertEqual(points, {(row.removeprefix("Ages "), col, f"{value}%") for row, cells in values.items()
                                              for col, value in zip(columns, cells)})
                    before = parse_response(initial_raw, chart_id)["observations"]
                    self.assertEqual([(r["obs_id"], r["slots"]) for r in before],
                                     [(r["obs_id"], r["slots"]) for r in result["observations"]])
                if axis == "group":
                    probe = probe.parents[2] / "chart_simple_two_stage_probe" / chart_id / "cache"
                    unbound = json.dumps(dict(observations=[dict(row, metric=row["value"]) for row in initial],
                                              chart_context={"entities": columns}))
                    metadata = json.dumps(dict(chart_context={"entities": ["Israelis"], "source_note":
                                              "Survey of Israeli adults conducted March 15-April 24, 2023. Q63a-d."}))
                    if cached := next(probe.glob("*.json"), None):
                        saved = json.loads(cached.read_text(encoding="utf-8"))
                        unbound, metadata = saved["raw"][0], saved["record"]["entity_extraction"]
                    vision = AsyncMock(side_effect=[unbound, json.dumps(table), metadata])
                    result = await extract(PNG, chart_id, vision, text_model=text_model)
                    self.assertIn("dot readings lack legend bindings", vision.await_args_list[1].args[0])
                    self.assertNotIn("chart_context", vision.await_args_list[1].args[0])
                    self.assertEqual(result["visual_checks"][0]["errors"][0]["expected_cells"], 12)
                    self.assertEqual(result["chart_context"]["entities"], ["Israeli adults"])
                    self.assertEqual(result["study_population"], "Israeli adults")
                    self.assertEqual(len(result["observations"]), 12)

    async def test_sentence_replay_rejects_changed_value_and_unseen_group(self):
        args = self.setup_paths()
        args.text_model = "mock-text"
        rows = [dict(ROW, subject="Religious and non-religious people", metric=f"Strong conflicts among {age}",
                     value=value, qualifiers="2023", visual=f"Dot {age}")
                for age, value in (("50+", "55%"), ("30-49", "60%"), ("18-29", "67%"))]
        raw = json.dumps(dict(chart_context={"entities": ["Israeli adults"]}, observations=rows))

        sentences = [
            f"In 2023, {value} of Israeli adults aged {age} saw strong conflicts between Religious and non-religious people."
            for age, value in (("50+", "55%"), ("30-49", "99%"), ("65+", "67%"))
        ]
        vision, text = AsyncMock(return_value=raw), AsyncMock(side_effect=sentences)
        self.assertEqual(await run(args, vision, text), 0)
        self.assertEqual(offline(args.work, True), 0)
        self.assertEqual(offline(args.work, False), 0)
        chart = json.loads((args.work / "charts.jsonl").read_text(encoding="utf-8"))
        first, second, third = chart["observations"]
        self.assertEqual(chart["status"], "partial")
        self.assertEqual(first["assertion_status"], "generated")
        self.assertIn("Israeli adults aged 50+", first["assertion"])
        self.assertIn("2023", first["assertion"])
        before = parse_response(json.dumps(dict(observations=rows)), "a.png")["observations"]
        for original, held in zip(before[1:], (second, third)):
            self.assertEqual(held["assertion_status"], "needs_review")
            self.assertEqual({k: held[k] for k in original}, original)

        missing_population = json.dumps(dict(chart_context={"entities": ["50+"]}, observations=rows))
        metadata = json.dumps(dict(chart_context={"entities": ["50+"]}))
        vision = AsyncMock(side_effect=[missing_population, metadata])
        result = await extract(PNG, "a.png", vision, text_model=AsyncMock(return_value="UNKNOWN"))
        self.assertNotIn("study_population", result)
        self.assertTrue(all(row["assertion_status"] == "needs_review" for row in result["observations"]))
        self.assertIn("no verified chart-wide entity", [e["reason"] for e in result["errors"]])

    async def test_sentence_checks_period_option_and_independent_entity_failure(self):
        from raganything_chart.assertions import sentence_error

        self.assertIsNotNone(sentence_error(
            "In 2021, 52% of U.S. adults said the economy is a top priority.", ROW, "U.S. adults"
        ))
        self.assertIsNotNone(sentence_error(
            "In 2022, 52% of U.S. adults said the economy is not a top priority.", ROW, "U.S. adults"
        ))
        housing = dict(ROW, subject="Urban", metric="Smaller and closer to each other",
                       qualifiers=None, value="57%")
        self.assertIsNotNone(sentence_error(
            "Among Urban U.S. adults, 57% prefer houses that are larger and farther apart.", housing, "U.S. adults"
        ))
        vision = AsyncMock(side_effect=[response(ROW), RuntimeError("entity reader unavailable")])
        sentence = "In 2022, 52% of U.S. adults said the economy is a top priority."
        record = await extract(PNG, "A", vision, text_model=AsyncMock(return_value=sentence))
        self.assertEqual(record["chart_context"], {"entities": []})
        self.assertEqual(record["status"], "partial")
        self.assertEqual(record["observations"][0]["assertion"], sentence)
        self.assertIn("entity reader unavailable", record["entity_extraction_error"])

    async def test_frozen_points_and_independent_source_replay(self):
        from raganything_chart import SIMPLE_ENTITIES_PROMPT, SOURCE_PROMPT

        args = self.setup_paths()
        args.data = args.data / "a.png"
        args.text_model = "text"
        point = dict(ROW, subject="Total", metric="Prefer smaller houses", qualifiers=None)
        await run(args, AsyncMock(return_value=response(point)))
        source = args.work / "charts.jsonl"
        original = source.read_bytes()
        args.reuse_points = args.work
        args.work = source.parent.parent / "refreshed"
        metadata = json.dumps({"chart_context": {"title": "Housing", "subtitle": "Preferences",
                                                "entities": [{"name": "Total"}, None]}})
        citation = json.dumps({"source_note": "Source: Survey of U.S. adults conducted March 27-April 2, 2023."})
        vision = AsyncMock(side_effect=[metadata, citation])
        text = AsyncMock(return_value="52% of U.S. adults prefer smaller houses.")
        self.assertEqual(await run(args, vision, text), 0)
        self.assertEqual([call.args[0] for call in vision.await_args_list], [SIMPLE_ENTITIES_PROMPT, SOURCE_PROMPT])
        self.assertEqual(json.loads(text.await_args.args[0])["respondents"], "U.S. adults")
        self.assertEqual(offline(args.work, True), 0)
        self.assertEqual(offline(args.work, False), 0)
        chart = json.loads((args.work / "charts.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(chart["chart_context"]["entities"], ["U.S. adults"])
        self.assertEqual(chart["entity_evidence"]["title"], "Housing")
        self.assertEqual(chart["observations"][0]["assertion_status"], "generated")
        self.assertEqual(source.read_bytes(), original)
        args.data.write_bytes(fixture("WEBP"))
        with self.assertRaises(FileNotFoundError):
            await run(args, vision, text)
        self.assertEqual(vision.await_count, 2)

    async def test_object_entities_and_age_roles(self):
        from raganything_chart.assertions import sentence_error

        point = dict(ROW, subject="People who are religious and not religious",
                     metric="very strong or strong conflicts among Ages 50+", qualifiers=None, value="55%")
        meta = dict(source_note="Survey of Israeli adults conducted March 15-April 24, 2023.",
                    title="Perceived conflict", entities=[{"name": "Ages 50+"}, {"name": point["subject"]}])
        vision = AsyncMock(side_effect=[response(point), json.dumps(dict(chart_context=meta))])
        text = AsyncMock(return_value="Among Israeli adults aged 50+, 55% say conflicts between people "
                                     "who are religious and not religious are very strong or strong.")
        result = await extract(PNG, "A", vision, text_model=text)
        self.assertEqual(vision.await_count, 2)
        self.assertEqual(result["chart_context"]["entities"], ["Israeli adults"])
        self.assertEqual(result["observations"][0]["assertion_status"], "generated")
        request = json.loads(text.await_args.args[0])
        self.assertEqual(request["respondent_age"], "50+")
        self.assertEqual(request["comparison_target"], point["subject"])
        self.assertEqual(request["chart_context"]["source_note"], meta["source_note"])
        self.assertIsNotNone(sentence_error(
            "Among people who are religious and not religious, 55% say they have very strong or strong "
            "conflicts with Israeli adults aged 50+.", point, "Israeli adults"))
        total = dict(ROW, subject="Total", metric="Prefer smaller houses", qualifiers=None)
        self.assertIsNotNone(sentence_error("52% of Total prefer smaller houses.", total, None))
        self.assertIsNone(sentence_error("52% of U.S. adults who are Postgrads prefer smaller houses.",
                                         dict(total, subject="Postgrad"), "U.S. adults"))

    async def test_cached_render_modes_and_footer_without_text_model(self):
        args = self.setup_paths()
        args.assertion_mode = "structured"
        slots = dict(ROW, subject="Total", metric="Smaller houses", visual="42%", qualifiers=None, value="42%")
        vision = AsyncMock(side_effect=[
            response(slots, dict(slots, metric="Larger houses", value="57%", visual="57%")),
            json.dumps(dict(chart_context=dict(entities=["Total"], subtitle="People prefer ..."))),
            json.dumps(dict(source_note="Survey of U.S. adults conducted in March.")),
        ])
        self.assertEqual(await run(args, vision), 0)
        self.assertEqual(vision.await_count, 3)
        original = (args.work / "charts.jsonl").read_bytes()
        for mode in ("structured", "context"):
            output = args.work.parent / mode
            self.assertEqual(render_cached(args.work, output, mode), 0)
            self.assertEqual(offline(output, True), 0)
            self.assertEqual(offline(output, False), 0)
            record = json.loads((output / "charts.jsonl").read_bytes())
            self.assertNotIn("assertion_responses", record)
            row = record["observations"][0]
            self.assertEqual(row["slots"], json.loads(original)["observations"][0]["slots"])
            self.assertEqual(row["assertion_status"], "rendered")
            if mode == "structured":
                self.assertEqual(row["assertion"], "Population: U.S. adults | Scope: Total | "
                                 "Metric: People prefer ... | Answer option: Smaller houses | Value: 42%")
            else:
                self.assertEqual(row["assertion"], "Population: U.S. adults | Total | Smaller houses = 42% | Mark: 42%")
        self.assertEqual((args.work / "charts.jsonl").read_bytes(), original)

        from reproduce.chart_native_pair import prepare, load, check_snapshot

        corpus = {"out": dict(type="image", img_path=str(args.data / "a.png"))}
        work = args.work.parent / "pair"
        work.mkdir()
        with patch("reproduce.chart_native_pair.subprocess.run") as launch:
            snapshot, fingerprint = prepare(work, corpus, args.work.parent)
            self.assertEqual(prepare(work, corpus, None), (snapshot, fingerprint))
            launch.assert_not_called()
        records = load(snapshot)
        self.assertEqual(records["out"]["chart_context"]["entities"], ["U.S. adults"])
        point = records["out"]["observations"][0]
        self.assertNotIn("assertion", point)
        point["slots"]["value"] = "100%"
        with self.assertRaises(ValueError):
            check_snapshot(records, corpus)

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

    async def test_first_pass_prompt_comparison(self):
        import hashlib
        from reproduce.chart_prompt_probe import HISTORICAL, run as probe

        self.assertEqual(hashlib.sha256(HISTORICAL.encode()).hexdigest(),
                         "71384e6758add04ebf8e3372b766fa209ae320d19d881630bd7c1e75c76db50b")
        args = self.setup_paths()
        raw = json.dumps(dict(chart_context=dict(entities=["Group A"], title="<script>"),
                              observations=[dict(ROW, subject="Group A"), dict(ROW, subject="Group B")]))
        complete = AsyncMock(side_effect=[(response(ROW), "stop"), ("{", "length"), (raw, "stop")])
        result = await probe(args.data, args.work, complete, dict(model="mock"))
        self.assertEqual(complete.await_count, 3)
        requests = [call.args[0][1]["content"] for call in complete.await_args_list]
        self.assertEqual(len({req[1]["image_url"]["url"] for req in requests}), 1)
        self.assertTrue(requests[0][1]["image_url"]["url"].startswith("data:image/jpeg;"))
        self.assertEqual(requests[1][0]["text"], PROMPTS["simple"] + "Context: {}")
        self.assertIn("point-level entity", requests[2][0]["text"])
        self.assertIn("title and subtitle", requests[2][0]["text"])
        arms = result["a.png"]
        self.assertEqual(arms["p2_current"]["status"], "failed")
        self.assertEqual(arms["p3_joint"]["raw_chart_context"]["entities"], ["Group A"])
        self.assertEqual(arms["p3_joint"]["subjects"], ["Group A", "Group B"])
        saved = json.loads((args.work / "p3_joint/a.png.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["raw"], raw)
        self.assertEqual(saved["record"]["chart_context"]["entities"], [])
        self.assertNotIn("<script>", (args.work / "review.html").read_text(encoding="utf-8"))
        self.assertEqual(await probe(args.data, args.work, complete, dict(model="mock")), result)
        self.assertEqual(complete.await_count, 3)
        with self.assertRaises(ValueError):
            await probe(args.data, args.work, complete, dict(model="changed"))

    async def test_compressed_line_cache_recovery_and_rendering(self):
        from raganything_chart.native import chart_chunk_results
        from reproduce.chart_pipeline import cached_charts

        args = self.setup_paths()
        args.assertion_mode = "structured"
        years = ["1989", "2000", "2010", "2021"]
        series = {"MOTHERS": [28, 23, 29, 26], "ALL PARENTS": [17, 15, 20, 18], "FATHERS": [4, 5, 9, 7]}
        lines = [dict(subject=name, metric=f"% of {name.lower()} who are not employed for pay",
                      qualifiers=", ".join(years), visual="", value=", ".join(f"{v}%" for v in values))
                 for name, values in series.items()]
        raw = json.dumps(dict(observations=lines, incomplete=False))
        metadata = json.dumps(dict(chart_context=dict(entities=["Parents ages 18 to 69"])))
        vision = AsyncMock(side_effect=[raw, metadata])
        self.assertEqual(await run(args, vision), 0)
        self.assertEqual(vision.await_count, 2)
        path, = (args.work / "cache").glob("*.json")
        cache = json.loads(path.read_text())
        self.assertEqual(cache["record"]["extraction"]["observations"], lines)
        self.assertEqual(cache["record"]["status"], "ok")
        ids = [r["obs_id"] for r in cache["record"]["observations"]]
        self.assertEqual(len(set(ids)), 12)
        retry = json.dumps(dict(panels=[dict(axis="time", time=years, columns=list(series),
                    metric="Share", rows=[dict(subject="MOTHERS", values=[28, 23, 9])])]))
        self.assertEqual(parse_response(retry, "a.png")["status"], "failed")
        cache["raw"].append(retry)
        cache["record"].update(status="failed", observations=[])
        path.write_text(json.dumps(cache))
        vision.reset_mock()
        self.assertEqual(await run(args, vision), 0)
        vision.assert_not_awaited()
        self.assertEqual(json.loads(path.read_text())["raw"], [raw, retry])
        self.assertEqual(offline(args.work, False), 0)
        for mode in ("context", "structured"):
            record, = cached_charts(args.work, mode)
            self.assertEqual(record["selected_vlm_attempt"], 0)
            self.assertEqual([r["obs_id"] for r in record["observations"]], ids)
            expected = [(name, year, f"{v}%") for name, values in series.items()
                        for year, v in zip(years, values)]
            for row, (name, year, value) in zip(record["observations"], expected):
                slots = row["slots"]
                self.assertEqual((slots["subject"], slots["qualifiers"], slots["value"]), (name, year, value))
                self.assertIn(year, row["assertion"])
                self.assertIn(value, row["assertion"])
                self.assertIn(name, row["assertion"])
            native = SimpleNamespace(full_entities=SimpleNamespace(get_by_id=AsyncMock(return_value={})))
            nodes, _ = await chart_chunk_results(
                native, dict(_chart_record=record, entity_name="Chart:a", entity_type="chart", summary="Parents"),
                "chunk-a", dict(file_path="a.png", full_doc_id="doc-a"),
            )
            observations = [n for group in nodes.values() for n in group if n["entity_type"] == "Observation"]
            self.assertEqual(len(observations), 12)
            self.assertEqual({n["source_id"] for n in observations}, {"chunk-a"})

    async def test_ambiguous_line_series_recheck(self):
        for periods, values in [("1989, 2000", "1,000"), ("1989, 1989", "1%, 2%"),
                                ("1989, 2000", "1, 2%"), ("1989, 2000", [1, None]),
                                ("1989, 2000, 2010", "1%, 2%")]:
            raw = response(dict(ROW, qualifiers=periods, value=values))
            self.assertEqual(parse_response(raw, "a")["observations"], [])
        vision = AsyncMock(side_effect=[raw, response(dict(ROW, qualifiers=[2000, 1989], value=[23, 28]))])
        record = await extract(PNG, "a", vision)
        self.assertIn(TABLE_RETRY, vision.await_args.args[0])
        self.assertEqual([(r["slots"]["qualifiers"], r["slots"]["value"]) for r in record["observations"]],
                         [("2000", "23"), ("1989", "28")])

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
        args.text_model = "mock-text"
        models = []

        def handler(request):
            body = json.loads(request.content)
            models.append(body["model"])
            content = body["messages"][1]["content"]
            if body["model"] == args.text_model:
                self.assertIsInstance(content, str)
                evidence = json.loads(content)
                self.assertEqual(evidence["point"], ROW)
                reply = "In 2022, 52% of U.S. adults said the economy is a top priority."
            else:
                url = content[1]["image_url"]["url"]
                self.assertTrue(url.startswith("data:image/png;base64,"))
                reply = response(ROW)
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 1, "model": "mock",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": reply}}],
            })

        client = openai.AsyncOpenAI(api_key="mock", base_url=args.host,
                                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        with patch("openai.AsyncOpenAI", return_value=client):
            self.assertEqual(await online(args), 0)
        self.assertEqual(models, [args.model, args.model, args.text_model])
        self.assertEqual(offline(args.work, False), 0)

    @unittest.skipUnless(importlib.util.find_spec("lightrag"), "requires RAG-Anything dependencies")
    async def test_rag_processor(self):
        from raganything.modalprocessors import ChartModalProcessor
        from raganything.utils import get_processor_for_type
        from reproduce.chart_native_mrag import answer

        args = self.setup_paths()
        image = args.data / "a.png"
        original = fixture("WEBP")
        image.write_bytes(original)
        processor = ChartModalProcessor.__new__(ChartModalProcessor)
        processor.lightrag = SimpleNamespace(working_dir=args.work)
        processor.modal_caption_func = AsyncMock(return_value=response(ROW))
        processor.llm_model_func = AsyncMock(
            return_value="In 2022, 52% of U.S. adults said the economy is a top priority."
        )
        item = {"type": "image", "img_path": str(image), "is_chart": True, "chart_id": "test"}
        registry = {"image": object(), "chart": processor}
        self.assertIs(get_processor_for_type(registry, "image", item), processor)
        self.assertIs(get_processor_for_type(registry, "image", {}), registry["image"])
        text, info = await processor.generate_description_only(item, item_info={"doc_id": "A"})
        processor.llm_model_func.assert_not_awaited()
        self.assertIn("Metric: Economy is a top priority", text)
        self.assertIn("Value: 52%", text)
        self.assertEqual(info["chart_status"], "ok")
        self.assertEqual(len(list((args.work / "chart_records" / "simple").glob("*.json"))), 1)
        url = processor.modal_caption_func.await_args.kwargs["messages"][1]["content"][1]["image_url"]["url"]
        self.assert_jpeg_url(url)

        processor.modal_caption_func = AsyncMock(return_value=json.dumps(dict(
            detailed_description="Fallback description",
            entity_info=dict(entity_name="Test chart", entity_type="image", summary="A chart"),
        )))
        with patch.object(processor, "parse_chart", side_effect=ValueError("force image fallback")):
            text, info = await processor.generate_description_only(item)
        self.assertEqual(info["chart_status"], "fallback")
        payload = processor.modal_caption_func.await_args.kwargs["image_data"]
        self.assert_jpeg_url("data:image/jpeg;base64," + payload)

        reader = SimpleNamespace(vision_model_func=AsyncMock(return_value="52%"))
        await answer(reader, "What is the reading?", {"a": item}, ["a"], [], {})
        url = reader.vision_model_func.await_args.kwargs["messages"][1]["content"][-1]["image_url"]["url"]
        self.assert_jpeg_url(url)
        self.assertEqual(image.read_bytes(), original)

    def assert_jpeg_url(self, url):
        prefix, payload = url.split(",", 1)
        self.assertEqual(prefix, "data:image/jpeg;base64")
        with Image.open(io.BytesIO(base64.b64decode(payload))) as converted:
            self.assertEqual(converted.format, "JPEG")
