"""Build the Chart-MRAG annotation pool and audit available supervision."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import re

from reproduce.chart_observation_eval import read_jsonl, write_json

SEED = 20261230
PILOT_SIZE = 150
DOC = re.compile(r"(?:chart|paragraph)_(\d{5})_")


def document_id(key):
    return DOC.match(Path(key).stem)[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(path):
    from PIL import Image, ImageChops, ImageOps

    with Image.open(path) as raw:
        size, fmt = raw.size, raw.format
        rgba = ImageOps.exif_transpose(raw).convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    gray = rgb.convert("L")
    trim = ImageChops.difference(gray, Image.new("L", gray.size, 255)).point(
        lambda value: 255 if value > 24 else 0
    ).getbbox()
    if trim:
        gray = gray.crop(trim)
    horizontal = list(gray.resize((9, 8), Image.Resampling.LANCZOS).getdata())
    vertical = list(gray.resize((8, 9), Image.Resampling.LANCZOS).getdata())
    bits = sum((horizontal[y * 9 + x] > horizontal[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))
    bits |= sum((vertical[i] > vertical[i + 8]) << (64 + i) for i in range(64))
    small = tuple(gray.resize((64, 64), Image.Resampling.BOX).getdata())
    return size, fmt, pixel_hash, (gray.width / gray.height, bits, small)


def compare(left, right):
    aspect_a, hash_a, pixels_a = left
    aspect_b, hash_b, pixels_b = right
    distance = (hash_a ^ hash_b).bit_count()
    aspect_delta = abs(aspect_a - aspect_b) / max(aspect_a, aspect_b)
    if distance > 18 or aspect_delta > 0.08:
        return None
    error = sum(abs(a - b) for a, b in zip(pixels_a, pixels_b)) / len(pixels_a)
    if error <= 12:
        return {"hamming": distance, "gray_mae": round(error, 3), "aspect_delta": round(aspect_delta, 4)}
    return None


def source_index(root, chart_ids):
    import pyarrow as pa

    entries = defaultdict(list)
    summary = Counter()
    schemas = {}
    for name in ("chart", "text"):
        rows = read_jsonl(root / f"{name}_corpus.jsonl")
        summary[f"{name}_corpus_rows"] = len(rows)
        schemas[f"{name}_corpus"] = sorted({key for row in rows for key in row})
    for shard in sorted((root / "data").glob("*.arrow")):
        with pa.memory_map(str(shard)) as source:
            reader = pa.ipc.open_stream(source)
            schemas[shard.name] = {field.name: str(field.type) for field in reader.schema}
            for batch in reader:
                for question_id, points in zip(batch["id"].to_pylist(), batch["gt_keypoints"].to_pylist()):
                    summary["question_rows"] += 1
                    for key, claim in json.loads(points).items():
                        stem = Path(key).stem
                        if stem.startswith("chart_"):
                            summary["chart_keypoint_mentions"] += 1
                            if stem in chart_ids:
                                entries[stem].append({"question_id": question_id, "claim": claim})
                        elif stem.startswith("paragraph_"):
                            summary["paragraph_keypoint_mentions"] += 1
    if not summary["question_rows"]:
        raise ValueError("No Arrow question rows")
    return entries, {"schemas": schemas, **summary}


def partition(rows):
    """Choose whole-document holdouts with a reproducible type/difficulty balance."""
    documents = defaultdict(list)
    for row in rows:
        documents[row["document_id"]].append(row)

    def strata(records):
        return Counter(key for row in records for key in (
            ("type", row["chart_type"]), ("difficulty", row["difficulty"])
        ))

    full = strata(rows)
    rng = random.Random(SEED)
    doc_ids = sorted(documents)
    best = None
    for _ in range(500):
        rng.shuffle(doc_ids)
        chosen = {}
        holdouts = {"test": [], "validation": []}
        for doc in doc_ids:
            split = min(holdouts, key=lambda key: len(holdouts[key]))
            if len(holdouts[split]) < 60 and len(holdouts[split]) + len(documents[doc]) <= 67:
                holdouts[split].extend(documents[doc])
                chosen[doc] = split
        loss = 0
        for records in holdouts.values():
            size = len(records)
            groups = strata(records)
            loss += abs(size - 60) * 0.4
            loss += sum(abs(groups[key] - size * n / len(rows)) / (1 + n ** 0.5)
                        for key, n in full.items())
            loss += sum(1 for key, n in full.items() if n >= 6 and groups[key] == 0)
        if best is None or loss < best[0]:
            best = loss, chosen
    return {doc: best[1].get(doc, "train") for doc in documents}


def pilot_sample(train):
    groups = defaultdict(list)
    for row in train:
        groups[row["chart_type"], row["difficulty"]].append(row)
    rng = random.Random(SEED)
    for rows in groups.values():
        rng.shuffle(rows)
    chosen = set()
    chosen_docs = Counter()
    targets = {key: PILOT_SIZE * len(rows) / len(train) for key, rows in groups.items()}
    counts = Counter()
    while len(chosen) < min(len(train), PILOT_SIZE):
        group = max((key for key in groups if groups[key]), key=lambda key: (targets[key] - counts[key], key))
        rows = groups[group]
        row = min(rows, key=lambda item: chosen_docs[item["document_id"]])
        rows.remove(row)
        chosen.add(row["chart_id"])
        counts[group] += 1
        chosen_docs[row["document_id"]] += 1
    return chosen


def distribution(rows):
    docs = Counter(row["document_id"] for row in rows)
    return {
        "charts": len(rows), "documents": len(docs),
        "images_per_document_histogram": dict(sorted(Counter(docs.values()).items())),
        "types": dict(Counter(row["chart_type"] for row in rows)),
        "difficulty": dict(Counter(row["difficulty"] for row in rows)),
        "formats": dict(Counter(row["format"] for row in rows)),
    }


def build(args):
    candidates = read_jsonl(args.candidates)
    candidate_ids = {row["chart_id"] for row in candidates}
    with args.triage.open(encoding="utf-8-sig", newline="") as stream:
        triage = {row["chart_id"]: row for row in csv.DictReader(stream)}
    if triage.keys() != candidate_ids or len(candidate_ids) != len(candidates):
        raise ValueError("Triage must cover each candidate")
    complete = {row["id"] for row in read_jsonl(args.benchmark / "queries_complete.jsonl")}
    evidence = [row for row in read_jsonl(args.benchmark / "question_evidence.jsonl") if row["id"] in complete]
    if {row["id"] for row in evidence} != complete:
        raise ValueError("Benchmark evidence is incomplete")
    excluded_docs = {document_id(key) for row in evidence for key in row["gt_keypoints"]}
    # Include every chart in the benchmark subset, even if no question cited it.
    excluded_docs.update(document_id(row["id"]) for row in read_jsonl(args.benchmark / "chart_corpus.jsonl"))

    corpus = {}
    raw = defaultdict(list)
    decoded = defaultdict(list)
    signatures = {}
    for row in read_jsonl(args.offline / "chart_corpus.jsonl"):
        chart = row["id"]
        path = args.offline / "images" / Path(row["chart"]).name
        sha = digest(path)
        (width, height), fmt, pixel_sha, sig = signature(path)
        corpus[chart] = {"document_id": document_id(chart), "sha256": sha,
                         "width": width, "height": height, "format": fmt}
        raw[sha].append(chart)
        decoded[pixel_sha].append(chart)
        signatures[chart] = sig

    sources, source_stats = source_index(args.offline, set(corpus))
    near = []
    quarantine = set()
    removed = {}
    for groups, reason in ((raw, "identical_bytes"), (decoded, "identical_pixels")):
        for ids in groups.values():
            ordered = sorted(ids, key=lambda key: (key not in candidate_ids, key))
            # A duplicate of an excluded document is always excluded.
            if any(corpus[key]["document_id"] in excluded_docs for key in ids):
                removed.update({key: "duplicate_of_benchmark_document" for key in ids if key in candidate_ids})
            else:
                for key in ordered[1:]:
                    if key in candidate_ids:
                        removed.setdefault(key, reason)

    # Compare actual benchmark files too, because subset images can differ from the offline corpus.
    for path in (args.benchmark / "images").iterdir():
        if path.is_file() and path.stem in corpus and digest(path) != corpus[path.stem]["sha256"]:
            signatures[f"benchmark/{path.stem}"] = signature(path)[-1]
            corpus[f"benchmark/{path.stem}"] = corpus[path.stem]

    for a, b in combinations(sorted(signatures), 2):
        if a not in candidate_ids and b not in candidate_ids:
            continue
        if corpus[a]["sha256"] == corpus[b]["sha256"]:
            continue
        if a in removed or b in removed:
            continue
        similarity = compare(signatures[a], signatures[b])
        if similarity is not None:
            near.append({"charts": [a, b], "same_document": corpus[a]["document_id"] == corpus[b]["document_id"],
                         **similarity})
            quarantine.update({a, b} & candidate_ids)

    rows = []
    for candidate in candidates:
        chart = candidate["chart_id"]
        data = corpus[chart]
        if any(candidate[key] != data[key] for key in ("sha256", "document_id")) or (
            digest(Path(candidate["image"])) != data["sha256"]
        ):
            raise ValueError(f"Candidate drift: {chart}")
        if data["document_id"] in excluded_docs:
            removed[chart] = "benchmark_document"
        record = {**candidate, **data, "chart_type": triage[chart]["chart_type"],
                  "difficulty": triage[chart]["difficulty"],
                  "keypoint_mentions": len(sources[chart]),
                  "annotation_status": "pending"}
        if chart in removed or chart in quarantine:
            record.update(split="excluded", exclusion_reason=removed.get(chart, "near_duplicate_pending_review"))
        rows.append(record)

    remaining = [row for row in rows if "split" not in row]
    assignments = partition(remaining)
    for row in remaining:
        row["split"] = assignments[row["document_id"]]
    pilot = pilot_sample([row for row in remaining if row["split"] == "train"
                          and row["chart_type"] != "text_infographic"])
    for row in rows:
        row["pilot"] = row["chart_id"] in pilot
    source_stats.update(
        matched_corpus_charts=sum(bool(sources[key]) for key in corpus if not key.startswith("benchmark/")),
        matched_candidate_charts=sum(bool(sources[key]) for key in candidate_ids),
        candidate_mentions=sum(len(sources[key]) for key in candidate_ids),
        regression_mentions={key: len(sources[key]) for key in ("chart_00001_03", "chart_00002_08")},
        annotation_hint_policy="Only training documents; each claim requires visual verification",
    )
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "inventory.json", {
        "seed": SEED, "benchmark_questions": len(complete), "benchmark_documents": sorted(excluded_docs),
        "candidates": distribution(rows),
        "splits": {name: distribution([row for row in rows if row["split"] == name])
                   for name in ("train", "validation", "test", "excluded")},
        "pilot": distribution([row for row in rows if row["pilot"]]),
        "excluded_reasons": dict(Counter(row["exclusion_reason"] for row in rows if "exclusion_reason" in row)),
        "near_duplicate_flags": near,
        "exact_duplicate_groups": [sorted(ids) for ids in raw.values() if len(ids) > 1],
        "pixel_duplicate_groups": [sorted(ids) for ids in decoded.values() if len(ids) > 1],
        "source_audit": source_stats,
    })
    with (args.output / "splits.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output / "train_source_hints.jsonl").open("x", encoding="utf-8") as stream:
        for row in remaining:
            if row["split"] == "train" and sources[row["chart_id"]]:
                chart = row["chart_id"]
                claims = [{"source": "chart_mrag_arrow_gt_keypoints", **entry} for entry in sources[chart]]
                stream.write(json.dumps({"chart_id": chart, "claims": claims}, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "triage", "offline", "benchmark", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
