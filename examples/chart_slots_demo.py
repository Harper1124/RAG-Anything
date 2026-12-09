"""Offline chart slot -> LightRAG merge inputs -> evidence pair demonstration.

Run with python examples/chart_slots_demo.py. All measurements are synthetic.
"""
import hashlib
import json
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import product


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def uid(kind, *parts):
    raw = json.dumps(parts, ensure_ascii=False).encode()
    return kind + ":" + hashlib.sha256(raw).hexdigest()[:24]


@dataclass(frozen=True)
class Slot:
    chart: str
    chunk: str
    mark: str
    label: str
    scope: str
    metric: str
    period: str
    base: str
    unit: str
    value: str
    method: str = "printed"


def resolve(s, registry):
    # Registry values are sets of reviewed, type-qualified canonical names.
    candidates = registry.get(("population", s.scope, norm(s.label)), set())
    if len(candidates) == 1:
        return next(iter(candidates))
    return uid("Local", s.chart, s.mark, s.label)


def project(slots, registry):
    """One chart per call. chart is the evidence ID, chunk the actual stored ID."""
    nodes, edges = defaultdict(list), defaultdict(list)
    if not slots or len({(s.chart, s.chunk) for s in slots}) != 1:
        raise ValueError("Expected one nonempty chart chunk")
    source = dict(source_id=slots[0].chunk, file_path=slots[0].chart)

    def node(name, kind, desc):
        row = dict(entity_name=name, entity_type=kind, description=desc, **source)
        if row not in nodes[name]:
            nodes[name].append(row)

    chart = "Chart:" + slots[0].chart
    node(chart, "Chart", slots[0].chart)
    for s in slots:
        subject = resolve(s, registry)
        metric = "Metric:" + s.metric
        obs = uid("Observation", s.chart, s.mark, s.metric)
        if obs in nodes:
            raise ValueError("Duplicate observation locator")
        desc = f"{s.label} | {s.metric} | {s.period} | {s.base} | {s.value}{s.unit} | {s.method} | {s.mark}"
        node(subject, "Population", f"{s.label} ({s.scope})")
        node(metric, "Metric", s.metric)
        node(obs, "Observation", desc)
        for target, role in [(chart, "evidenced_by"), (subject, "about"),
                             (metric, "measures")]:
            edges[obs, target].append(dict(src_id=obs, tgt_id=target, keywords=role,
                                           description=f"{role} {desc}", weight=1.0, **source))
    return dict(nodes), dict(edges)


def pairs(left, right, registry):
    """Inputs are ranked (slot, score) hits for each subquestion, same-subject mode."""
    results = []
    for (a, x), (b, y) in product(left, right):
        key = resolve(a, registry)
        if a.chart == b.chart or key.startswith("Local:") or key != resolve(b, registry):
            continue
        results.append((min(x, y), x + y, a, b))
    return sorted(results, key=lambda p: p[:2], reverse=True)


def delta_pp(a, b, registry):
    """Difference b minus a for a time comparison on verified percentage slots."""
    if not pairs([(a, 1)], [(b, 1)], registry):
        return None
    if not a.base or not a.metric or not a.period or not b.period or a.period == b.period:
        return None
    if (a.metric, a.base) != (b.metric, b.base):
        return None
    if a.unit != "%" or b.unit != "%" or a.method != "printed" or b.method != "printed":
        return None
    values = [Decimal(s.value) for s in (a, b)]
    if not all(v.is_finite() and 0 <= v <= 100 for v in values):
        return None
    return values[1] - values[0]


if __name__ == "__main__":
    from dataclasses import replace

    aliases = {("population", "US", norm(label)): {"Population:US adults"}
               for label in ("U.S. adults", "American adults")}
    a = Slot("A", "chunk-a", "p1/bar1", "U.S. adults", "US",
             "economy is a top priority", "2022", "all US adults", "%", "52")
    b = replace(a, chart="B", chunk="chunk-b", mark="p2/bar3",
                label="American adults", period="2024", value="61")
    c = replace(b, chart="C", chunk="chunk-c", label="US voters")
    hits = pairs([(a, .9)], [(c, .99), (b, .8)], aliases)
    assert len(hits) == 1 and hits[0][3] == b
    assert delta_pp(a, b, aliases) == 9
    for bad in [c, replace(b, base="registered voters"), replace(b, method="estimated"),
                replace(b, unit="count"), replace(b, metric="health is a top priority")]:
        assert delta_pp(a, bad, aliases) is None
    assert not pairs([(a, 1)], [(b, 1)], {})
    outputs = [project([s], aliases) for s in (a, b)]
    assert set(outputs[0][0]) & set(outputs[1][0]) == {
        "Population:US adults", "Metric:economy is a top priority"}
    for nodes, edges in outputs:
        print(json.dumps(dict(nodes=nodes, edges=list(edges.values())), ensure_ascii=False))
    print("A -> B:", delta_pp(a, b, aliases), "percentage points")
