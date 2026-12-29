"""Extract chart assertions without loading LightRAG or building an index.

==============================================================================
本文件是独立的图表断言提取流水线（CLI），不依赖 LightRAG 或建索引流程。
支持的阶段（stage）：extract（提取）、validate（校验）、replay（离线重解析）、
compare（对比两种模式的结果）、diagnose（诊断失败/部分成功样本）。

面向 Python 零基础读者的快速提示：
  1. 缩进（4 个空格）决定代码块归属；`#` 开头是注释；三引号 \"\"\"...\"\"\" 是文档说明。
  2. `def` 定义普通函数，`async def` 定义异步函数（适合等待网络 API 返回）。
  3. 常见容器：list `[...]`（列表）、tuple `(...)`（元组）、dict `{k: v}`（字典）、set `{...}`（集合）。
  4. `f"{var}"` 是 f-string，用来把变量值嵌入文字中。
  5. `try / except / else` 用于异常处理，其中 `else` 只在“没有发生异常”时执行。
==============================================================================
"""

# ------------------------------------------------------------------------------
# 导入模块（import）：引入标准库和项目内部工具
# ------------------------------------------------------------------------------
import argparse                           # 解析命令行参数（如 --data, --work）
import asyncio                            # 异步事件循环（运行 async/await 函数）
import hashlib                            # 计算 SHA-256 哈希值（文件内容指纹）
import json                               # JSON 序列化与反序列化
import os                                 # 读取环境变量等操作系统功能
from collections import Counter           # 计数器：自动统计每个元素出现的次数
from pathlib import Path                  # 面向对象的路径工具（支持用 `/` 拼接路径）

# 从项目内模块 raganything_chart 导入常量和核心提取/解析函数
from raganything_chart import (
    MODES, PROMPTS, SIMPLE_ENTITIES_PROMPT, SOURCE_PROMPT, SYSTEM, TABLE_RETRY, VERSION, digest, extract,
    enrich_simple, apply_simple_chart_context,
    parse_response, replay_simple_entities, replay_simple_roles, SIMPLE_EXTRACTION_VERSION, slot_mode,
)
from raganything_chart.assertions import ASSERTION_SYSTEM, RENDER_MODES, assertion_mode, replay_assertions


def write(path, data):
    """安全地把文本写入文件（先写临时文件，再原子替换目标文件）。

    参数:
        path (Path): 目标文件路径。
        data (str): 要写入的文本内容。

    Python 语法要点:
        - `path.with_suffix(path.suffix + ".tmp")`: 在原后缀后面再拼一个 `.tmp`，
          例如 `charts.jsonl` 会变成 `charts.jsonl.tmp`。
        - `temp.replace(path)`: 用临时文件覆盖目标文件。这样做可以防止写入中途
          程序崩溃导致原文件只写了一半而损坏。
    """
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def dump(obj):
    """将 Python 对象序列化为紧凑、严格合法的 JSON 字符串。

    参数:
        obj: 任意可被 JSON 序列化的 Python 对象（如 dict、list）。
    返回:
        str: JSON 字符串。

    Python 语法要点:
        - `ensure_ascii=False`: 直接保留中文等非 ASCII 字符，不转义成 `\\uXXXX`。
        - `allow_nan=False`: 禁止输出非标准的 `NaN` / `Infinity`，保证结果符合严格 JSON 规范。
    """
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def report(record):
    """在终端打印单张图表的处理状态、提取条数以及最多 2 个最常见的错误原因。

    参数:
        record (dict): 单张图表的提取结果记录。

    Python 语法要点:
        - `Counter(...)`: 统计每种错误原因出现了几次。
        - `reasons.most_common(2)`: 返回出现次数最多的前 2 项，形式为 `[(原因, 次数), ...]`。
        - `reason[:220]`: 字符串切片，只取前 220 个字符，防止终端刷屏。
        - `" | ".join(...)`: 用 `" | "` 把多个错误摘要拼成一行文字。
        - `flush=True`: 立即刷新输出缓冲区，让日志实时显示。
    """
    reasons = Counter(error["reason"] for error in record["errors"])
    detail = " | ".join(f"{reason[:220]} (x{count})" for reason, count in reasons.most_common(2))
    print(record["chart_id"], record["status"], len(record["observations"]), detail, flush=True)


def matching_caches(work, manifest):
    """遍历并筛选出与当前 `manifest` 配置完全匹配的缓存 JSON 内容。

    参数:
        work (Path): 工作目录路径。
        manifest (dict): 当前实验的配置清单（`manifest.json`）。
    产出:
        dict: 每次 `yield` 返回一条匹配的缓存字典。

    Python 语法要点:
        - 函数里使用 `yield` 而不是 `return`，它就变成了“生成器（generator）”函数。
          调用它时不会一次性把所有缓存文件都读进内存，而是在 `for` 循环需要下一条时
          才读下一个文件，既省内存又简洁。
        - `path.stem`: 文件名去掉最后一个后缀后的部分（如 `abc123.json` -> `abc123`）。
    """
    for path in sorted((work / "cache").glob("*.json")):
        cache = json.loads(path.read_text(encoding="utf-8"))
        record = cache["record"]
        key = record["chart_id"]
        # 通过重新计算哈希摘要，确认缓存确实属于当前 manifest 和同一张图片
        if path.stem != digest([manifest, key, record["sha256"]]):
            continue
        yield cache


def diagnose(work, limit):
    """检查缓存的原始模型响应，帮助诊断失败（failed）或部分成功（partial）的图表。

    Inspect cached requests even if the extraction batch was interrupted.

    参数:
        work (Path): 工作目录路径。
        limit (int | None): 最多诊断多少张问题图表；为 None 时不限制。
    返回:
        int: 进程退出码（0 表示正常完成）。

    Python 语法要点:
        - `enumerate(cache["raw"], 1)`: 遍历列表时同时拿到“序号”和“元素”，
          第二个参数 `1` 表示序号从 1 开始（而不是默认的 0）。
        - `try / except / else`: 这里的 `else` 只有在 `try` 代码块没有抛出异常时才会执行。
        - `repr(s)`: 返回字符串带引号的“调试视图”（例如换行符会显示为 `\\n`），便于看清格式问题。
        - `end=" "`: 让 `print` 结束后不换行，而是接一个空格，方便同一行继续输出。
    """
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    found = 0
    for cache in matching_caches(work, manifest):
        record = cache["record"]
        key = record["chart_id"]
        if record["status"] == "ok":
            continue
        report(record)
        print("Cached responses:", len(cache["raw"]))
        for attempt, raw in enumerate(cache["raw"], 1):
            try:
                rebuilt = parse_response(raw, key, mode=manifest["slot_mode"])
            except ValueError as exc:
                print(f"Attempt {attempt}: {exc}")
            else:
                print(f"Attempt {attempt} reparsed:", end=" ")
                report(rebuilt)
            # 打印前 600 个字符；如果响应更长，再额外打印最后 120 个字符看结尾是否被截断
            if isinstance(raw, str):
                print("Preview:", repr(raw[:600]), "...", repr(raw[-120:]) if len(raw) > 600 else "")
        found += 1
        if limit and found >= limit:
            break
    if not found:
        print("No failed or partial charts found for this manifest.")
    return 0


def export(work, records):
    """将提取记录导出为 `charts.jsonl`、`observations.jsonl`、`errors.jsonl` 和 `summary.json`。

    参数:
        work (Path): 输出工作目录。
        records (list[dict]): 所有图表的提取记录列表。
    返回:
        int: 如果有任何一张图表状态为 `failed`，返回 1；否则返回 0。

    Python 语法要点:
        - 函数内部嵌套定义辅助函数 `lines(name, items)`，用来复用“按行写 JSONL”的逻辑。
        - 双重生成器表达式 `(... for r in records for row in r["observations"])`
          等价于两层嵌套的 `for` 循环，把所有图表的观测断言展平到同一个文件里。
        - `**row` / `**counts`: 字典解包语法，把一个字典里的所有键值对直接展开合并到新字典中。
        - `int(bool(counts["failed"]))`: 把失败数量转换成布尔值（0->False, >0->True），
          再转成整数（0 或 1）作为命令行退出码。
    """
    def lines(name, items):
        """把可迭代对象中的每一项转成 JSON 行并写入 `work/name`。"""
        write(work / name, "".join(dump(item) + "\n" for item in items))

    lines("charts.jsonl", records)
    lines("observations.jsonl", (
        dict(chart_id=r["chart_id"], image=r["image"], slot_mode=r["slot_mode"], **row)
        for r in records for row in r["observations"]
    ))
    lines("errors.jsonl", (
        dict(chart_id=r["chart_id"], **err)
        for r in records for err in r["errors"]
    ))
    counts = Counter(r["status"] for r in records)
    summary = dict(slot_mode=records[0]["slot_mode"], charts=len(records), observations=sum(
        len(r["observations"]) for r in records), **counts)
    write(work / "summary.json", dump(summary))
    print(dump(summary))
    return int(bool(counts["failed"]))


def offline(work, replay):
    """离线校验（validate）或用最新解析逻辑重放缓存结果（replay）。

    参数:
        work (Path): 工作目录路径。
        replay (bool): False 表示只校验一致性（validate）；True 表示重新解析并覆盖导出（replay）。
    返回:
        int: 若存在失败图表则返回 1，否则返回 0。

    Python 语法要点:
        - `lambda r: r["chart_id"]`: 匿名小函数（没有名字的单行函数），常用于排序或求最大值时指定规则。
        - `map(json.loads, text.splitlines())`: 把 `json.loads` 应用到每一行文本上，逐行解析 JSON。
        - `max(choices, key=lambda r: (r["status"] == "ok", len(r["observations"])))`:
          按元组规则选出最佳结果——优先选状态为 "ok" 的（True > False），其次选观测条数更多的。
        - `any(...)`: 只要有一个条件为 True 就返回 True。
        - 链式三元表达式：`"failed" if 条件1 else "partial" if 条件2 else "ok"`，
          相当于简写的 `if / elif / else`。
    """
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("slot_mode") not in MODES or manifest.get("schema") != VERSION:
        raise ValueError("Incompatible chart schema. Run extract with a new --work directory.")
    mode = manifest["slot_mode"]
    records = []
    charts = work / "charts.jsonl"
    if replay and not charts.exists():
        # 如果上次 extract 中途崩溃还没生成 charts.jsonl，则直接从已写入的缓存里恢复
        print("Interrupted run: recovering available cached charts only.")
        inputs = sorted((c["record"] for c in matching_caches(work, manifest)),
                        key=lambda r: r["chart_id"])
    else:
        inputs = map(json.loads, charts.read_text(encoding="utf-8").splitlines())

    for record in inputs:
        key = record["chart_id"]
        if record.get("schema_version") != VERSION or record.get("slot_mode") != mode:
            raise ValueError("Incompatible chart schema. Run extract with a new --work directory.")
        cache = json.loads((work / record["cache"]).read_text(encoding="utf-8"))
        if (cache["record"]["slot_mode"] != mode or cache["record"]["chart_id"] != key
                or cache["record"]["sha256"] != record["sha256"]):
            raise ValueError(f"Wrong cache for {key}")

        choices = []
        parse_errors = []
        saved = cache["record"]
        selected = saved.get("selected_vlm_attempt")
        raw_attempts = cache["raw"] if selected is None else [cache["raw"][selected]]
        for raw in raw_attempts:
            try:
                choices.append(parse_response(raw, key, mode=mode))
            except ValueError as exc:
                parse_errors.append({"reason": str(exc)})

        if choices:
            rebuilt = max(choices, key=lambda r: (r["status"] == "ok", len(r["observations"])))
            if mode == "simple":
                if "assertion_responses" in saved or ("assertion_mode" in saved and "entity_extraction" in saved):
                    rebuilt["chart_context"] = {"entities": []}
                    rebuilt.pop("study_population", None)
                replay_simple_entities(rebuilt, saved.get("entity_extraction"), saved.get("source_extraction"))
                if "assertion_mode" in saved:
                    rebuilt["assertion_mode"] = saved["assertion_mode"]
                    apply_simple_chart_context(rebuilt)
                if "assertion_responses" in saved:
                    replay_assertions(rebuilt, saved["assertion_responses"])
                if "role_extraction" in saved:
                    replay_simple_roles(rebuilt, saved["role_extraction"])
            if replay:
                record.update(rebuilt)
            elif manifest.get("extraction_version") == "independent-assertions-v1" and record == saved:
                # V1 discarded valid source notes when entities contained objects.
                # Validate the historical export against its cache and the parsed points.
                if (rebuilt["extraction"] != saved["extraction"]
                        or [(o["obs_id"], o["slots"]) for o in rebuilt["observations"]]
                        != [(o["obs_id"], o["slots"]) for o in saved["observations"]]):
                    raise ValueError(f"Invalid historical export for {key}")
            elif any(rebuilt.get(field) != record.get(field) for field in (
                    "observations", "extraction", "role_extraction", "role_batch_obs_ids", "assertion_responses",
                    "chart_context", "model_study_population", "source_note_population", "study_population", "assertion_mode",
            )):
                raise ValueError(f"Invalid assertion in {key}")
        elif record["observations"]:
            raise ValueError(f"Missing raw response for {key}")
        elif replay and parse_errors:
            record["errors"] = parse_errors

        if replay:
            report(record)
        expected = "failed" if not record["observations"] else "partial" if record["errors"] else "ok"
        if record["status"] != expected or record["schema_version"] != VERSION:
            raise ValueError(f"Invalid status or schema in {key}")
        records.append(record)

    # `{r["chart_id"] for r in records}` 是集合推导式，用来去重后检查是否有重复 ID
    if not records or len({r["chart_id"] for r in records}) != len(records):
        raise ValueError("Empty export or duplicate chart IDs")
    if replay:
        return export(work, records)
    print(f"Validated {len(records)} charts; failed={sum(r['status']=='failed' for r in records)}")
    return int(any(r["status"] == "failed" for r in records))


def compare(work, other):
    """把同一批图表在 `simple` 和 `hierarchical` 两种模式下的提取结果配对打印，便于人工对比。

    Pair the same input images for human review, including failed extractions.

    参数:
        work (Path): 第一个实验目录。
        other (Path): 第二个实验目录（必须与第一个是不同的 slot_mode）。
    返回:
        int: 固定返回 0。

    Python 语法要点:
        - `runs["simple"].keys() != runs["hierarchical"].keys()`: 直接比较两个字典的键集合，
          确保两次实验跑的是完全同一批图表 ID。
        - `"panels" in (row.get("extraction") or {})`: 如果 `"extraction"` 不存在或为 `None`，
          先用 `{}` 代替再做成员检查，避免报错。
    """
    runs = {}
    for path in (work, other):
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        mode = manifest.get("slot_mode")
        if mode not in MODES or mode in runs or manifest.get("schema") != VERSION:
            raise ValueError("Use one simple and one hierarchical run of the current schema")
        records = {}
        for line in (path / "charts.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["chart_id"]
            if key in records or row["slot_mode"] != mode:
                raise ValueError(f"Duplicate chart or inconsistent slot mode: {key}")
            records[key] = row
        runs[mode] = records

    if not runs["simple"] or runs["simple"].keys() != runs["hierarchical"].keys():
        raise ValueError("Both runs must use the same nonempty chart set and --limit")

    for key in sorted(runs["simple"]):
        if runs["simple"][key]["sha256"] != runs["hierarchical"][key]["sha256"]:
            raise ValueError(f"Different source image for {key}")
        pair = {"chart_id": key, "image": runs["simple"][key]["image"]}
        for mode in MODES:
            row = runs[mode][key]
            pair[mode] = dict(status=row["status"], count=len(row["observations"]),
                              errors=dict(Counter(e["reason"] for e in row["errors"])),
                              table_retry="panels" in (row.get("extraction") or {}),
                              assertions=[obs["assertion"] for obs in row["observations"]])
        print(dump(pair))
    return 0


def frozen_points(work, key, sha):
    """Require a matching cache and reproduce the original IDs before any new calls."""
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != VERSION or manifest.get("slot_mode") != "simple":
        raise ValueError("Expected a Simple point cache of the current schema")
    cache_path = work / "cache" / (digest([manifest, key, sha]) + ".json")
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    saved = cache["record"]
    if saved["sha256"] != sha or saved["chart_id"] != key or saved["slot_mode"] != "simple":
        raise ValueError(f"Wrong source cache for {key}")
    selected = saved["selected_vlm_attempt"]
    record = parse_response(cache["raw"][selected], key, mode="simple")
    points = [(row["obs_id"], row["slots"]) for row in saved["observations"]]
    if not points or points != [(row["obs_id"], row["slots"]) for row in record["observations"]]:
        raise ValueError(f"Cannot reproduce frozen slots and obs_id for {key}")
    record.update(selected_vlm_attempt=selected, vlm_attempts=cache["raw"],
                  visual_checks=saved.get("visual_checks", []), points_cache=str(cache_path),
                  points_digest=digest(points))
    return record, cache["raw"]


def cached_charts(source, mode):
    """Rebuild verified Simple observations and chart evidence without model calls."""
    for line in (source / "charts.jsonl").read_text(encoding="utf-8").splitlines():
        saved = json.loads(line)
        key, sha = saved["chart_id"], saved["sha256"]
        record, _ = frozen_points(source, key, sha)
        cached = json.loads(Path(record["points_cache"]).read_text(encoding="utf-8"))["record"]
        if saved != cached or "entity_extraction" not in saved:
            raise ValueError(f"Missing or inconsistent entity cache for {key}")
        for field in ("entity_extraction", "source_extraction", "entity_extraction_error", "source_extraction_error"):
            if field in saved:
                record[field] = saved[field]
        record["chart_context"] = {"entities": []}
        replay_simple_entities(record, saved["entity_extraction"], saved.get("source_extraction"))
        record["assertion_mode"] = mode
        apply_simple_chart_context(record)
        if (record["chart_context"] != saved["chart_context"]
                or record.get("study_population") != saved.get("study_population")):
            raise ValueError(f"Cannot reproduce chart entities for {key}")
        record.update(image=saved["image"], sha256=sha)
        yield record


def render_cached(source, work, mode):
    """Use one experiment's point and entity caches without loading models or images."""
    mode = assertion_mode(mode)
    if source.resolve() == work.resolve():
        raise ValueError("Use a separate output directory for rendered records")
    config = dict(schema=VERSION, slot_mode="simple", assertion_mode=mode,
                  extraction_version=SIMPLE_EXTRACTION_VERSION, source_work=str(source.resolve()))
    manifest = work / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        raise ValueError("Output directory belongs to another experiment")
    records = []
    for record in cached_charts(source, mode):
        key, sha = record["chart_id"], record["sha256"]
        rel = f"cache/{digest([config, key, sha])}.json"
        record["cache"] = rel
        records.append(record)
    if not records or len({r["chart_id"] for r in records}) != len(records):
        raise ValueError("Empty source or duplicate chart IDs")
    (work / "cache").mkdir(parents=True, exist_ok=True)
    write(manifest, dump(config))
    for record in records:
        write(work / record["cache"], dump(dict(record=record, raw=record["vlm_attempts"])))
        report(record)
    return export(work, records)


async def run(args, vision, text_model=None):
    """核心异步提取流程：扫描图片、写入 manifest、复用缓存或调用视觉模型提取并导出结果。

    参数:
        args (argparse.Namespace): 解析后的命令行参数对象。
        vision (async callable): 异步视觉模型调用函数（由 `online` 构造并传入，也方便测试替换）。
    返回:
        int: `export()` 返回的退出码（有 failed 为 1，否则为 0）。

    Python 语法要点:
        - `async def` 定义异步函数；调用 `await extract(...)` 时会等待模型响应而不阻塞程序。
        - `getattr(args, "slot_mode", None)`: 安全获取对象属性，属性不存在时返回 `None`。
        - `path.relative_to(root).as_posix()`: 计算相对路径并统一使用正斜杠 `/`（跨平台一致）。
        - `paths[:args.limit]`: 当 `args.limit` 为 `None` 时，等价于取全部列表元素。
        - `if record is None:`: Python 中判断空值推荐用 `is None` / `is not None`。
    """
    source = args.data.resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    # 支持传入单张图片文件，也支持传入包含多张图片的目录
    root = source.parent if source.is_file() else source
    paths = [source] if source.is_file() else sorted(
        p for p in source.rglob("*") if p.is_file()
        and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if not paths:
        raise ValueError("No PNG/JPEG/WebP images found")

    work = args.work
    mode = slot_mode(getattr(args, "slot_mode", None))
    reuse = getattr(args, "reuse_points", None)
    if reuse:
        if mode != "simple" or not source.is_file():
            raise ValueError("--reuse-points requires one Simple image")
        if work.resolve() == reuse.resolve():
            raise ValueError("Choose a new --work directory to preserve the source cache")
        frozen_image = source.read_bytes()
        frozen, attempts = frozen_points(reuse, source.name, hashlib.sha256(frozen_image).hexdigest())
    manifest = work / "manifest.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing.get("slot_mode") != mode or existing.get("schema") != VERSION:
            raise ValueError("Different slot mode or legacy schema. Use a separate --work directory.")

    (work / "cache").mkdir(parents=True, exist_ok=True)
    config = dict(model=args.model, host=args.host, max_tokens=args.max_tokens,
                  image_format=args.image_format, image_encoder="rgb-v1",
                  slot_mode=mode, schema=VERSION,
                  prompt=digest([SYSTEM, PROMPTS[mode], TABLE_RETRY, SIMPLE_ENTITIES_PROMPT]),
                  retries=args.retries,
                  root=str(root))
    if mode == "simple":
        config["extraction_version"] = SIMPLE_EXTRACTION_VERSION
        config["source_prompt"] = digest(SOURCE_PROMPT)
    if reuse:
        config.update(points_cache=frozen["points_cache"], points_digest=frozen["points_digest"])
    if mode == "simple" and text_model is not None:
        config.update(text_model=args.text_model, assertion_prompt=digest(ASSERTION_SYSTEM))
    elif mode == "simple":
        config["assertion_mode"] = assertion_mode(getattr(args, "assertion_mode", None))
    write(work / "manifest.json", dump(config))

    records = []
    for path in paths[:args.limit]:
        key = path.relative_to(root).as_posix()
        raw = []
        data = frozen_image if reuse else path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rel = f"cache/{digest([config, key, sha])}.json"
        cache = work / rel
        record = None
        # 如果已有缓存且未指定 --force，则按状态决定是否直接复用（跳过重复请求）
        if cache.exists() and not args.force:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            old = cached["record"]
            if old["status"] == "ok" or (
                    old["status"] == "partial" and not args.retry_partial):
                record = old
            elif (mode == "simple" and not reuse and text_model is None and old["status"] == "failed"
                  and old["chart_id"] == key and old["sha256"] == sha):
                # A previous parser may have rejected a complete compressed line.
                for index, attempt in enumerate(cached["raw"]):
                    try:
                        rebuilt = parse_response(attempt, key, mode=mode)
                    except ValueError:
                        continue
                    if rebuilt["status"] != "ok" or not rebuilt.get("year_expansions"):
                        continue
                    rebuilt.update(selected_vlm_attempt=index, vlm_attempts=cached["raw"],
                                   visual_checks=old.get("visual_checks", []),
                                   image=str(path), sha256=sha, cache=rel)
                    await enrich_simple(rebuilt, data, vision, None, args.image_format,
                                        render_mode=config["assertion_mode"], cached_metadata=old)
                    record = rebuilt
                    write(cache, dump(dict(record=record, raw=cached["raw"])))
                    print(f"Recovered {len(record['observations'])} points from cached attempt {index}: {key}")
                    break
        if record is None:
            try:
                if reuse:
                    record, raw = frozen, attempts
                    await enrich_simple(record, data, vision, text_model, args.image_format,
                                        render_mode=config.get("assertion_mode"))
                    if digest([(row["obs_id"], row["slots"]) for row in record["observations"]]) != config["points_digest"]:
                        raise ValueError("Enrichment modified frozen observations")
                else:
                    record = await extract(data, key, vision, retries=args.retries, log=raw,
                                           image_format=args.image_format, mode=mode, text_model=text_model,
                                           render_mode=getattr(args, "assertion_mode", None))
            except Exception as exc:
                if reuse:
                    raise
                # 捕获单张图片的异常并记为 failed，避免中断整批提取任务
                record = dict(schema_version=VERSION, chart_id=key, slot_mode=mode, status="failed",
                              observations=[], errors=[{"reason": f"{type(exc).__name__}: {exc}"[:500]}])
            record.update(image=str(path), sha256=sha, cache=rel)
            write(cache, dump(dict(record=record, raw=raw)))
        report(record)
        records.append(record)
    return export(work, records)


async def online(args):
    """创建 OpenAI 兼容的异步客户端，封装 `vision` 回调函数后启动 `run`。

    参数:
        args (argparse.Namespace): 解析后的命令行参数对象。
    返回:
        int: `run()` 返回的退出码。

    Python 语法要点:
        - `async with AsyncOpenAI(...) as client:`: 异步上下文管理器，退出时自动关闭网络连接。
        - 函数内部嵌套定义 `async def vision(prompt, *, messages):`：
          `*` 表示 `messages` 是仅限关键字参数；它还能直接读取外层函数里的 `client` 和 `args`。
        - `choice.message.content or ""`: 如果返回内容是 `None`，就用空字符串 `""` 代替再做拼接。
    """
    from openai import AsyncOpenAI

    async with AsyncOpenAI(base_url=args.host, api_key=os.getenv("LLM_BINDING_API_KEY") or "EMPTY",
                           timeout=180, max_retries=1) as client:
        async def complete(model, messages, temperature=0):
            reply = await client.chat.completions.create(
                model=model, messages=messages, temperature=temperature,
                max_tokens=args.max_tokens,
            )
            choice = reply.choices[0]
            if choice.finish_reason == "length":
                # Keep the original response for diagnosis, never accept truncated JSON.
                # 保留原始返回内容方便后续诊断，同时附加截断标记，避免把残缺 JSON 当作合法结果。
                return (choice.message.content or "") + "\n[truncated: increase --max-tokens]"
            return choice.message.content

        async def vision(prompt, *, messages):
            return await complete(args.model, messages)

        async def text_model(prompt, *, system_prompt, temperature):
            return await complete(args.text_model, [dict(role="system", content=system_prompt),
                                                    dict(role="user", content=prompt)], temperature)

        return await run(args, vision, text_model if getattr(args, "text_model", None) else None)


def main():
    """命令行主入口：加载 `.env`、解析参数、校验参数并分发到对应阶段函数。

    返回:
        int: 进程退出码（0 表示成功，非 0 表示失败）。

    Python 语法要点:
        - `try / except ImportError: pass`: 如果电脑上没装 `python-dotenv` 这个可选库，
          就用 `pass`（空语句，什么都不做）直接跳过，不影响主流程。
        - `action="store_true"`: 命令行开关参数（例如写了 `--force` 就是 `True`，不写就是 `False`）。
        - `parser.error(...)`: 打印友好的参数错误提示并自动退出程序。
        - `asyncio.run(online(args))`: 启动异步事件循环来运行 `async def` 函数。
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(".env", override=False)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "render", "validate", "replay", "compare", "diagnose"])
    parser.add_argument("--data", type=Path, help="one chart or a directory of charts")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reuse-points", type=Path, help="Source Simple --work for one image. Skip all point calls.")
    parser.add_argument("--other-work", type=Path, help="Second experiment for compare")
    parser.add_argument("--model", default=os.getenv("VISION_MODEL"))
    rendering = parser.add_mutually_exclusive_group()
    rendering.add_argument("--assertion-mode", choices=RENDER_MODES, help="Simple C (structured, default) or B (context)")
    rendering.add_argument("--text-model", help="Opt in to legacy per-point text generation for extract")
    parser.add_argument("--host", default=os.getenv("LLM_BINDING_HOST"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--slot-mode", choices=MODES, help="Override CHART_SLOT_MODE for extract")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--image-format", choices=["auto", "png", "jpeg"], default="auto",
                        help="Wire format. Auto converts WebP to PNG and keeps JPEG.")
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--retry-partial", action="store_true")
    args = parser.parse_args()

    if args.stage == "render":
        if not args.data or args.text_model or args.reuse_points or args.slot_mode == "hierarchical":
            parser.error("render requires --data pointing to a Simple experiment directory")
        return render_cached(args.data, args.work, args.assertion_mode)
    if args.stage == "diagnose":
        return diagnose(args.work, args.limit)
    if args.stage == "compare":
        if not args.other_work:
            parser.error("compare requires --other-work")
        return compare(args.work, args.other_work)
    if args.stage != "extract":
        return offline(args.work, args.stage == "replay")
    if not args.data or not args.host or not args.model:
        parser.error("extract requires --data, --host and --model (or LLM_BINDING_HOST and VISION_MODEL)")
    if slot_mode(args.slot_mode) == "simple" and not args.text_model:
        args.assertion_mode = assertion_mode(args.assertion_mode)
    if args.retries < 0 or args.max_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid retries, max-tokens or limit")
    return asyncio.run(online(args))


# ------------------------------------------------------------------------------
# 脚本入口惯用写法：
#   - 直接在终端运行 `python chart_pipeline.py ...` 时执行 main()；
#   - `raise SystemExit(main())` 会把 main() 返回的 0/1 作为程序的退出状态码交给操作系统。
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    raise SystemExit(main())
