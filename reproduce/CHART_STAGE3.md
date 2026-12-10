# 3.1 图索引与 3.2 初始召回

使用 [阶段二](CHART_STAGE2.md) 的 Simple V3 导出目录，至少包含
`entities.jsonl`、`graph_edges.jsonl`、`relations.jsonl`。索引校验观测和角色边，
排除未解决观测及其来源边。保留已提取观测的复核标记。无可用观测的图仍有图表节点，
初始召回只返回有观测支持的图。输入目录和工作目录分开。

## 服务器运行

在完整的 RAG-Anything 环境中使用现有 `.env`。配置
`EMBEDDING_BINDING_HOST`、`EMBEDDING_BINDING_API_KEY`、`EMBEDDING_MODEL`、
`EMBEDDING_DIM`。地址和密钥未配置时沿用 LLM 的对应设置。索引和查询使用相同的模型和维度。
远程向量服务会收到图节点、关系、断言和查询文本。该阶段不请求生成式模型。

```bash
python -m unittest discover -s tests -p 'test_chart_retrieval.py' -v
python -m reproduce.chart_retrieve index --backend lightrag \
  --graph exp/chart_stage2_simple_v3_graph --work exp/chart_s3_rag
python -m reproduce.chart_retrieve query --backend lightrag \
  --work exp/chart_s3_rag --queries reproduce/chart_query_examples.jsonl \
  --top-k 3 --evidence-k 3 --vector-k 40
head -n 1 exp/chart_s3_rag/seeds.jsonl | python -m json.tool --no-ensure-ascii
```

两条命令都改为 `--backend local` 并另选工作目录即可纯离线复测。
单题可将 `--queries` 参数及文件路径替换为
`--question "城市居民中支持共和党的人有多少偏好较大住房？"`。
每次查询覆盖工作目录的 `seeds.jsonl`。批量输入每行包含 `query` 和可选 `id`。

## 如何读结果

- `seed_index.json` 保存可检索子图和观测。LightRAG 模式通过仓库的
  `build_rag` 和 `ainsert_custom_kg` 导入独立目录，按图快照和向量配置摘要区分。
  节点 ID 使用阶段二 ID，避免同名异义节点合并。图边的方向以快照为准。
- `slots` 根据节点规范名、原始提及和中英文词表匹配主体、指标、回答类别、分组和主题。
  支持显式四位年份。可用 `--aliases` 替换 [查询词表](chart_query_aliases.json)。
  未直接提到指标且选项唯一指向某指标时，标注 `inferred_from`。
- `seeds` 按图去重，每张图取最高分观测作为图分。每条命中的角色实体计 2 分，
  命中年份加 1 分，叠加按文档频率加权的查询词覆盖率。LightRAG 模式另加该观测、
  所属图表和直接相连实体中最高的向量排名分，第一名为 1，第 11 名为 0.5。
  显式年份冲突的观测被过滤，缺少年份的观测仍可召回。分数用于排序，不能解释为置信度。
- `evidence` 含图像路径、原始断言、观测 ID、值、组别、复核标记、匹配 ID 和评分明细。
  这里只做种子召回。共享实体多跳扩展、最终重排和答案生成属于后续阶段。

五个样例用于检查角色和来源，使用了该批图表的人工上下文和查询词表。它们不构成独立评测集。

## 3.3 共享实体扩展与 3.4 重排

复用 3.2 保存的种子文件和同一版 `seed_index.json`。默认以首位种子的观测为起点，
沿指标、回答类别、受访分组、主体或主题查找其他图的观测。桥接路径记录来源图、
来源断言、共享实体和目标断言。没有可用观测的图不参与扩展。

扩展和重排按子问题解析年份及实体槽位。只对对应子问题检查年份冲突，
“同年”或 `the same period` 等显式指代可继承前文年份。重排保留首位种子，
依次选择能补足或增强尚未充分覆盖的子问题的图。输出中的 `subquestions`、
`subquestion_scores` 和 `expansion_paths` 可用于复核。
默认给最多三张种子图和三张最终图。标准证据只用于评分，既不参与扩展也不传给回答模型。
`recall.json` 给出至少命中、命中全部、逐题平均图表召回率以及不可检索的证据。

```bash
DATA=data/chart-mrag-00001-00003
WORK=exp/chart_s3_rag
OUT=exp/chart_s3_cross15

python -m reproduce.chart_expand expand \
  --index "$WORK/seed_index.json" \
  --seeds "$WORK/seeds_chart_only_27.jsonl" \
  --queries "$DATA/queries_cross_chart.jsonl" \
  --gold "$DATA/question_evidence.jsonl" \
  --out "$OUT" --top-k 3 --evidence-k 3 --anchor-k 1

python -m json.tool --no-ensure-ascii "$OUT/recall.json"
```

## 3.4.1–3.4.2 固定图表，重新定位观测并执行答案

在仓库根目录运行。使用与 expanded 相同版本的完整观测索引，不需要重建图或调用模型。

```bash
OUT=exp/chart_s3_cross15_subquestions_rag
IDX=exp/chart_s3_reviewed_rag/seed_index.json
python -m reproduce.chart_execute --expanded "$OUT/expanded.jsonl" \
  --index "$IDX" --output "$OUT/answers_execute.jsonl"
python -m reproduce.chart_execute_eval --expanded "$OUT/expanded.jsonl" \
  --index "$IDX" --baseline "$OUT/answers_filtered.jsonl" \
  --answers "$OUT/answers_execute.jsonl" --output "$OUT/comparison_execute.json"
```

可选的模型实验在生成命令增加 `--visual-fallback data/chart-mrag-00001-00003/images`，
将生成文件和比较文件分别改名为 `answers_visual.jsonl` 和 `comparison_visual.json`。
该模式沿用 VISION_MODEL、LLM_BINDING_HOST、LLM_BINDING_API_KEY。对有歧义的候选尝试选编号，
对缺失、部分命中或需要视觉核验的观测允许仅引用原图。模型核验失败保留已有结构化结果。

生成器只读取每题 ranked 内图表的观测，核对已有断言和图片哈希。图表上下文人工补充了
01_01 的百分号，以及 01_01、01_02、02_06、02_08 的调查期。点级时间优先。
没有指定时间时优先最近年份，同分沿用原图表顺序。歧义未解时允许拒答。
每个回答保留目标条件、各类别前五条候选、实际引用和输入文件 SHA-256。
当前自动执行覆盖直接查值、多类别查值和拆成三个片段的变化比较。差值函数需要显式给定操作数。

### 15 题离线评估口径

`chart_cross15_targets.json` 仅供评估，按原题参考答案和原图人工整理。
不得将其传给生成器。固定原来的 30 个片段，含两个多值目标和一个比较目标。

- localization_at_1 在 27 个单数值目标中检查第一条候选的完整 obs_id。
  旧版按实际提供的候选和 subquestion_scores 还原排序。缺失、错年份和无合规证据均计未命中。
- answer_accuracy 要求整题全部目标数值按顺序匹配或比较结果正确。允许省略百分号。
  part_accuracy 按片段统计。complete_format 仅检查输出数量或比较格式，不代表语义完整。
- citation_support 按实质回答计分，核对人工标注的合规断言及读数，或原图白名单和目标数值。
  部分回答可能有引用支持但未答全。support_all 使用全部片段作分母。
  该指标是固定标注下的支持率，不执行通用视觉蕴含判断。
- 00021、00025 第一问和 00006 的参考条件存在冲突，保留原参考数值且不授予争议目标的引用分。
  00009、00032、00002、00052 沿用标注的分母、时间或分组解释，详见 note。
  该题集已用于调试，正式泛化结论需使用独立题集。

如果已经运行过上面的服务器实验，可以把旧 `expanded.jsonl` 直接传给 `--seeds`。
其中的 `seeds` 字段保留了原始 3.2 排名。将 `--out` 指向新目录即可在同一批种子上
验证子问题重排，无需重新调用向量服务。

如果标准证据存放在工作目录，用 `--gold "$WORK/question_evidence.jsonl"`。
单种子诊断可加 `--seed-k 1` 并另选输出目录。诊断仍与最初的三张种子比较。
`expanded.jsonl` 同时保留原始种子和重排后的证据。

### 用原图生成答案

沿用现有 `.env` 的 `VISION_MODEL`、`LLM_BINDING_HOST`、`LLM_BINDING_API_KEY`。
每个子问题单独调用视觉模型，使用全题解析指代。只传对子问题有正匹配分的断言及所在图。
没有正匹配时回退到提供原图，隐藏所有断言引用。服务接收选中的图表和断言。
图片按证据中的 SHA-256 验证。短引用映射回原始图表 ID 和可选观测 ID。
当使用断言引用时，回答里的百分比、百分点和单独的数值必须与所引断言一致。
需要以原图核查新增读数或计算结果时，可只使用原图引用。
格式或引用校验失败时重试，最终失败的子问题仍保存在 `parts`，其中包含错误和失败回复片段。

```bash
DATA=data/chart-mrag-00001-00003
OUT=exp/chart_s3_cross15_subquestions_rag

python -m reproduce.chart_expand answer \
  --expanded "$OUT/expanded.jsonl" \
  --image-root "$DATA/images" \
  --output "$OUT/answers_filtered.jsonl" \
&& python -m reproduce.chart_answer_eval \
  --expanded "$OUT/expanded.jsonl" \
  --answers "$OUT/answers_filtered.jsonl" \
  --gold "$DATA/question_evidence.jsonl" \
  --image-root "$DATA/images" \
  --output "$OUT/answer_metrics_filtered.json"
```

评分阶段单独使用标准答案、证据要点和每个子答案实际引用的原图。整题准确率以题数为分母，
子问题覆盖率以子问题数为分母，引用支持率以实际作答的子问题数为分母。
`partial` 等占位回答按未作答统计，数字与所引断言冲突时取消其引用支持分。另报告答案完全正确且
所有子答案引用均支持的比例。若裁判输出无法校验，报告保留失败记录并将相关分数标为下界。
可用 `CHART_JUDGE_MODEL`、`CHART_JUDGE_HOST`、`CHART_JUDGE_API_KEY` 配置独立视觉裁判。
未配置时沿用生成模型和服务配置，分数属于同模型裁判结果。

若保留旧版 `answers_subquestions.jsonl` 和 `answer_metrics.json`，可用上述评分命令
将 `--answers` 指向旧答案，加 `--reuse-judgments "$OUT/answer_metrics.json"`，
并将 `--output` 指向新的基线文件。该选项保留旧裁判的语义判定，仅重新应用占位答案和数字冲突检查。

## 补录三张图后的 15 题对照

`chart_reviewed_observations.json` 是对原图中可明确配对的读数所做的人工核对补录。
它不改写 Simple V3 缓存，原来有错绑的观测仍留在待复核区。`02_02` 中未标注或
归属不明确的点未补录。每条新增观测带 `source.extraction_origin=reviewed_image_transcription`，
导入按图片哈希校验。该实验用于观察上游证据覆盖改善后跨图扩展的表现。

```bash
DATA=data/chart-mrag-00001-00003
GRAPH=exp/chart_stage2_simple_v3_reviewed
WORK=exp/chart_s3_reviewed_rag
OUT=exp/chart_s3_cross15_reviewed_rag

python -m reproduce.chart_align \
  --input exp/chart_simple_v3/observations.jsonl \
  --work "$GRAPH" --namespace chart-mrag \
  --chart-context reproduce/chart_simple_v3_context.json \
  --reviewed reproduce/chart_reviewed_observations.json \
  --image-root "$DATA/images"

python -m reproduce.chart_retrieve index --backend lightrag --graph "$GRAPH" --work "$WORK"

python -m reproduce.chart_retrieve query --backend lightrag --work "$WORK" \
  --queries "$DATA/queries_cross_chart.jsonl" --top-k 3 --evidence-k 3 --vector-k 40

python -m reproduce.chart_expand expand --index "$WORK/seed_index.json" \
  --seeds "$WORK/seeds.jsonl" --queries "$DATA/queries_cross_chart.jsonl" \
  --gold "$DATA/question_evidence.jsonl" --out "$OUT" --top-k 3 --evidence-k 3 --anchor-k 1

python -m json.tool --no-ensure-ascii "$OUT/recall.json"
```
