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
