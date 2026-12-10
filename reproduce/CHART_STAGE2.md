# 阶段二 · 图表实体与关系

阶段二读取阶段一的 `observations.jsonl`。程序从槽位生成主体和指标实体，每条原子断言对应一条 `measured_as` 关系。关系保留原始指标、数值和限定条件。两张图可以指向同一个实体，但每张图的观测关系独立保留。Simple 的限定词原样保存，分层槽位保留已有结构。

Simple V3 把基础指标、回答类别和受访分组分别建成实体。关系中的 `metric_id` 只指基础指标，`answer_category_id` 随指标区分回答方向，`respondent_groups` 可同时引用多个分组，例如城市居民和共和党支持者或倾向者。原主体、原指标、数值、限定条件和断言文本照常保留。面板标题只用于识别分组维度。

## Simple V3 图结构

图表、观测、主体、指标和主题是核心节点。主体可由已核对的上下文标为 Population、Organization 或 Model。以色列冲突图中的比较对象对标为 ComparisonTarget。主题取自上下文的 `topic` 字段，缺少已核对主题的图表可以只保留 Chart 节点。回答类别是指标的选项节点，受访分组是限定观测适用范围的 Population 节点。

| 边 | 含义 |
|---|---|
| `Chart → has_observation → Observation` | 原图提供了该断言的证据 |
| `Chart → about_topic → Topic` | 图表所属主题，可跨图共享 |
| `Observation → about_subject → 主体` | 观测针对的总体或对象 |
| `Observation → measures → Metric` | 图表测量的基础指标 |
| `Observation → has_answer_category → AnswerCategory` | 该数值对应的回答或结果类别 |
| `Observation → applies_to_group → Population` | 该观测适用的子群，可有多个条件 |

`unresolved` 观测只有原图来源边，保留原始断言及复核原因。没有断言的失败图在提供 `charts.jsonl` 时也有 Chart 节点。面板是原图中的独立绘图区，例如 `02_02` 按党派、族裔、年龄和教育划分的四个小图。`panel_title_without_respondent_group` 表示断言只写出面板标题，没有具体系列分组。`multiple_periods_for_value` 表示单个读数绑定多个离散时点。`audited_panel_and_segment_binding_errors` 表示人工核对发现面板或堆叠分段错绑，`audited_time_or_series_binding_errors` 表示人工核对发现时间或系列错绑。同一断言可以有多个复核原因。

## 在服务器上复测

```bash
python -m unittest discover -s tests -p 'test_chart_alignment.py' -v

python -m reproduce.chart_align \
  --input exp/chart_simple_v3/observations.jsonl \
  --work exp/chart_stage2_simple_v3_graph \
  --namespace chart-mrag \
  --chart-context reproduce/chart_simple_v3_context.json \
  --image-root data/my_charts
```

本次复测只使用 Simple V3。上下文文件来自对这批原图的人工核对，记录图层级的受访总体、基础指标、回答标签映射以及已知需要复核的图表。文件不提供人工读数。程序按图片哈希校验适用范围。比如 `02_08` 的断言只保留了 `Total` 或党派标签时，程序用该图的上下文补回住房偏好指标。新的图表需要独立核对上下文，或只使用已有明确角色的断言。上下文无法校验或修复视觉数字和原始分组读错。已知错绑的 `02_02` 和 `03_03` 保存在待复核文件中。

如服务器上图像在 `/data/chart-mrag/images`，可将 `--image-root` 改为该目录。图表相对路径来自 `chart_id`。该参数用于解析当前机器上的原图路径并核对阶段一的 SHA-256。旁边的 `charts.jsonl` 提供阶段一的图片摘要和图表状态。若只复制了断言文件，可省略 `--image-root`，输出仍会保留断言里的原始图片路径。两组分别输出，用同一个 `--namespace` 可稳定复用定义一致的实体 ID。

## 对齐规则

- 自动对齐按实体角色和规范化标签匹配，处理大小写、空白和常见 Unicode 标点。主体带有结构化地域时，地域也参与匹配。数值和时期留在各自关系上。
- `Total`、`Urban`、裸年龄段和部分通用词默认限定在单图。多个图重复出现时，可以在 `alignment_candidates.jsonl` 中复核。`review_flags` 标出已知的指标过泛、单位缺失和阶段一的部分成功。它们只辅助复核，程序无法仅从断言验证视觉读数。
- 对同义词或已核对的短标签，可用 `--aliases 文件.json`。规则按主体或指标角色区分，指定图表的规则优先。省略 `chart_id` 的规则应用于该模式的所有输入图表。歧义词必须指定 `chart_id`，同一键上的冲突规则会报错。未命中的规则会列在汇总中。

启用上述上下文时，`02_06` 和 `02_08` 中的 `Urban` 通过相同受访总体和居住地维度对齐，无需额外别名。图表原有标签及其他筛选条件仍可从各自的关系中核查。

## 输出

| 文件 | 内容 |
|---|---|
| `entities.jsonl` | 实体 ID、角色、规范名称、原始提及、对齐规则和图表列表 |
| `relations.jsonl` | 主体 ID、指标 ID、数值、限定条件和来源，包括断言 ID、文本、图表、原图路径、页码及定位线索 |
| `graph_edges.jsonl` | Simple V3 的图节点间关系，边的两个端点都可在实体文件中找到 |
| `shared_entities.jsonl` | 至少出现在两张图表的实体，可供之后的多图检索使用 |
| `alignment_candidates.jsonl` | 未自动合并的重复歧义标签及对应图表和实体 ID |
| `unresolved_observations.jsonl` | 角色不明确或已知读图有误的断言，保留原槽位、来源、待核查角色和原因 |
| `summary.json` | 提取、对齐和待复核计数 |

这些文件可作为第三阶段的图构建输入。阶段二可离线运行，已有 RAG-Anything 图索引不受影响。
