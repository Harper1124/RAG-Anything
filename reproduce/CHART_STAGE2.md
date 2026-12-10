# 阶段二 · 图表实体与关系

阶段二读取阶段一的 `observations.jsonl`。程序从槽位生成主体和指标实体，每条原子断言对应一条 `measured_as` 关系。关系保留原始指标、数值和限定条件。两张图可以指向同一个实体，但每张图的观测关系独立保留。Simple 的限定词原样保存，分层槽位保留已有结构。

## 在服务器上复测

```bash
python -m unittest discover -s tests -p 'test_chart_alignment.py' -v

python -m reproduce.chart_align \
  --input exp/chart_simple_v3/observations.jsonl \
  --work exp/chart_stage2_simple_v3 \
  --namespace chart-mrag \
  --image-root data/my_charts

python -m reproduce.chart_align \
  --input exp/chart_hierarchical_v3/observations.jsonl \
  --work exp/chart_stage2_hierarchical_v3 \
  --namespace chart-mrag \
  --image-root data/my_charts
```

如服务器上图像在 `/data/chart-mrag/images`，可将 `--image-root` 改为该目录。图表相对路径来自 `chart_id`。该参数用于解析当前机器上的原图路径并核对阶段一的 SHA-256。旁边的 `charts.jsonl` 提供阶段一的图片摘要和图表状态。若只复制了断言文件，可省略 `--image-root`，输出仍会保留断言里的原始图片路径。两组分别输出，用同一个 `--namespace` 可稳定复用定义一致的实体 ID。

## 对齐规则

- 自动对齐按实体角色和规范化标签匹配，处理大小写、空白和常见 Unicode 标点。主体带有结构化地域时，地域也参与匹配。数值和时期留在各自关系上。
- `Total`、`Urban`、裸年龄段和部分通用词默认限定在单图。多个图重复出现时，可以在 `alignment_candidates.jsonl` 中复核。`review_flags` 标出已知的指标过泛、单位缺失和阶段一的部分成功。它们只辅助复核，程序无法仅从断言验证视觉读数。
- 对同义词或已核对的短标签，可用 `--aliases 文件.json`。规则按主体或指标角色区分，指定图表的规则优先。省略 `chart_id` 的规则应用于该模式的所有输入图表。歧义词必须指定 `chart_id`，同一键上的冲突规则会报错。未命中的规则会列在汇总中。

例如，确认 `02_06` 和 `02_08` 中的 `Urban` 都指美国城市居民后，将下面的 JSON 数组保存为别名文件，再用独立工作目录复跑。图表原有标签及其他筛选条件仍可从各自的关系中核查。

```json
[
  {"kind":"subject","chart_id":"chart_00002_06.png","label":"Urban","canonical":"U.S. urban residents"},
  {"kind":"subject","chart_id":"chart_00002_08.png","label":"Urban","canonical":"U.S. urban residents"}
]
```

## 输出

| 文件 | 内容 |
|---|---|
| `entities.jsonl` | 实体 ID、角色、规范名称、原始提及、对齐规则和图表列表 |
| `relations.jsonl` | 主体 ID、指标 ID、数值、限定条件和来源，包括断言 ID、文本、图表、原图路径、页码及定位线索 |
| `shared_entities.jsonl` | 至少出现在两张图表的实体，可供之后的多图检索使用 |
| `alignment_candidates.jsonl` | 未自动合并的重复歧义标签及对应图表和实体 ID |
| `summary.json` | 提取、对齐和待复核计数 |

这些文件可作为第三阶段的图构建输入。阶段二可离线运行，已有 RAG-Anything 图索引不受影响。
