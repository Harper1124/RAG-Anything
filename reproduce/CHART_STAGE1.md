# 阶段一 · 图表原子断言

从仓库根目录运行。独立命令仅请求 OpenAI 兼容的视觉服务，不初始化 LightRAG、不调用嵌入服务。手工准备一个只含图表的目录即可，不需要问题、答案或标注。支持 PNG、JPEG、WebP。暂不自动分类普通照片，也不估读无标签的数据点。

## Linux 服务器快速测试

建议 Python 3.11。已有项目环境可以直接复用。服务器在仓库根目录切换到 chart 分支并拉取更新。

```bash
git switch chart
git pull --ff-only origin chart
python -m pip install openai python-dotenv "Pillow>=10"
python -m unittest discover -s tests -p 'test_chart_pipeline.py' -v

export LLM_BINDING_HOST=http://127.0.0.1:8000/v1
export LLM_BINDING_API_KEY=EMPTY
export VISION_MODEL=qwen-vl14b
curl -sS "$LLM_BINDING_HOST/models" -H "Authorization: Bearer $LLM_BINDING_API_KEY"

python -m reproduce.chart_pipeline extract --data data/my_charts --work exp/chart_s1 --limit 1
head -n 3 exp/chart_s1/observations.jsonl
cat exp/chart_s1/summary.json
python -m reproduce.chart_pipeline extract --data data/my_charts --work exp/chart_s1
python -m reproduce.chart_pipeline validate --work exp/chart_s1
```

替换地址、凭据及模型名。VISION_MODEL 必须与服务实际部署名一致。可将这三个变量写在仓库根目录的 .env，环境变量优先。--data 也可直接指向一张图。单图与批量使用同一根目录和 --limit 可复用缓存。若服务上下文较短，可先加 --max-tokens 4096。默认 8192，设得太低可能截断密集图。确认错误日志后再扩大规模。

## 排查 400 Failed to load image or audio file

部分 Chart-MRAG 图片扩展名为 .png，实际编码为 WebP。默认 --image-format auto 先用 Pillow 解码，WebP 转成真正的 PNG，透明区域合成白底，原图不变。若仍报错，按下列命令确认服务器文件内容并测试 JPEG。更换传输格式自动隔离缓存。

```bash
python -c "from PIL import Image; im=Image.open('data/my_charts/chart_00001_01.png'); im.load(); print(im.format, im.size, im.mode)"
python -m reproduce.chart_pipeline extract --data data/my_charts/chart_00001_01.png --work exp/chart_jpeg_probe --image-format jpeg --retries 0
cat exp/chart_jpeg_probe/errors.jsonl
```

若本地解码成功且两种格式均被拒绝，请检查服务是否加载了视觉模型、是否接受 OpenAI 兼容的 image_url 数据 URI，以及网关是否改写了图片字段。保留服务端报错日志，避免公开密钥或完整图片请求体。

## 提示词更新后的复测

两组提示词只给字段约束，不含具体业务示例。旧缓存回放只能检验解析修复，无法去掉旧提示词对模型响应的影响。要比较新提示词，分别使用新目录重新提取。以下命令以服务器实际的十张图片目录为准，先用文件名确认选中的是同一批。

```bash
for mode in simple hierarchical; do
  python -m reproduce.chart_pipeline extract --data data/my_charts --work "exp/chart_${mode}_v3" --slot-mode "$mode" --image-format jpeg --limit 10 --retries 1
done
python -m reproduce.chart_pipeline compare --work exp/chart_simple_v3 --other-work exp/chart_hierarchical_v3 > exp/chart_compare_v3.jsonl
```

首轮分别按两种槽位生成。出现断言冲突、没有可用断言或响应截断时，下一次请求改为按面板转录表格。类别表按组和分段交叉读取，时间表按系列和日期交叉读取。程序将每个单元格还原为当前模式的六个槽位。列数不符时拒绝整行，空单元格保留缺口并提示复核。不会拼接两次响应。只有模型报告不完整时，仍用原槽位提示复核。

compare 的 errors 汇总所选响应的错误次数，table_retry 表示最终结果采用了表格格式。两组共用表格重试，因此默认结果衡量完整流程。单独比较槽位提示时请另建工作目录并对两组都设置 `--retries 0`。缓存键包含重试次数。

人工复核 chart_00003_03 时，按从左到右的三个柱头逐根检查。左面板每柱有三个教育分段，右面板每柱有两个贫困状态分段，共 15 条。特别检查 Working 对应的 95% 为 Not living in poverty，5% 为 Living in poverty，时期均为 2019–21。测试中的手工转录只验证转换逻辑。

解析器优先读取严格 JSON。失败时仅处理字符串外的行注释、块注释、尾逗号，以及已识别的月份缩写年份闭合引号错误。charts.jsonl 的 json_repairs 记录修复类型，cache 保留未改写的原始响应。回放在原工作目录内重写导出文件，保留实验基线时请先复制工作目录。

程序只把唯一匹配的系列标签映射到已声明 ID。多个方向共用模糊总计名称时保留错误。坐标轴可以是标量数组，仅有年份轴且数据点没有明确绑定年份时，不按位置推算。建议检查 errors.jsonl 中的具体字段和行号。

## 复跑与输出

```bash
# 使用已有原始响应重新解析，不访问模型，重写本轮导出文件
python -m reproduce.chart_pipeline replay --work exp/chart_s1
# 默认复用 ok 和 partial，失败项总是重试；这里同时重试 partial
python -m reproduce.chart_pipeline extract --data data/my_charts --work exp/chart_s1 --retry-partial
# 重跑所有图，保留旧实验时请改用新的 --work
python -m reproduce.chart_pipeline extract --data data/my_charts --work exp/chart_s2run --force
```

每次导出覆盖该 work 下的本轮清单。缓存按输入根目录、相对路径、图片摘要、模型、服务地址、提示词、版本和输出长度隔离。一个工作目录同时只运行一个进程。服务别名不变但权重变化时换工作目录。--retries 控制输出校验不通过时追加的请求次数，默认 1，设为 0 可限制模型调用。SDK 对部分网络错误另有一次重试。

| 文件 | 用途 |
|---|---|
| manifest.json | 本次提取配置，不记录密钥 |
| cache/*.json | 每图缓存、原始模型输出和清洗后的记录。中断后重新运行 extract 复用 |
| charts.jsonl | 每图一条，含来源、状态、观测及异常 |
| observations.jsonl | 每条有效原子断言一行，供人工核验及后续阶段使用 |
| errors.jsonl | 无法解析、冲突、不可读或不完整的条目及原因 |
| summary.json | 本轮图数、断言数及出现过的状态计数 |

## 两种槽位模式（schema_version 3）

在根目录 .env 中写 CHART_SLOT_MODE=simple 或 CHART_SLOT_MODE=hierarchical。默认 simple。独立提取的优先顺序为 --slot-mode、进程环境变量、.env、默认值。validate 和 replay 按 manifest.json 记录的模式读取，切换环境变量不会改变旧实验。旧版 schema 2 需要重新提取。

### 简写模式 simple

模型只输出 observations，每个数据点包含五个短文本字段。Python 用可信的输入元数据补齐 source，避免反复让模型生成文档 ID、图表 ID 或页码。visual 和 qualifiers 可为空，无时间限定时保留其他条件。数值和单位保留在同一字符串。示例为程序生成的 slots。

```json
{
  "source":{"doc_id":null,"chart_id":"a.png","page_idx":null},
  "visual":"blue bar",
  "subject":"Adults aged 18-29",
  "metric":"Favorable view of public transport",
  "qualifiers":"Canadian respondents aged 18-29",
  "value":"52%"
}
```

### 分层模式 hierarchical

模型输出下面三层。程序从图表到系列再到观测，依次逐字段覆盖 qualifiers 和 unit。省略字段时继承，显式 null 清空，filters 整组替换。系列 ID 必须唯一，未知引用的观测隔离。统计总体 population 和子群分母 denominator 分开。无时间时不生成时间断言。

```json
{
  "chart":{"type":"bar","metric":"Opinion of public transport","unit":"%",
           "qualifiers":{"geography":"Canada","population":"Canadian adults"}},
  "series":[{"id":"S1","label":"Favorable","color":"blue"}],
  "observations":[{"subject":"Adults aged 18-29","series":"S1","value":"52",
                   "qualifiers":{"denominator":"Canadian respondents aged 18-29"}}],
  "incomplete":false
}
```

两种模式的原生 JSON 均保存在 charts.jsonl 的 extraction 字段。observations.jsonl 逐行保存 slot_mode、来源、obs_id、slots 和 assertion。分层模式的 slots 已展开为六组结构化信息，断言包含主体、测量指标、系列标签、数值及其适用条件。不同模式的 obs_id 不能用于逐点匹配。

### 同图对照实验

在同一目录下按相同顺序抽图，固定模型、图片传输、重试和输出预算。不同模式使用独立工作目录，程序拒绝跨模式复用。以下用命令行覆盖 .env，方便连续执行。

```bash
for mode in simple hierarchical; do
  python -m reproduce.chart_pipeline extract --slot-mode "$mode" --data data/my_charts --work "exp/s1_$mode" --image-format jpeg --limit 10
  python -m reproduce.chart_pipeline validate --work "exp/s1_$mode"
done
python -m reproduce.chart_pipeline compare --work exp/s1_simple --other-work exp/s1_hierarchical > exp/s1_compare.jsonl
head -n 1 exp/s1_compare.jsonl | python -m json.tool --no-ensure-ascii
```

compare 不调用模型。它核对文件相对路径和图片 SHA-256，再按图列出两侧的状态、有效断言数和断言文本，失败图片也保留。人工对照原图按图元和系列一对一匹配。准确率用正确断言数除以生成断言数，完整率用正确覆盖的图元数除以人工确认的目标图元数。建议单独统计重复行、漏掉的系列、主体错绑和限定条件遗漏。断言数量不能直接代表准确率或完整率。

ok 表示结构校验通过，partial 表示保留可用行且仍需复核，failed 表示无可用断言。任一 failed 导致非零退出码，处理其他图后仍汇总导出。validate 检查 charts.jsonl 的字段、观测 ID、断言文本和状态一致性，不判断数值是否符合原图。人工核对时重点看漏行、标签错绑、分母和单位。原始响应及图片路径可能包含私有信息，按数据权限保管。

## 接入 RAG-Anything

在已有完整项目环境中执行以下测试。缺少 lightrag 时处理器测试会跳过，仅跑独立提取测试即可。完整仓库可按原项目说明安装依赖。

```bash
python -m unittest discover -s tests -p 'test_chart*.py' -v
```

启用 RAGAnythingConfig(enable_image_processing=True, enable_chart_processing=True)，或者设置 ENABLE_CHART_PROCESSING=true。vision_model_func 须支持 messages 参数以及多模态 image_url 输入。普通图片不变，已知图表传入如下条目。

```python
await rag.insert_content_list(
    [{"type": "image", "is_chart": True, "chart_id": "report-A/fig-1",
      "img_path": "/data/a.png", "page_idx": 0}],
    file_path="report-A.pdf", doc_id="report-A",
)
```

chart_id 应全局唯一。图表专用记录写到 LightRAG 工作目录的 chart_records/<模式>/。两种模式建图时使用不同的 LightRAG 工作目录。没有可用观测时退回原图片描述。Chart-MRAG 的 read_corpus 在 ENABLE_CHART_PROCESSING=true 时自动为图表加标记。若需直接运行基准，按 CHART_MRAG.md 准备服务及完整数据并使用新的 --work。该路径会调用原有通用实体抽取，独立 CLI 的缓存不自动用于基准。阶段一不包含专门的跨图实体对齐、图扩展或问答评测。
