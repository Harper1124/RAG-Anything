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

## 六类槽位（schema_version 2）

新版需要重新读图。请用新的 --work 目录，旧版七字段缓存缺少独立限定条件，不能通过 replay 补全。以下为不含时间限定的合成观测示例，仅展示 slots。

```json
{
  "source": {"doc_id":null,"chart_id":"a.png","page_idx":null,"mark":"18–29 / Favorable"},
  "visual": {"chart_type":"bar","color":"blue","legend":"Favorable","x_axis":"%","y_axis":"Age"},
  "subject": {"name":"Adults aged 18–29","type":"population"},
  "metric": {"target":"Public transit","statistic":"share","direction":"Favorable"},
  "qualifiers": {"time":null,"time_status":"not_specified","geography":"Canada","denominator":"Canadian respondents aged 18–29","filters":["age 18–29"]},
  "value": {"number":52,"unit":"%","precision":0,"read_method":"printed"}
}
```

- source 的文档 ID、图表 ID 和页索引由调用方提供，独立图片没有文档或页码时留空。mark 描述行和系列等图元位置。
- visual 保留图内视觉编码。subject 表示被测对象或子群，metric 分离测量目标、统计量和回答方向。
- qualifiers 的子字段互相独立。time_status 可取 specified（有明确统计期）、not_specified（图中未注明）、not_applicable（时间不适用）、unreadable（有日期但看不清）。后三种均写 time=null，不进入断言文本。不因缺时间丢弃有效观测。两个空时间不能证明同期，也不能用于跨年计算。
- filters 为字符串数组，[] 表示无额外筛选，null 表示未知。模型可在 shared 中提供图级 visual、metric 和 qualifiers，行内字段优先，显式 null 清除继承值。不同子群须分别确定分母。导出时每条观测展开六组槽位。
- value 的 precision 是图中印刷数值的小数位数，未知时为 null。首版只接受 printed，百分数按 52 和 % 表示。相同定位及口径的冲突读数隔离。obs_id 取决于来源、语义、视觉、限定和单位，修订读数不改变 ID。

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

chart_id 应全局唯一。图表专用记录写到 LightRAG 工作目录的 chart_records/。没有可用观测时退回原图片描述。Chart-MRAG 的 read_corpus 在 ENABLE_CHART_PROCESSING=true 时自动为图表加标记。若需直接运行基准，按 CHART_MRAG.md 准备服务及完整数据并使用新的 --work。该路径会调用原有通用实体抽取，独立 CLI 的缓存不自动用于基准。阶段一不包含专门的跨图实体对齐、图扩展或问答评测。
