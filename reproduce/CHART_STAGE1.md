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

六组槽位中数值组包含 value 和 unit，保留七个 JSON 键。示例输出中的 ID 为简写。

```json
{"chart_id":"a.png","image":"/data/a.png","obs_id":"…","slots":{"subject":"U.S. adults","metric":"Economy is a top priority","time":"2022","value":52,"unit":"%","population":"All US adults","visual_mark":"blue bar"},"assertion":"2022 | U.S. adults | Economy is a top priority = 52% | Population: All US adults | Mark: blue bar"}
```

subject 是被测对象或子群，population 是统计总体或分母。缺失的时间、单位、人群等允许 null。至少需要一个主体或总体、指标、视觉定位和有限数值。无法读取的行进入错误记录。相同图元同值去重，冲突值均隔离。百分数保留数值 52 和单位 %。visual_mark 应包含系列、类别或面板等可区分信息。obs_id 由图 ID 及除 value 外的槽位生成，修改读数不改变 ID，模型改写描述会改变 ID。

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
