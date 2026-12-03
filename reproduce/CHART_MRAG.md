# 在服务器上评测 Chart-MRAG

从当前仓库根目录运行以下命令。使用 Python 3.11，准备支持 RAR 的 unrar，以及提供 OpenAI 兼容接口的文本、视觉和 embedding 服务。文本和视觉使用同一服务地址，可使用不同模型。裁判需要支持 JSON object 输出。

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e '.[image]' datasets python-dotenv openai
hf download ymyang/Chart-MRAG --repo-type dataset --local-dir data/chart-mrag
unrar x -o- data/chart-mrag/charts.rar data/chart-mrag/
python -m reproduce.chart_mrag check
```

当前发布版本的全量数据已通过 check 验证，共 8,942 条候选证据、4,738 道题，所有金标准证据 ID 都能映射到语料。只限制 query 的题数仍会建立完整索引。

复用已有的 MMLongBench Conda 环境时，跳过创建虚拟环境和重装项目。若环境中已有 transformers 4.57.6，将它的 Hub 约束与 datasets 一起交给 pip 解析，然后检查整个环境：

```bash
python -m pip install "huggingface-hub>=0.34.0,<1.0" "datasets" "transformers==4.57.6"
python -m pip check
```

在仓库根目录创建或补充 `.env`。将示例值替换为实际服务地址、模型 ID、密钥和 embedding 输出维度。已有 shell 环境变量优先。

```dotenv
LLM_BINDING_HOST=http://your-model-server:8000/v1
LLM_BINDING_API_KEY=your-key
LLM_MODEL=your-text-model
VISION_MODEL=your-vision-model
EMBEDDING_BINDING_HOST=http://your-embedding-server:8001/v1
EMBEDDING_BINDING_API_KEY=your-key
EMBEDDING_MODEL=your-embedding-model
EMBEDDING_DIM=1024
JUDGE_MODEL=your-judge-model
```

评分优先读取 JUDGE_MODEL，留空时沿用 EVALUATION_MODEL。首次评分会记录裁判配置，续跑时使用同一个裁判。

裁判默认复用文本模型的服务和密钥，也可设置 JUDGE_BINDING_HOST 和 JUDGE_BINDING_API_KEY。check 只读取本地文件。index 会对整份语料调用模型并产生费用。先在全语料索引上随机抽 40 题，再扩展到全量。

```bash
python -m reproduce.chart_mrag index
python -m reproduce.chart_mrag query --limit 40
python -m reproduce.chart_mrag score
python -m reproduce.chart_mrag query
python -m reproduce.chart_mrag score
```

如遇 APIConnectionError，在运行 index 的同一目录、同一终端执行
`python -m reproduce.chart_mrag services`。该命令使用当前配置各发送一次文本、
图像和向量请求，并校验向量维度。index 也在打开索引前执行这三项检查。
本机 Ollama 可先用 `ss -ltn | grep -E '11434|11444'` 检查监听端口。

各阶段可重复执行。默认输出在 exp/chart_mrag，可用 --work 指定另一组实验。每次使用相同的 --data 和 --work，保持图像绝对路径稳定，同一工作目录一次运行一个进程。索引按证据 ID 检查完成状态，预测和裁判结果逐题提交 SQLite，中断后重跑相同命令。query 和 score 正常结束后分别导出 answers.jsonl、scores.jsonl，summary.json 给出已评分数量、数据集总数和已评分样本上的均值。更换模型、语料或查询模式时使用新的工作目录。

按官方文本与图表语料分别入库，以语料 ID 作为来源和文档 ID。查询使用 RAG-Anything 的 VLM 增强入口，只有检索上下文含有效图像路径时才发送原图。检索诊断单独使用 LightRAG 的 aquery_data 和相同参数，按 chunk 顺序去重来源；它记录独立检索结果，不能视为最终模型实际看到的精确证据。all_evidence@k 表示前 k 个来源包含全部金标准证据的题目比例，fraction_recalled@k 是每题命中证据占比的宏平均。检索默认 mix，chunk_top_k=10，关闭 rerank。

Correctness 与 Coverage 使用本项目的裁判提示词。裁判按语义、数值和限定条件匹配关键点；Coverage 是匹配比例，Correctness 要求全部匹配且没有多余或错误事实。指标取值 0 到 1。与论文比较时应同时报告裁判、生成模型、检索模式、样本数及评分提示差异。

[数据集与文件](https://huggingface.co/datasets/ymyang/Chart-MRAG/tree/main) · [论文及指标定义](https://arxiv.org/html/2502.14864v1)

