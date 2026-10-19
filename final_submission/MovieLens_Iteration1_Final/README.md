# MovieLens 数据治理 Agent（迭代一）

这是一个由 Agent 驱动、实际调用 Hadoop Streaming/YARN 的 MovieLens 1M 数据清洗与五维质量评估系统。一次自然语言请求会依次执行清洗前评分、数据清洗、清洗后评分和报告生成，并保留作业编号、数据版本、规则版本、T1/T2 与逐行处置证据。

## 一键运行

前置条件：64 位 Docker Desktop，建议至少为 Docker 分配 6 GB 内存。项目第一次构建需要下载 Hadoop 3.5.0 镜像依赖。

```powershell
docker compose up --build
```

服务就绪后访问：

- 系统页面：http://localhost:8000
- HDFS NameNode：http://localhost:9870
- YARN ResourceManager：http://localhost:8088
- MapReduce History：http://localhost:19888

页面顶部的 HDFS 与 YARN 指示灯均为绿色后，即可提交默认提示。完整数据运行时间取决于 Docker 可用资源。停止服务使用 `docker compose down`；不要添加 `-v`，否则会删除 HDFS、任务记录和产物卷。

## 可选大模型配置

系统无密钥也可运行，离线 Agent 支持启动任务和基于报告证据的常用追问。如需兼容大模型回答，复制 `.env.example` 为 `.env` 并填写：

```dotenv
LLM_BASE_URL=https://your-provider.example/v1
LLM_API_KEY=...
LLM_MODEL=...
```

密钥只在后端使用。大模型不可用、超时或返回空结果时自动回退到离线证据回答；任何模式都不能替代 Hadoop 生成评分。

## 测试

```powershell
python -m unittest discover -s tests -v
npm --prefix frontend ci
npm --prefix frontend run build
docker compose config
```

完整 Hadoop 验收：启动 Compose，在页面提交附件给出的默认提示；结果页必须显示 `application_...` 作业编号和“✓ Hadoop 已验证”。`HADOOP_MODE=local` 仅供开发测试，页面会明确显示“测试模式”，不可用于实验验收。

## 产物

每个成功任务可下载一个 ZIP，其中包含：

- `users.tsv`、`movies.tsv`、`ratings.tsv`：UTF-8、带表头的清洗数据；
- `quarantine.jsonl`：隔离记录、原始行号、原因和规则版本；
- `duplicates.jsonl`：被去重记录；
- `report.json`、`report.md`：机器可读与汇报用评估报告；
- `manifest.json`：源/清洗哈希、版本、T1/T2 和评分配置。

详细设计见 [系统设计](docs/system-design.md)、[规则与评分](docs/scoring-and-rules.md)、[API](docs/api.md)、[实验与验收](docs/experiment-report.md)。

