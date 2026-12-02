# MovieLens 治理、分析与知识图谱 Agent（迭代三）

迭代一通过 Hadoop Streaming/YARN 完成清洗与五维质量评估；迭代二复用正式清洗产物，增加高分分类、用户聚类与画像降维；迭代三在同一训练期数据边界上构建版本化电影知识图谱，并提供推荐、图挖掘与链接分析 Agent。全部页面只展示已登记的实际运行产物。

课程提交与验收概览见 [提交说明](提交说明.md)。

实现和需求对应见 [迭代二说明](docs/iteration2.md)、[迭代三说明](docs/iteration3.md)；接口见 [迭代二 API](docs/iteration2-api.md) 与 [迭代三 API](docs/iteration3-api.md)。实际全量实验报告和可复核指标位于 `docs/iteration2-experiment.md` 与 `docs/iteration2-results.json`。

## 本地运行迭代一至迭代三（Windows）

已安装 Python 3.13 与 Node.js 时，在仓库根目录执行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run-local.ps1
```

访问 http://127.0.0.1:8000，默认进入“迭代二”；通过顶部工作区切换到“迭代三 · 知识图谱”。脚本安装后端依赖、构建前端后启动本机服务。任务记录和模型默认保留在 `state/`、`artifacts/analysis/` 与 `artifacts/graph/`。迭代三需要先选择与迭代一清洗版本一致的成功迭代二分析运行，再构建图谱；图谱成功后才允许调用三类任务。

此入口将迭代一设为本地测试模式。迭代二读取的正式数据仍保留历史 Hadoop 执行证据；本轮训练引擎明确标记为单机 scikit-learn。需要重新执行真实 Hadoop 清洗时使用下方 Compose。

只训练、不启动页面：

```powershell
$env:PYTHONPATH = 'backend'
.\.venv\Scripts\python.exe -X utf8 -m app.analysis.cli --clean-version clean-d801478378aa4b26
.\.venv\Scripts\python.exe -X utf8 scripts/verify_analysis.py --write-docs
```

默认输入为 `final_submission/MovieLens_Iteration1_Final/results`；可用 `ITERATION1_RESULTS_DIR` 指定其他正式目录，或通过页面选择本机已成功的治理任务。接口只接受登记来源 ID，不接受任意文件路径。

## 迭代二算法与边界

- 分类：逻辑回归、决策树；六项语义特征与调参网格沿用作业四 PDF，主指标 F1 / ROC-AUC。
- 聚类：K-Means、DBSCAN；训练期画像、历史不足提示、群体摘要及代表电影。
- 降维：PCA、截断 SVD；支持维数或解释方差阈值、聚类对照、资源统计与二维 SVG。
- 训练期按同秒批次先查询后更新；验证、测试、公开预测冻结 T1 快照。公开预测时点必须晚于 T2。
- 未指定算法时两种对照；未知 ID、缺失模型、输入版本不一致和不适用指标明确报状态。
- 已确认采用 K-Means、DBSCAN、PCA、截断 SVD，继续使用现有实现与训练结果。课件原文件未提供，不声称已核验 PPT 内容。

## 迭代三算法、知识图谱与边界

- 知识图谱：保存用户、电影、类型实体；T1 前评分关系、电影类型关系，以及带迭代二版本来源的画像/群体派生关系。构建时校验迭代一与迭代二的 `clean_version` 一致，所有产物由 manifest 哈希保护。
- 推荐：基于内容的类型画像相似度与 Item-Item 协同过滤；默认同时调用两种方法，并排除用户已评分电影。每项结果带有类型重合或共评分邻居证据。
- 图挖掘：基于同一电影共评分投影提供确定性模块度社区与标签传播社区，返回社区摘要、代表电影和结构指标。
- 链接分析：提供 PageRank 与个性化 PageRank；分数表示图中结构重要性，不能解释为电影质量或用户偏好。
- 数据边界：知识图谱及其任务投影只使用 `Timestamp <= T1` 的评分；验证期仅用于既有算法选择，测试期不参与构图、推荐、社区或链接关系。
- Agent 工具：`recommend_content_genre`、`recommend_item_item_cf`、`mine_communities_modularity`、`mine_communities_label_propagation`、`rank_movies_pagerank`、`rank_movies_personalized_pagerank`。未指定算法时同类两种工具对照；图谱未完成、版本不一致、未知 ID 与历史/候选不足均返回明确状态。

## Docker 运行完整治理与分析系统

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
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
npm --prefix frontend ci
npm --prefix frontend run build
docker compose --env-file .env.example config --quiet
```

完整 Hadoop 验收：启动 Compose，切换“迭代一 · 数据治理”并提交默认提示；结果页必须显示 `application_...` 作业编号和“✓ Hadoop 已验证”。`HADOOP_MODE=local` 仅供开发测试，迭代一结果页会明确显示“测试模式”，不可用于 Hadoop 实验验收。

## 产物

每个成功任务可下载一个 ZIP，其中包含：

- `users.tsv`、`movies.tsv`、`ratings.tsv`：UTF-8、带表头的清洗数据；
- `quarantine.jsonl`：隔离记录、原始行号、原因和规则版本；
- `duplicates.jsonl`：被去重记录；
- `report.json`、`report.md`：机器可读与汇报用评估报告；
- `manifest.json`：源/清洗哈希、版本、T1/T2 和评分配置。

详细设计见 [系统设计](docs/system-design.md)、[规则与评分](docs/scoring-and-rules.md)、[API](docs/api.md)、[实验与验收](docs/experiment-report.md)。

`final_submission/` 下的旧迭代一源码与压缩包是历史材料；运行入口为当前仓库根目录。迭代二报告下载包包含报告、画像、群体、测试预测和图表，训练模型仅保存在本机产物目录，供下一轮程序加载。

## 迭代三前端验收

在「迭代三」页先选择一次成功的迭代二分析运行，只有清洗版本匹配的数据源可用于构建图谱。图谱完成后，可搜索且点击用户、电影和类型节点，查看真实属性、评分、来源与版本。推荐、社区挖掘和链接分析会并列展示两种算法的结果与指标；推荐结果带有可核验的图谱路径，并可下载本次真实 JSON 报告。

