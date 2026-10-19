# 系统设计与运行机制

## 架构

系统由两个 Docker 服务组成：

1. `hadoop` 在一个 Linux 容器内启动 NameNode、DataNode、ResourceManager、NodeManager 和 JobHistoryServer，形成单节点伪分布式集群。
2. `app` 包含 Hadoop 客户端、FastAPI、SQLite 任务库和构建后的 React 页面。后端将原始文件上传 HDFS，通过 Hadoop Streaming 将 Python 工作者提交给 YARN。

原始、中间和清洗数据保存在 HDFS；报告和下载包保存在持久化 artifact volume；任务状态和追问记录保存在 SQLite。浏览器只访问 FastAPI，不接触 API 密钥或本地文件路径。

## 任务流程

任务状态严格按以下次序更新：

`QUEUED → VALIDATING → PRE_EVALUATING → CLEANING → POST_EVALUATING → REPORTING → SUCCEEDED/FAILED`

- VALIDATING：检查三个输入文件并计算源文件 SHA-256。
- PRE_EVALUATING：YARN 作业用 `scoring-v1.0.0` 评估原始数据。
- CLEANING：YARN 作业解析、修复、去重、冲突归并、隔离并输出证据。
- POST_EVALUATING：重新上传清洗后的 UTF-8 TSV，由 YARN 用完全相同的评分器评估。
- REPORTING：生成版本、T1/T2、JSON/Markdown 报告和 ZIP。

每个 Streaming 作业使用 HDFS 中的种子输入创建一个 mapper；三个数据文件通过 Hadoop distributed cache 本地化到 YARN 容器。清洗和评分逻辑因此在 YARN mapper 中执行，而不是由 API 伪造。报告仅在三个阶段均成功后生成。

## 可信性与失败处理

- FastAPI 只接受已登记的 `clean-rules-v1.0.0` 与 `scoring-v1.0.0`。
- 任务未成功时结果、样例和下载接口返回冲突状态，不生成占位数据。
- Hadoop 进程返回非零码时保存真实日志摘要并进入 FAILED。
- 服务重启时遗留的非终态任务会标记为 FAILED，避免把中断任务显示为仍在运行。
- 报告中的 `verified_hadoop=true` 仅在 Streaming 模式且捕获到真实 `application_...` 编号时成立。
- SQLite 为 WAL 模式，并为任务时间和消息任务键建立与实际查询相符的索引。

## 后续迭代接口

后续机器学习迭代应只读取同一个 `clean_version` 下的 TSV 和 `manifest.json`。训练记录为 `Timestamp ≤ T1`，验证记录为 `T1 < Timestamp ≤ T2`，测试记录为 `Timestamp > T2`。不得重新按随机比例切分或混用其他任务的版本产物。

