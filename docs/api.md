# Agent 工具与 REST API

本文描述迭代一接口。迭代二新增接口与六个独立工具见 [iteration2-api.md](iteration2-api.md)。

## Agent 工具

- `run_governance(task_id)`：进入已登记任务的完整治理工作流。
- `get_task_status(task_id)`：读取真实状态、阶段和 YARN 作业编号。
- `query_task_evidence(task_id, question)`：只基于成功任务的报告回答追问。

未配置兼容大模型时，离线 Agent 支持评分、处置、时间边界、版本和执行证据问题。配置大模型后，模型收到的是裁剪后的报告数据；模型失败会回退，绝不会代替 Hadoop 产生指标。

## REST 接口

### `POST /api/tasks`

```json
{
  "prompt": "请使用默认规则清洗 MovieLens 1M……",
  "rule_version": "clean-rules-v1.0.0",
  "scoring_version": "scoring-v1.0.0"
}
```

返回 HTTP 202 和任务状态。未登记版本返回 HTTP 422。

### 查询与结果

- `GET /api/tasks`：最近 30 个任务。
- `GET /api/tasks/{id}`：状态、进度、错误、数据版本和 YARN Application ID。
- `GET /api/tasks/{id}/result`：成功任务完整报告；未成功返回 409。
- `POST /api/tasks/{id}/questions`：请求体为 `{"question":"为什么唯一性提高？"}`。
- `GET /api/tasks/{id}/samples?kind=clean&table=ratings&offset=0&limit=20`：读取清洗、隔离或重复样例。
- `GET /api/tasks/{id}/download`：下载完整 ZIP。
- `GET /api/health`：API、SQLite、HDFS、YARN、执行模式和 Agent 模式。

## 状态语义

FAILED 的 `error` 会说明真实失败环节。SUCCEEDED 只表示工作流与报告成功生成，不代表所有现实质量问题都已解决。前端必须检查 `execution.verified_hadoop`，课堂验收时该值必须为 `true`。

