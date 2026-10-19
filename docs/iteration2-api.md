# 迭代二 REST 与 Agent 工具

统一前缀 `/api/analysis`，原 `/api/tasks` 保留。`GET /docs` 可看自动生成的完整输入 schema。

## 数据与训练

- `GET /sources`：可选迭代一登记来源；REGISTERED 只表示发现 manifest，训练时还会完整核验。
- `GET /tools`：六个独立工具及选型依据。
- `POST /runs`：返回 202 和运行标识。例：

```json
{
  "source_id": "packaged-iteration1",
  "clean_version": "clean-d801478378aa4b26",
  "config": {
    "n_clusters": 5, "eps": 2.0, "min_samples": 10,
    "min_history": 5, "n_components": null,
    "retention": 0.9, "comparison_clusterer": "kmeans"
  }
}
```

`source_id` 也可以为成功的迭代一 task_id。显式 n_components 优先于 retention。完整训练使用同一份全部事件执行六种算法，互不投票合并。

- `GET /runs`、`GET /runs/{id}`：历史、状态、phase、progress、错误与版本。
- `GET /runs/{id}/report`：成功任务的已核验完整报告。

## 查询与独立工具

所有下列查询均位于 `/runs/{id}` 后：

| 路径 | 请求 |
|---|---|
| POST /predict | user_id、movie_id、as_of，algorithm 可选，threshold 可选 |
| POST /clusters | user_ids 可选，algorithm 可选，n_clusters/eps/min_samples 可选，refit_subset 默认 false |
| POST /reductions | user_ids、algorithm、n_components 或 retention、comparison_clusterer、聚类参数、refit_subset 均可选 |
| POST /questions | question，user_id/movie_id/as_of/user_ids/algorithm/threshold 及聚类降维参数可选 |
| POST /tools/{tool} | 下表对应的同类输入；该路径仅调用这一种算法 |

| 工具 | algorithm | 类型 |
|---|---|---|
| predict_high_score_lr | logistic_regression | 分类 |
| predict_high_score_tree | decision_tree | 分类 |
| cluster_users_kmeans | kmeans | 聚类 |
| cluster_users_dbscan | dbscan | 聚类 |
| reduce_users_pca | pca | 降维 |
| reduce_users_svd | truncated_svd | 降维 |

分类例：

```json
{"user_id":1,"movie_id":1193,"as_of":977984496}
```

未指定算法返回两模型的实际 probability、label、threshold_used、model_version、params、绑定版本及保存阈值的测试指标。单独工具支持 `threshold: 0.6`；此时保存 F1 仍明确标记为原验证阈值的评价。

聚类参数和子集例：

```json
{"algorithm":"kmeans","n_clusters":2,"user_ids":[1,2,3,4,5,6],"refit_subset":true}
```

降维参数例：

```json
{"algorithm":"pca","n_components":2,"comparison_clusterer":"dbscan","eps":2,"min_samples":10}
```

无参数覆盖时从基准登记模型筛选用户；有覆盖时实际计算并登记新 `variant-<hash>`。`refit_subset=true` 时使用指定集合拟合，至少需要 3 位历史充足用户，群数须小于用户数。若只指定 user_ids，不改变全体模型或指标人口。未知用户与历史不足放在 `unavailable`，不产生虚构标签。

自然语言例：`预测用户 1 对电影 1193 是否会给高分`、`用户 1 属于哪个群体`、`用 PCA 将画像压缩到 2 维`、`DBSCAN 聚类 eps=2 min_samples=10`、`比较分类指标与版本`、`还有哪些问题无法验证`。支持问题中的单个用户/电影 ID，也可结构化提供用户集合。

缺省分类 as_of 为请求时点，返回实际 Unix 秒；统计仍冻结于 T1。算法选择和 ID/参数解析是确定性规则，不是任意自然语言理解；不支持的问题明确返回 UNSUPPORTED_REQUEST。

## 证据、样例与文件

- `GET /calls`：最近 100 条工具调用、输入、版本、耗时或错误记录。
- `GET /samples?kind=profiles&offset=0&limit=20`；kind 可为 profiles、memberships、logistic_regression、decision_tree。
- `GET /files/{name}`：可读登记报告/画像/群体/预测/坐标/SVG；模型不提供下载。
- `GET /download`：基准报告 ZIP，核验登记文件及压缩包哈希后返回。
- `GET /variants/{version}/files/result.json`、`projection.svg`：参数/子集重算的结果与图表；直接使用响应中的 result_url/chart_url。

## 明确状态

| 情况 | HTTP / 状态 |
|---|---|
| 输入字段非法、未知算法或多余字段 | 422 |
| 已知实体无训练历史 | 200，可预测，冷启动提示 |
| 主表中不存在实体 | 422 UNKNOWN_ENTITY（集合查询放入 unavailable） |
| 公开预测 as_of ≤ T2 | 422 INVALID_TIME |
| 缺少 ID | 200 NEEDS_INPUT，不调用预测工具 |
| 不支持问题 | 200 UNSUPPORTED_REQUEST，无推测回答 |
| 任务未成功 | 409 NOT_COMPLETED |
| 模型缺失 | 409 MODEL_UNAVAILABLE |
| 哈希或版本不符 | 409 VERSION_MISMATCH |
| 无合格用户 | 200 NO_ELIGIBLE_USERS；重新拟合人口不足时 409 INSUFFICIENT_HISTORY |
| 单类、全噪声或单群 | 指标 null，并有 unavailable_reason |

SUCCEEDED 表示流水线已完成，不能解释为分类概率已校准、聚类语义正确或现实属性真实。
