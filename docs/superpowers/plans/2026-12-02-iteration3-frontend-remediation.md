# 迭代三前端展示整改 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让迭代三用真实图谱产物展示可查询子图、两套算法的可读结果和可下载证据。

**Architecture:** `GraphSnapshot` 从已校验的图谱 JSONL 中读取节点和边，`GraphService` 提供有界子图、证据、比较和下载接口。React 通过 SVG 和结构化表格消费真实接口数据，取代原始 JSON 预览。

**Tech Stack:** FastAPI、Pydantic、SQLite、NumPy/SciPy、React、TypeScript、SVG、Vite。

## Global Constraints

- 图谱节点、边、评分、指标和下载内容必须来自当前 `run_id` 的真实图谱产物或真实算法调用。
- 不新增图可视化依赖，不绘制全图；子图必须限制节点与边数。
- 图谱未完成时三个任务不可运行，并返回结构化中文原因。
- 通用状态、字段和错误使用中文；算法正式名可保留英文并提供中文含义。
- 不修改迭代一、迭代二的算法和清洗逻辑。

---

### Task 1: 图谱产物查询模型

**Files:**
- Modify: `backend/app/graph/service.py`
- Modify: `backend/app/graph/routes.py`
- Test: `tests/test_iteration3.py`

**Interfaces:** 新增 `GraphService.search_nodes(run_id, query, limit)`、`node_detail(run_id, node_id)`、`subgraph(run_id, node_id=None, depth=1, limit=40)`。它们读取已验证的 `users.jsonl`、`movies.jsonl`、`genres.jsonl`、评分/类型边和报告。

- [ ] **Step 1: 写失败测试**

```python
def test_graph_query_endpoints_return_real_nodes_edges_and_rating_source(self):
    rows = client.get(f"/api/graph/runs/{run_id}/nodes", params={"q": "Toy"}).json()
    movie = next(row for row in rows if row["entity"] == "Movie")
    detail = client.get(f"/api/graph/runs/{run_id}/nodes/{movie['id']}").json()
    self.assertEqual(detail["node"]["id"], movie["id"])
    self.assertIn("source", detail["node"])
    graph = client.get(f"/api/graph/runs/{run_id}/subgraph", params={"node_id": movie["id"]}).json()
    self.assertTrue(graph["nodes"])
    self.assertTrue(all(edge["source"] and edge["target"] for edge in graph["edges"]))
```

- [ ] **Step 2: 运行测试确认失败**

Run: `./.venv/Scripts/python.exe -m unittest tests.test_iteration3.GraphQueryTests.test_graph_query_endpoints_return_real_nodes_edges_and_rating_source -v`

Expected: FAIL，缺少节点查询路由。

- [ ] **Step 3: 实现最小查询读取与路由**

```python
@router.get("/runs/{run_id}/nodes")
def nodes(run_id: str, q: str = "", limit: int = 20):
    return invoke(service.search_nodes, run_id, q, limit)

@router.get("/runs/{run_id}/subgraph")
def subgraph(run_id: str, node_id: str | None = None, depth: int = 1, limit: int = 40):
    return invoke(service.subgraph, run_id, node_id, depth, limit)
```

使用 `user:1`、`movie:1`、`genre:Action` 作为稳定 ID。详情和边保留 `rating`、`timestamp`、`source`、`cutoff`、`provenance`。

- [ ] **Step 4: 运行测试确认通过**

Run: `./.venv/Scripts/python.exe -m unittest tests.test_iteration3.GraphQueryTests -v`

Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add backend/app/graph/service.py backend/app/graph/routes.py tests/test_iteration3.py
git commit -m "feat: expose verified graph subgraphs"
```

### Task 2: 任务证据、比较和下载

**Files:**
- Modify: `backend/app/graph/algorithms.py`
- Modify: `backend/app/graph/service.py`
- Modify: `backend/app/graph/storage.py`
- Modify: `backend/app/graph/routes.py`
- Test: `tests/test_iteration3.py`

**Interfaces:** 推荐项新增 `evidence_path`；问答新增 `comparison` 与中文 `status_label`；新增 `GET /runs/{run_id}/downloads/{name}`。

- [ ] **Step 1: 写失败测试**

```python
def test_question_records_completed_call_and_returns_two_algorithms_with_evidence(self):
    answer = client.post(f"/api/graph/runs/{run_id}/questions", json={"question": "为用户 1 推荐电影", "limit": 3}).json()
    self.assertEqual(len(answer["results"]), 2)
    self.assertIn("comparison", answer)
    self.assertTrue(answer["results"][0]["results"][0]["evidence_path"])
    self.assertEqual(client.get(f"/api/graph/runs/{run_id}/calls").json()[0]["status"], "SUCCEEDED")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `./.venv/Scripts/python.exe -m unittest tests.test_iteration3.GraphResultTests -v`

Expected: FAIL，响应没有证据/比较字段。

- [ ] **Step 3: 实现真实证据、调用记录和下载**

算法层基于实际 `seen`、电影类型和投影边生成内容推荐与协同过滤路径。服务层为社区与链接结果添加参数、耗时、规模和中文指标说明，写入当前运行目录 `latest-result.json`，并仅下载 `report.json`、`latest-result.json` 和受校验产物 ZIP。调用日志从 `RUNNING` 更新至 `SUCCEEDED` 或 `FAILED`。

- [ ] **Step 4: 运行测试确认通过**

Run: `./.venv/Scripts/python.exe -m unittest tests.test_iteration3.GraphResultTests -v`

Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add backend/app/graph/algorithms.py backend/app/graph/service.py backend/app/graph/storage.py backend/app/graph/routes.py tests/test_iteration3.py
git commit -m "feat: add graph result evidence and downloads"
```

### Task 3: 中文显示模型与 SVG 数据转换

**Files:**
- Create: `frontend/src/graphView.ts`
- Create: `frontend/src/graphView.test.ts`
- Modify: `frontend/package.json`

**Interfaces:** 导出 `statusText`、`entityStyle`、`toSvgLayout`、`algorithmLabel`、`metricLabel`；只转换接口返回的真实节点，不生成节点。

- [ ] **Step 1: 写失败测试**

```ts
import { statusText, toSvgLayout } from "./graphView";
test("maps status and positions real nodes", () => {
  expect(statusText("SUCCEEDED")).toBe("已完成");
  expect(toSvgLayout([{ id: "movie:1", entity: "Movie", label: "A" }], [])).toHaveLength(1);
});
```

- [ ] **Step 2: 运行测试确认失败**

Run: `npm --prefix frontend test -- --run`

Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现纯函数**

```ts
export const statusText = (s: string) => ({ QUEUED: "等待中", RUNNING: "运行中", SUCCEEDED: "已完成", FAILED: "失败" }[s] ?? s);
export const entityStyle = (e: string) => ({ User: { fill: "#24c4c8" }, Movie: { fill: "#5b8cff" }, Genre: { fill: "#f3a93b" } }[e] ?? { fill: "#94a3b8" });
```

配置 Vite 可执行的单元测试命令；`toSvgLayout` 按实体分栏、按索引定位真实节点。

- [ ] **Step 4: 运行测试确认通过**

Run: `npm --prefix frontend test -- --run`

Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add frontend/package.json frontend/src/graphView.ts frontend/src/graphView.test.ts
git commit -m "test: cover graph view transformations"
```

### Task 4: 构建选择与交互式真实 SVG

**Files:**
- Modify: `frontend/src/GraphPanel.tsx`
- Modify: `frontend/src/styles.css`
- Test: `frontend/src/graphView.test.ts`

**Interfaces:** 消费 Task 1 查询接口和 Task 3 显示函数，产生选择迭代二运行的构建表单、搜索、SVG 子图和节点详情。

- [ ] **Step 1: 写失败测试**

```ts
test("uses different colors for entity types", () => {
  expect(entityStyle("User").fill).not.toBe(entityStyle("Movie").fill);
  expect(entityStyle("Genre").fill).not.toBe(entityStyle("Movie").fill);
});
```

- [ ] **Step 2: 运行测试确认失败**

Run: `npm --prefix frontend test -- --run`

Expected: FAIL，实体样式映射尚未实现。

- [ ] **Step 3: 实现选择、搜索、SVG 和详情**

```tsx
<select value={analysisRunId} onChange={e => setAnalysisRunId(e.target.value)}>
  {analyses.map(row => <option key={row.run_id} value={row.run_id}>{row.run_id.slice(0, 8)} · {row.request.clean_version}</option>)}
</select>
<svg aria-label="真实知识图谱代表性子图">{/* 仅渲染 /subgraph 返回的 nodes 和 edges */}</svg>
```

按所选分析运行的 `clean_version` 过滤源；没有兼容源时禁用构建。点击节点获取真实属性、评分、时间、出处和版本。

- [ ] **Step 4: 运行测试与生产构建**

Run: `npm --prefix frontend test -- --run; npm --prefix frontend run build`

Expected: 两个命令退出码均为 0。

- [ ] **Step 5: 提交**

```bash
git add frontend/src/GraphPanel.tsx frontend/src/styles.css frontend/src/graphView.ts frontend/src/graphView.test.ts
git commit -m "feat: visualize verified knowledge graph"
```

### Task 5: 三任务中文结构化结果与下载

**Files:**
- Modify: `frontend/src/GraphPanel.tsx`
- Modify: `frontend/src/styles.css`
- Modify: `README.md`
- Modify: `backend/app/graph/service.py`
- Test: `tests/test_iteration3.py`

**Interfaces:** 消费 Task 2 的结果、调用日志和下载接口，展示推荐/社区/链接的并列算法表格、比较卡和下载入口。

- [ ] **Step 1: 写失败测试**

```python
def test_incomplete_graph_blocks_question_with_chinese_reason(self):
    response = client.post("/api/graph/runs/missing/questions", json={"question": "推荐"})
    self.assertIn(response.status_code, (404, 409))
    self.assertIn("reason", response.json()["detail"])
```

- [ ] **Step 2: 运行测试确认失败**

Run: `./.venv/Scripts/python.exe -m unittest tests.test_iteration3.GraphResultTests.test_incomplete_graph_blocks_question_with_chinese_reason -v`

Expected: FAIL，原因尚未中文化。

- [ ] **Step 3: 实现可读的三任务结果**

推荐区并列渲染两张表（排名、电影、分数、指标、图谱路径）；社区区并列呈现 `modularity_greedy` 与 `label_propagation` 的社区、代表电影和统计；链接区并列呈现 `pagerank` 与 `personalized_pagerank` 的排名、参数、分数和中文指标含义。删去原始 `pre` JSON。添加真实 `latest-result.json` 下载和报告/关系来源/训练截止时间。调用历史显示中文状态、版本与失败原因。

- [ ] **Step 4: 运行全量验证**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest discover -s tests -v; npm --prefix frontend test -- --run; npm --prefix frontend run build`

Expected: 所有命令退出码为 0。

- [ ] **Step 5: 提交**

```bash
git add frontend/src/GraphPanel.tsx frontend/src/styles.css README.md backend/app/graph/service.py backend/app/graph/routes.py tests/test_iteration3.py
git commit -m "feat: present graph agent results in Chinese"
```

## Review checklist

- Task 1 逐项覆盖真实节点检索、属性、评分、来源和有界代表性子图。
- Task 2 覆盖推荐证据、双算法比较、调用状态与 JSON/图谱下载。
- Task 3–5 覆盖中文化、迭代二运行选择、不同颜色实体、点击详情和三个任务的可读双算法展示。
- 接口名称在任务间一致；无未定项、待办标记或样例数据来源。

