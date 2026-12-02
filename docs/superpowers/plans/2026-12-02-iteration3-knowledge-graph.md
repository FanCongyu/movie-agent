# Iteration Three Knowledge Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a versioned training-period MovieLens knowledge graph and expose two recommendation, two community-mining, and two link-analysis tools in a third application workspace.

**Architecture:** Add a focused `backend/app/graph` package that validates iteration-one and iteration-two inputs, builds an auditable graph/projection artifact, and serves all six tools from one verified graph version. Add `GraphPanel.tsx` as a third application workspace; it renders only registered backend output and blocks tool calls until a graph build succeeds.

**Tech Stack:** Python 3.13, FastAPI, Pydantic v2, SQLite, NumPy, SciPy sparse matrices, scikit-learn, React 19, TypeScript, Vite.

## Global Constraints

- Preserve the iteration-one and iteration-two UI, routes, artifacts, and tests.
- Graph facts and task projections use ratings with `Timestamp <= T1` only; validation/test ratings never become graph or recommendation edges.
- A graph run accepts only registered iteration-one data plus a successful iteration-two run with an identical `clean_version`.
- Persist source/version/cutoff provenance for every graph entity, edge, and derived tool output.
- Use only existing NumPy/SciPy/scikit-learn dependencies; do not add a graph database or a new Python package.
- Every tool must validate its graph manifest and return explicit statuses for unavailable graph, unknown IDs, insufficient candidates, empty projection, and version mismatch.
- Do not report network score as movie quality or user preference.

---

### Task 1: Iteration-three schemas, persistence, and source validation

**Files:**
- Create: `backend/app/graph/__init__.py`
- Create: `backend/app/graph/schemas.py`
- Create: `backend/app/graph/storage.py`
- Create: `backend/app/graph/data.py`
- Create: `tests/test_iteration3.py`

**Interfaces:**
- Consumes: `app.analysis.data.Dataset`, `load_dataset`; `app.analysis.service.AnalysisService`; iteration-one manifest/report files.
- Produces: `GraphCreate`, `RecommendRequest`, `CommunityRequest`, `LinkRequest`, `GraphAgentRequest`; `GraphStore`; `GraphError`; `load_graph_inputs()`.

- [ ] **Step 1: Write failing schema and validation tests**

```python
def test_graph_request_rejects_unknown_algorithm_and_bad_limits(self):
    from app.graph.schemas import RecommendRequest
    with self.assertRaises(ValueError):
        RecommendRequest(user_id=1, algorithm="made_up")
    with self.assertRaises(ValueError):
        RecommendRequest(user_id=1, limit=0)

def test_graph_inputs_require_matching_successful_analysis_run(self):
    with self.assertRaises(AnalysisError) as caught:
        load_graph_inputs(settings, governance_store, analysis_service, "packaged-iteration1", "wrong-run")
    self.assertEqual(caught.exception.status, "VERSION_MISMATCH")
```

- [ ] **Step 2: Run the focused tests and verify failure**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest tests.test_iteration3 -v`

Expected: import failure for `app.graph`.

- [ ] **Step 3: Implement strict request and run models**

```python
RecommendationAlgorithm = Literal["content_genre", "item_item_cf"]
CommunityAlgorithm = Literal["modularity_greedy", "label_propagation"]
LinkAlgorithm = Literal["pagerank", "personalized_pagerank"]

class GraphCreate(StrictModel):
    source_id: str = "packaged-iteration1"
    analysis_run_id: str
    min_co_ratings: int = Field(3, ge=1, le=100)
    min_user_history: int = Field(3, ge=1, le=100)

class RecommendRequest(StrictModel):
    user_id: int = Field(gt=0)
    limit: int = Field(10, ge=1, le=50)
    algorithm: RecommendationAlgorithm | None = None
    exclude_movie_ids: list[int] = Field(default_factory=list, max_length=500)
```

Implement equivalent strict `CommunityRequest`, `LinkRequest`, and `GraphAgentRequest` models. Implement `GraphStore` with `graph_runs` and `tool_calls` tables, mirroring `AnalysisStore` lifecycle fields (`QUEUED`, `RUNNING`, `SUCCEEDED`, `FAILED`) and turning interrupted work into `FAILED` at startup. Implement `load_graph_inputs()` to resolve the registered source, load it through `load_dataset`, obtain the analysis report through `AnalysisService.report`, reject any unequal `clean_version`, and return the `Dataset`, analysis report, and verified analysis directory.

- [ ] **Step 4: Run focused tests and verify success**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest tests.test_iteration3 -v`

Expected: schema validation and source/version rejection tests pass.

- [ ] **Step 5: Commit the independently testable foundation**

```powershell
git add backend/app/graph tests/test_iteration3.py
git commit -m "feat: add iteration three graph contracts"
```

### Task 2: Build and verify versioned graph artifacts

**Files:**
- Create: `backend/app/graph/build.py`
- Modify: `backend/app/graph/data.py`
- Modify: `tests/test_iteration3.py`

**Interfaces:**
- Consumes: `Dataset`, verified iteration-two `report.json`, `profiles.jsonl`, `memberships.jsonl`, `GraphCreate`.
- Produces: `build_graph(inputs, request, output, update) -> dict`; JSONL entity/edge files; `movie_projection.npz`; `report.json`; `manifest.json`.

- [ ] **Step 1: Write failing graph-build tests**

```python
def test_graph_build_uses_training_ratings_only_and_records_provenance(self):
    report = build_graph(inputs, GraphCreate(analysis_run_id=run_id), output, lambda **_: None)
    rated_edges = [json.loads(line) for line in (output / "edges-rated.jsonl").read_text().splitlines()]
    self.assertTrue(all(edge["timestamp"] <= report["versions"]["t1"] for edge in rated_edges))
    self.assertEqual(report["versions"]["clean_version"], analysis_report["versions"]["clean_version"])
    self.assertGreater(report["counts"]["entities"]["Movie"], 0)

def test_manifest_tampering_is_rejected_before_tool_loading(self):
    (output / "movies.jsonl").write_text("tampered", encoding="utf-8")
    with self.assertRaises(GraphError) as caught:
        verified_graph_file(output, "movies.jsonl")
    self.assertEqual(caught.exception.status, "VERSION_MISMATCH")
```

- [ ] **Step 2: Run the new tests and verify failure**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest tests.test_iteration3.GraphBuildTests -v`

Expected: `build_graph` and `verified_graph_file` are unavailable.

- [ ] **Step 3: Implement graph construction and manifests**

```python
train = data.ratings[data.ratings[:, 3] <= data.t1]
entities = {
    "User": [{"id": int(uid), "source": "iteration1", "cutoff": data.t1} for uid in sorted(data.users)],
    "Movie": [{"id": int(mid), "title": row["Title"], "source": "iteration1", "cutoff": data.t1} for mid, row in sorted(data.movies.items())],
    "Genre": [{"id": genre, "source": "iteration1", "cutoff": data.t1} for genre in sorted(genres)],
}
rated = [{"source": int(uid), "target": int(mid), "rating": int(rating), "timestamp": int(ts), "source_type": "User", "target_type": "Movie", "relation": "RATED", "provenance": "iteration1-train"} for uid, mid, rating, ts in train]
```

Write `users.jsonl`, `movies.jsonl`, `genres.jsonl`, `edges-rated.jsonl`, `edges-has-genre.jsonl`, and iteration-two derived membership/profile relations with `analysis_version`. Build a symmetric movie-to-movie sparse projection from positive co-rated movie pairs, retaining pairs meeting `min_co_ratings`; write it via `scipy.sparse.save_npz`. Report entity/edge counts, coverage, validation checks, source/analysis versions, algorithm configuration, and anomalies. Hash all evidence files in `manifest.json`, derive `graph_version` from inputs/config/code hashes, and provide `verified_graph_file()` to compare hashes before reading.

- [ ] **Step 4: Run graph build tests and verify success**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest tests.test_iteration3.GraphBuildTests -v`

Expected: all graph edges are at/before T1 and a changed evidence file raises `VERSION_MISMATCH`.

- [ ] **Step 5: Commit graph generation**

```powershell
git add backend/app/graph/build.py backend/app/graph/data.py tests/test_iteration3.py
git commit -m "feat: build versioned movie knowledge graph"
```

### Task 3: Implement six graph algorithms with evidence-bearing results

**Files:**
- Create: `backend/app/graph/algorithms.py`
- Modify: `tests/test_iteration3.py`

**Interfaces:**
- Consumes: verified graph report, movie projection CSR matrix, movies, ratings, profiles, `RecommendRequest`, `CommunityRequest`, `LinkRequest`.
- Produces: `recommend_content`, `recommend_item_cf`, `communities_modularity`, `communities_label_propagation`, `rank_pagerank`, `rank_personalized_pagerank`; each returns `{"algorithm", "params", "metrics", "results"}`.

- [ ] **Step 1: Write failing independent-algorithm tests**

```python
def test_each_recommendation_algorithm_excludes_seen_movies_and_has_evidence(self):
    for fn in (recommend_content, recommend_item_cf):
        result = fn(graph, RecommendRequest(user_id=1, limit=4, algorithm=fn.algorithm))
        self.assertEqual(result["algorithm"], fn.algorithm)
        self.assertTrue(result["results"])
        self.assertTrue(all("evidence" in row for row in result["results"]))
        self.assertTrue(all(row["movie_id"] not in graph.seen_movies[1] for row in result["results"]))

def test_community_and_link_algorithms_use_one_projection_version(self):
    for fn in (communities_modularity, communities_label_propagation, rank_pagerank, rank_personalized_pagerank):
        result = fn(graph, request_for(fn))
        self.assertEqual(result["graph_version"], graph.graph_version)
        self.assertTrue(result["results"])
```

- [ ] **Step 2: Run the algorithm tests and verify failure**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest tests.test_iteration3.GraphAlgorithmTests -v`

Expected: import failure for `app.graph.algorithms`.

- [ ] **Step 3: Implement recommendation algorithms**

```python
def recommend_content(graph, request):
    profile = graph.user_genre_profile(request.user_id)
    candidates = graph.unseen_movies(request.user_id, request.exclude_movie_ids)
    scores = [(mid, float(np.dot(profile, graph.movie_genre_vector(mid)))) for mid in candidates]
    return ranked_rows("content_genre", scores, graph, request.limit, evidence="shared genre profile")

def recommend_item_cf(graph, request):
    seen = graph.seen_movies[request.user_id]
    scores = graph.projection[list(seen)].sum(axis=0).A1
    scores[list(seen)] = -np.inf
    return ranked_rows("item_item_cf", enumerate(scores), graph, request.limit, evidence="co-rated neighbour weights")
```

Reject an unknown user, user history below graph configuration, or candidate count below `limit` with explicit `GraphError` statuses. Include source movie/genre facts in every recommendation evidence record. Use only ratings already present in the graph.

- [ ] **Step 4: Implement community and link algorithms**

```python
def rank_pagerank(matrix, damping=0.85, tolerance=1e-10, max_iter=200):
    transition = row_normalize(matrix)
    score = np.full(matrix.shape[0], 1 / matrix.shape[0])
    for _ in range(max_iter):
        next_score = (1 - damping) / len(score) + damping * transition.T.dot(score)
        if np.abs(next_score - score).sum() < tolerance:
            return next_score
        score = next_score
    raise GraphError("PageRank did not converge", "EXECUTION_FAILED")
```

Implement deterministic greedy modularity over weighted projection adjacency and deterministic synchronous label propagation with fixed node order/tie-break. Each community result reports assignments, representative highest-degree movies, community size, internal edge weight, modularity/label convergence, and a representative edge list. Implement personalized PageRank by seeding either the requested user's rated movies or a requested genre; return seed evidence and reject absent/empty seed sets. Record run time, iterations/convergence, projection node/edge counts, and warning text that scores are structural importance rather than movie quality.

- [ ] **Step 5: Run algorithm tests and verify success**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest tests.test_iteration3.GraphAlgorithmTests -v`

Expected: two recommendation, two community, and two link functions return graph-versioned, evidence-bearing results.

- [ ] **Step 6: Commit the six tools**

```powershell
git add backend/app/graph/algorithms.py tests/test_iteration3.py
git commit -m "feat: add graph recommendation mining and ranking tools"
```

### Task 4: Expose graph lifecycle, direct tools, and conservative Agent routing

**Files:**
- Create: `backend/app/graph/service.py`
- Create: `backend/app/graph/routes.py`
- Modify: `backend/app/main.py`
- Modify: `tests/test_iteration3.py`

**Interfaces:**
- Consumes: `GraphStore`, `build_graph`, verified graph artifacts, algorithm functions.
- Produces: `/api/graph/runs`, `/api/graph/runs/{id}/tools/{tool}`, `/api/graph/runs/{id}/questions`, report, calls, and evidence download endpoints.

- [ ] **Step 1: Write failing API and natural-language tests**

```python
def test_six_direct_tools_and_default_question_comparisons(self):
    for tool in GRAPH_TOOLS:
        response = self.client.post(f"{self.base}/tools/{tool}", json=payload_for(tool))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["results"][0]["algorithm"], GRAPH_TOOLS[tool])
    response = self.client.post(f"{self.base}/questions", json={"question": "给用户 1 推荐 3 部电影"})
    self.assertEqual(set(response.json()["tools_called"]), {"recommend_content_genre", "recommend_item_item_cf"})

def test_queries_before_successful_graph_are_blocked(self):
    response = self.client.post("/api/graph/runs/not-ready/tools/recommend_content_genre", json={"user_id": 1})
    self.assertIn(response.status_code, (404, 409))
```

- [ ] **Step 2: Run API tests and verify failure**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest tests.test_iteration3.GraphApiTests -v`

Expected: `/api/graph` routes return 404.

- [ ] **Step 3: Implement service and router**

```python
GRAPH_TOOLS = {
    "recommend_content_genre": "content_genre",
    "recommend_item_item_cf": "item_item_cf",
    "mine_communities_modularity": "modularity_greedy",
    "mine_communities_label_propagation": "label_propagation",
    "rank_movies_pagerank": "pagerank",
    "rank_movies_personalized_pagerank": "personalized_pagerank",
}

@router.post("/runs/{run_id}/tools/{tool}")
def call(run_id: str, tool: str, payload: dict = Body(default={})):
    return invoke(service.call_tool, run_id, tool, payload)
```

`GraphService.create()` enqueues graph construction in a single-worker executor. `directory()` verifies status, containment and manifest before every load. `call_tool()` validates exact algorithm-to-tool matching and dispatches to the corresponding Pydantic request. `ask()` identifies recommendation/community/link intent, extracts IDs/limit/algorithm aliases, calls both methods by default, and returns `UNSUPPORTED_REQUEST` or `NEEDS_INPUT` without inventing output. Register the router in `main.py` after iteration-two routes and expose `GET /api/graph/tools`.

- [ ] **Step 4: Run API tests and full backend suite**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest discover -s tests -v`

Expected: iteration-one, iteration-two, and iteration-three suites pass.

- [ ] **Step 5: Commit the API integration**

```powershell
git add backend/app/graph backend/app/main.py tests/test_iteration3.py
git commit -m "feat: expose iteration three graph agent API"
```

### Task 5: Add the third workspace and evidence-first graph UI

**Files:**
- Create: `frontend/src/GraphPanel.tsx`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/styles.css`

**Interfaces:**
- Consumes: `/api/graph/sources`, `/api/graph/runs`, graph report, question, tool, file and download endpoints.
- Produces: a third tab named `graph`, graph-build controls, query form, graph status summary, result comparison cards and SVG evidence view.

- [ ] **Step 1: Add a failing TypeScript contract check**

```ts
type GraphRun = { run_id: string; status: string; phase: string; progress: number; request: { source_id: string; analysis_run_id: string } };
type GraphReport = { graph_version: string; versions: Record<string, string | number>; counts: { entities: Record<string, number>; relations: Record<string, number> }; validation: Record<string, boolean> };
type ToolAnswer = { status: string; answer?: string; tools_called: string[]; results: Array<{ algorithm: string; graph_version: string; results: unknown[] }> };
```

Add the types at the start of `GraphPanel.tsx` and render `GraphPanel` from an `App.tsx` branch so `npm --prefix frontend run build` fails until the component exists.

- [ ] **Step 2: Run the frontend build and verify failure**

Run: `npm --prefix frontend run build`

Expected: module-not-found error for `./GraphPanel`.

- [ ] **Step 3: Implement the workspace and API state machine**

```tsx
{workspace === "analysis" ? <AnalysisPanel /> : workspace === "graph" ? <GraphPanel /> : <main>{/* existing governance workspace */}</main>}

<button className={workspace === "graph" ? "active" : ""} onClick={() => setWorkspace("graph")}>迭代三 · 知识图谱</button>
```

`GraphPanel` must: load registered iteration-one sources, successful iteration-two runs and graph-run history; submit a build with selected source/run IDs; poll incomplete runs; show entity/relation coverage, graph version, T1/T2, validation status, and only API-provided counts; disable the question/tool controls until the selected graph run succeeds; submit natural-language questions plus user/movie/genre/limit/algorithm filters; render ranked recommendation/link tables, community summaries and representative SVG artifact links; and render backend error/status strings without replacing them with sample values.

Add scoped CSS for graph KPI cards, a compact graph status matrix, algorithm-comparison result cards, rank tables, and responsive one-column layout below 900px. Reuse existing dark palette variables and existing `data-card`, `query-result`, `table-wrap`, `primary`, and error styles rather than duplicating the app shell.

- [ ] **Step 4: Run the frontend build and verify success**

Run: `npm --prefix frontend run build`

Expected: TypeScript and Vite production build complete without errors.

- [ ] **Step 5: Commit UI integration**

```powershell
git add frontend/src/GraphPanel.tsx frontend/src/App.tsx frontend/src/styles.css
git commit -m "feat: add iteration three knowledge graph workspace"
```

### Task 6: Write verifier, user-facing documentation, and final regression evidence

**Files:**
- Create: `scripts/verify_graph.py`
- Create: `docs/iteration3.md`
- Create: `docs/iteration3-api.md`
- Modify: `README.md`
- Modify: `tests/test_iteration3.py`

**Interfaces:**
- Consumes: a successful graph run directory (`report.json`, `manifest.json`, JSONL evidence, projection) and public API endpoints.
- Produces: deterministic verification JSON/Markdown summary and documented API examples.

- [ ] **Step 1: Write failing verifier coverage test**

```python
def test_verifier_rejects_edge_after_training_cutoff(self):
    report = build_completed_graph_fixture()
    append_invalid_rating_edge(report.directory, timestamp=report.versions["t1"] + 1)
    self.assertNotEqual(verify_graph(report.directory), [])
```

- [ ] **Step 2: Run the verifier test and verify failure**

Run: `./.venv/Scripts/python.exe -X utf8 -m unittest tests.test_iteration3.GraphVerifierTests -v`

Expected: import failure for `scripts.verify_graph`.

- [ ] **Step 3: Implement verifier and documentation**

```python
def verify_graph(directory: Path) -> list[str]:
    report = read_json(directory / "report.json")
    errors = []
    errors.extend(check_manifest_hashes(directory, read_json(directory / "manifest.json")))
    errors.extend(check_training_cutoff(directory / "edges-rated.jsonl", report["versions"]["t1"]))
    errors.extend(check_projection_shape(directory / "movie_projection.npz", report["counts"]["entities"]["Movie"]))
    return errors
```

Document build prerequisites, all route schemas, six exact tool names, default dual-algorithm behavior, provenance constraints, score limitations, and reproducible test/build commands. Update README navigation and local-run instructions for the third workspace without removing existing iteration-two content.

- [ ] **Step 4: Run all verification commands**

Run:

```powershell
./.venv/Scripts/python.exe -X utf8 -m unittest discover -s tests -v
./.venv/Scripts/python.exe -X utf8 scripts/verify_graph.py --help
npm --prefix frontend run build
git diff --check
```

Expected: all backend tests pass, verifier help exits 0, frontend build completes, and Git reports no whitespace errors.

- [ ] **Step 5: Commit documentation and final verification assets**

```powershell
git add scripts/verify_graph.py docs/iteration3.md docs/iteration3-api.md README.md tests/test_iteration3.py
git commit -m "docs: document iteration three graph agent"
```
