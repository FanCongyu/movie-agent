import { FormEvent, useCallback, useEffect, useState } from "react";

type Run = { run_id: string; status: string; phase: string; progress: number; created_at: string; error?: string; error_code?: string; request: { config: Record<string, unknown> } };
type Source = { source_id: string; status: string; clean_version?: string; reason?: string };
type Metrics = { f1?: number | null; roc_auc?: number | null; precision?: number; recall?: number; samples?: number; confusion_matrix?: number[][]; unavailable_reason?: string; silhouette?: number | null; clusters?: number; noise_rate?: number; davies_bouldin?: number | null; calinski_harabasz?: number | null };
type Group = { cluster_id: number; noise: boolean; users: number; summary: string; mean_history_count: number; representative_movies: { movie_id: number; title: string; training_ratings: number }[] };
type Classifier = { algorithm: string; model_version: string; params: Record<string, unknown>; threshold: number; validation: Metrics; test: Metrics; train: Metrics; test_groups: Record<string, Metrics>; fit_and_select_seconds: number; model_bytes: number; top_features: { feature: string; value: number }[] };
type Cluster = { algorithm: string; model_version: string; metrics: Metrics; params: Record<string, unknown>; groups: Group[]; fit_seconds: number; result_url?: string; memberships?: { user_id: number; cluster_id: number; noise: boolean }[] };
type Point = { user_id: number; x: number; y: number; cluster_id: number; noise: boolean; components: number[] };
type Reduction = { algorithm: string; model_version: string; dimensions: number; original_dimensions: number; explained_variance_ratio: number; requested_retention?: number; retention_met?: boolean; projection_2d_variance_ratio: number; reconstruction_mse: number; chart_file: string; coordinate_file: string; comparison: { algorithm: string; original: Metrics; reduced: Metrics; adjusted_rand_including_noise: number; original_fit_seconds: number; reduced_fit_seconds: number }; resources: { fit_transform_seconds: number; input_bytes: number; output_bytes: number; model_bytes: number; byte_ratio: number; note: string }; coordinates?: Point[] };
type Report = { analysis_version: string; versions: Record<string, string | number>; time_split: { t1: number; t2: number; t1_utc: string; t2_utc: string; counts: Record<string, number> }; classification: Record<string, Classifier>; clustering: Record<string, Cluster>; reduction: Record<string, Reduction>; profiles: { total_users: number; eligible_users: number; insufficient_history_users: number; dimensions: number }; limitations: string[]; execution: { total_seconds: number }; baselines: Record<string, Metrics>; population: Record<string, { events: number; positive: number; negative: number }> };
type Prediction = { algorithm: string; probability: number; label: number; threshold_used: number; model_version: string; params: Record<string, unknown>; evaluation_at_saved_threshold: Metrics };
type Answer = { status: string; kind?: string; answer?: string; tools_called?: string[]; results?: (Prediction | Cluster | Reduction)[]; warnings?: string[]; unavailable?: { user_id: number; status: string }[]; user_id?: number; movie_id?: number; as_of?: number; snapshot_cutoff?: number; user_cold_start?: boolean; movie_cold_start?: boolean; history_evidence?: Record<string, unknown>; evidence?: unknown; population?: string };

const names: Record<string, string> = { logistic_regression: "逻辑回归", decision_tree: "决策树", kmeans: "K-Means", dbscan: "DBSCAN", pca: "PCA", truncated_svd: "截断 SVD" };
const phases: Record<string, string> = { QUEUED: "排队中", VALIDATING: "核验迭代一输入", FEATURES: "构造时间特征", TRAIN_LOGISTIC_REGRESSION: "训练与选择逻辑回归", TRAIN_DECISION_TREE: "训练与选择决策树", FINAL_TEST: "锁定参数后最终测试", PROFILES: "构建训练期用户画像", CLUSTER_KMEANS: "K-Means 用户分群", CLUSTER_DBSCAN: "DBSCAN 密度分群", REDUCE_PCA: "PCA 降维与聚类对照", REDUCE_TRUNCATED_SVD: "截断 SVD 降维与聚类对照", REPORTING: "登记报告与产物", SUCCEEDED: "已完成" };
const fmt = (n: number | null | undefined, digits = 4) => typeof n === "number" ? n.toFixed(digits) : "不适用";
const count = (n: number) => n.toLocaleString("zh-CN");
const bytes = (n: number) => n >= 1048576 ? `${(n / 1048576).toFixed(2)} MiB` : `${(n / 1024).toFixed(1)} KiB`;

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api/analysis${path}`, { ...init, headers: { "Content-Type": "application/json", ...init?.headers } });
  const value = await response.json();
  if (!response.ok) {
    const detail = value.detail;
    throw new Error(typeof detail === "string" ? detail : detail?.reason || JSON.stringify(detail));
  }
  return value;
}

function Quality({ value }: { value: Metrics }) {
  return <div className="metric-line"><span>Silhouette <b>{fmt(value.silhouette)}</b></span><span>CH <b>{fmt(value.calinski_harabasz, 1)}</b></span><span>DB <b>{fmt(value.davies_bouldin, 3)}</b></span><span>群数 <b>{value.clusters}</b></span><span>噪声 <b>{fmt((value.noise_rate || 0) * 100, 1)}%</b></span>{value.unavailable_reason && <p className="amber">{value.unavailable_reason}</p>}</div>;
}

function Scatter({ points }: { points: Point[] }) {
  if (!points.length) return <p className="muted">当前用户集合没有可用坐标。</p>;
  const xs = points.map(p => p.x), ys = points.map(p => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const palette = ["#36d4de", "#ffbd5c", "#7c9cff", "#ff7b8b", "#59dc9b", "#b793ed", "#e7db98"];
  return <figure className="scatter"><svg viewBox="0 0 760 430" role="img" aria-label="训练期用户画像二维投影，颜色表示降维后的聚类归属">
    <path d="M40 20V390H738" stroke="#8297aa" fill="none" />
    <text x="360" y="420" fill="#8297aa" fontSize="12">投影分量 1</text><text x="8" y="18" fill="#8297aa" fontSize="12">分量 2</text>
    {points.map(p => <circle key={p.user_id} cx={45 + (p.x - minX) / (maxX - minX || 1) * 680} cy={380 - (p.y - minY) / (maxY - minY || 1) * 350} r={2.5} fill={p.noise ? "#8297aa" : palette[p.cluster_id % palette.length]} opacity=".65"><title>用户 {p.user_id} · {p.noise ? "噪声" : `群 ${p.cluster_id}`} · ({p.x.toFixed(3)}, {p.y.toFixed(3)})</title></circle>)}
  </svg><figcaption>{count(points.length)} 位用户；悬停查看 ID 与群体；灰色表示噪声。二维展示与实际降维维数分别记录。</figcaption></figure>;
}

function AnswerView({ value }: { value: Answer }) {
  return <div className="query-result">
    <p><strong>{value.status}</strong> · {value.answer}</p>
    {!!value.tools_called?.length && <p className="muted">实际工具：{value.tools_called.join(" · ")}</p>}
    {value.kind === "classification" && <><p>用户 {value.user_id} / 电影 {value.movie_id} · 预测时点 {value.as_of} · 历史截止 {value.snapshot_cutoff}</p>
      <p>用户冷启动：{value.user_cold_start ? "是" : "否"} · 电影冷启动：{value.movie_cold_start ? "是" : "否"}</p>
      <div className="table-wrap"><table><thead><tr><th>算法</th><th>高分概率估计</th><th>预测类别</th><th>实际阈值</th><th>模型版本</th></tr></thead><tbody>{(value.results as Prediction[] || []).map(row => <tr key={row.algorithm}><td>{names[row.algorithm]}</td><td className="cyan">{fmt(row.probability)}</td><td>{row.label === 1 ? "高分（≥4）" : "非高分"}</td><td>{row.threshold_used}</td><td><code>{row.model_version}</code></td></tr>)}</tbody></table></div>
      <details><summary>历史依据与参数</summary><pre>{JSON.stringify({ history: value.history_evidence, models: value.results }, null, 2)}</pre></details></>}
    {value.kind === "clustering" && (value.results as Cluster[] || []).map(row => <article key={row.algorithm} className="analysis-subcard"><h3>{names[row.algorithm]}</h3><Quality value={row.metrics} /><p className="muted">{value.population}</p><p className="muted">实际参数 {JSON.stringify(row.params)} · <code>{row.model_version}</code>{row.result_url && <> · <a href={row.result_url}>下载本次参数分析</a></>}</p><div className="table-wrap membership-table"><table><thead><tr><th>用户</th><th>群体</th><th>噪声</th></tr></thead><tbody>{row.memberships?.map(member => <tr key={member.user_id}><td>{member.user_id}</td><td>{member.cluster_id}</td><td>{member.noise ? "是" : "否"}</td></tr>)}</tbody></table></div></article>)}
    {value.kind === "reduction" && (value.results as Reduction[] || []).map(row => <article key={row.algorithm} className="analysis-subcard"><h3>{names[row.algorithm]} · {row.original_dimensions} → {row.dimensions} 维</h3><p>解释方差 {fmt(row.explained_variance_ratio * 100, 2)}% · 二维投影解释方差 {fmt(row.projection_2d_variance_ratio * 100, 2)}%</p><Scatter points={row.coordinates || []} /></article>)}
    {value.warnings?.map(text => <p className="amber" key={text}>{text}</p>)}
    {!!value.unavailable?.length && <details><summary>未生成结果的用户（{value.unavailable.length}）</summary><p>{value.unavailable.slice(0, 20).map(row => `${row.user_id}: ${row.status}`).join("；")}</p>{value.unavailable.length > 20 && <p className="muted">这里展示前 20 位；完整历史不足名单可在画像文件中查看。</p>}</details>}
    {value.evidence !== undefined && <details><summary>登记证据</summary><pre>{JSON.stringify(value.evidence, null, 2)}</pre></details>}
  </div>;
}

export default function AnalysisPanel() {
  const [runs, setRuns] = useState<Run[]>([]), [run, setRun] = useState<Run | null>(null);
  const [sources, setSources] = useState<Source[]>([]), [source, setSource] = useState("packaged-iteration1");
  const [report, setReport] = useState<Report | null>(null), [error, setError] = useState("");
  const [busy, setBusy] = useState(false), [question, setQuestion] = useState("预测用户 1 对电影 1193 是否会给高分，比较两种分类算法");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [algorithm, setAlgorithm] = useState("");
  const [queryUsers, setQueryUsers] = useState(""), [refitSubset, setRefitSubset] = useState(false);
  const [k, setK] = useState(5), [eps, setEps] = useState(2), [minSamples, setMinSamples] = useState(10), [minHistory, setMinHistory] = useState(5);
  const [dimensionMode, setDimensionMode] = useState("retention"), [components, setComponents] = useState(2), [retention, setRetention] = useState(0.9), [comparison, setComparison] = useState("kmeans");
  const [sampleKind, setSampleKind] = useState("profiles"), [samples, setSamples] = useState<unknown[]>([]);
  const loadRuns = useCallback(async () => { const next = await api<Run[]>("/runs"); setRuns(next); return next; }, []);

  useEffect(() => {
    let active = true;
    void Promise.all([api<Source[]>("/sources"), api<Run[]>("/runs")]).then(([s, r]) => { if (active) { setSources(s); setRuns(r); setRun(r[0] || null); } }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, []);
  useEffect(() => {
    if (!run || ["SUCCEEDED", "FAILED"].includes(run.status)) return;
    let active = true;
    const timer = window.setInterval(() => { void api<Run>(`/runs/${run.run_id}`).then(next => { if (active) { setRun(next); if (["SUCCEEDED", "FAILED"].includes(next.status)) void loadRuns(); } }).catch(e => { if (active) setError(e.message); }); }, 1800);
    return () => { active = false; window.clearInterval(timer); };
  }, [run?.run_id, run?.status, loadRuns]);
  useEffect(() => {
    setReport(null); setAnswer(null); setSamples([]);
    if (run?.status !== "SUCCEEDED") return;
    let active = true;
    void api<Report>(`/runs/${run.run_id}/report`).then(value => { if (active) setReport(value); }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [run?.run_id, run?.status]);
  useEffect(() => {
    if (!report || !run) return;
    let active = true;
    void api<{ records: unknown[] }>(`/runs/${run.run_id}/samples?kind=${sampleKind}&limit=5`).then(value => { if (active) setSamples(value.records); }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [report, run?.run_id, sampleKind]);

  const train = async (event: FormEvent) => {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const created = await api<Run>("/runs", { method: "POST", body: JSON.stringify({ source_id: source, clean_version: sources.find(row => row.source_id === source)?.clean_version,
        config: { n_clusters: k, eps, min_samples: minSamples, min_history: minHistory, n_components: dimensionMode === "components" ? components : null, retention: dimensionMode === "retention" ? retention : null, comparison_clusterer: comparison } }) });
      setRun(created); setReport(null); setAnswer(null); await loadRuns();
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  const ask = async (event: FormEvent) => {
    event.preventDefault(); if (!run) return;
    setBusy(true); setError(""); setAnswer(null);
    try {
      const userIds = queryUsers.trim() ? queryUsers.split(/[,，、\s]+/).map(Number) : [];
      if (userIds.some(id => !Number.isInteger(id) || id <= 0)) throw new Error("用户集合须为逗号分隔的正整数 ID");
      setAnswer(await api<Answer>(`/runs/${run.run_id}/questions`, { method: "POST", body: JSON.stringify({ question, algorithm: algorithm || null, user_ids: userIds, refit_subset: refitSubset }) }));
    }
    catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  const showAllCoordinates = async () => {
    if (!run) return;
    setBusy(true); setError("");
    try { const value = await api<Answer>(`/runs/${run.run_id}/reductions`, { method: "POST", body: "{}" }); setAnswer({ ...value, answer: "全体训练期画像二维投影与降维聚类结果" }); }
    catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  const file = (name: string) => `/api/analysis/runs/${run?.run_id}/files/${name}`;

  return <main className="analysis-workspace">
    <section className="command-card"><div className="section-kicker">ITERATION 02 · CLASSIFY / CLUSTER / REDUCE</div><h1>从评分事件到偏好画像</h1><p className="muted">复用迭代一清洗版本与 T1/T2。训练不读取未来历史，Agent 只返回登记的真实结果。</p>
      <form onSubmit={train}><div className="analysis-controls">
        <label className="source-select">迭代一数据来源<select value={source} onChange={e => setSource(e.target.value)}>{sources.map(row => <option key={row.source_id} value={row.source_id} disabled={row.status !== "REGISTERED"}>{row.source_id} · {row.clean_version || row.reason}</option>)}</select></label>
        <label>K-Means 群数<input type="number" min="2" max="30" value={k} onChange={e => setK(Number(e.target.value))} required /></label>
        <label>DBSCAN eps<input type="number" min="0.01" max="20" step="0.01" value={eps} onChange={e => setEps(Number(e.target.value))} required /></label>
        <label>DBSCAN min_samples<input type="number" min="2" max="200" value={minSamples} onChange={e => setMinSamples(Number(e.target.value))} required /></label>
        <label>最低历史条数<input type="number" min="1" max="100" value={minHistory} onChange={e => setMinHistory(Number(e.target.value))} required /></label>
        <label>降维选维方式<select value={dimensionMode} onChange={e => setDimensionMode(e.target.value)}><option value="retention">信息保留阈值</option><option value="components">指定维数</option></select></label>
        {dimensionMode === "retention" ? <label>解释方差阈值<input type="number" min="0.01" max="1" step="0.01" value={retention} onChange={e => setRetention(Number(e.target.value))} required /></label> : <label>目标维数<input type="number" min="2" max="19" value={components} onChange={e => setComponents(Number(e.target.value))} required /></label>}
        <label>降维聚类对照<select value={comparison} onChange={e => setComparison(e.target.value)}><option value="kmeans">K-Means</option><option value="dbscan">DBSCAN</option></select></label>
      </div><div className="command-actions"><span>六个算法分别训练并登记；参数变更会创建新任务。</span><button className="primary" disabled={busy || !sources.some(s => s.source_id === source && s.status === "REGISTERED")}>运行六算法训练与对照 →</button></div></form>
    </section>
    {error && <div className="error-banner" role="alert">{error}</div>}
    <div className="workspace-grid"><aside className="history-panel"><div className="panel-title"><h2>分析任务</h2><button className="icon-button" aria-label="刷新分析任务" onClick={() => void loadRuns().catch(e => setError(e.message))}>↻</button></div><div className="history-list">
      {!runs.length && <p className="muted">尚无分析任务。提交后会显示各阶段进度。</p>}{runs.map(row => <button key={row.run_id} className={`history-item ${run?.run_id === row.run_id ? "active" : ""}`} onClick={() => { setRun(row); setError(""); }}><span className={`task-icon ${row.status.toLowerCase()}`}>{row.status === "SUCCEEDED" ? "✓" : row.status === "FAILED" ? "!" : "↗"}</span><span><strong>{row.status === "FAILED" ? "失败" : phases[row.phase] || row.phase}</strong><small>{new Date(row.created_at).toLocaleString("zh-CN")}</small><small>{row.run_id.slice(0, 8)}</small></span></button>)}</div></aside>
      <section className="result-space">
        {!run && <div className="empty-state"><h2>等待分析任务</h2><p>训练完成后可查询高分预测、用户群体、二维投影和六种算法的实验对照。</p></div>}
        {run && <article className="progress-card"><div className="panel-title"><div><div className="section-kicker">任务 {run.run_id.slice(0, 8)}</div><h2>{run.status === "FAILED" ? "分析失败" : phases[run.phase] || run.phase}</h2></div><span className="micro">{run.progress}% · {run.status}</span></div><div className="progress-track"><span style={{ width: `${run.progress}%` }} /></div>{run.status === "FAILED" && <div className="error-banner">失败环节：{phases[run.phase] || run.phase}<br />{run.error_code} · {run.error}</div>}</article>}
        {report && run && <>
          <section className="data-card"><div className="panel-title"><h2>版本与时间切分</h2><a className="download" href={`/api/analysis/runs/${run.run_id}/download`}>下载报告与图表 ↓</a></div>
            <dl className="versions"><div><dt>清洗版本</dt><dd><code>{report.versions.clean_version}</code></dd></div><div><dt>分析版本</dt><dd><code>{report.analysis_version}</code></dd></div><div><dt>T1 / T2（UTC）</dt><dd>{report.time_split.t1_utc}<br />{report.time_split.t2_utc}</dd></div></dl>
            <div className="metric-line">{Object.entries(report.population).map(([name, row]) => <span key={name}>{name} <b>{count(row.events)}</b> · 正类 {fmt(row.positive / row.events * 100, 2)}%</span>)}</div><p className="muted">总耗时 {fmt(report.execution.total_seconds, 1)} 秒；验证、测试与预测均冻结 T1 历史。此处使用单机训练，迭代一 Hadoop 证据随报告保留。</p>
          </section>
          <section className="data-card"><div className="panel-title"><h2>向分析 Agent 提问</h2><span className="micro">基于登记工具回答</span></div>
            <form onSubmit={ask}><textarea aria-label="分析问题" rows={2} value={question} onChange={e => setQuestion(e.target.value)} /><div className="query-actions"><select aria-label="指定算法" value={algorithm} onChange={e => setAlgorithm(e.target.value)}><option value="">自动识别；默认两算法对照</option>{Object.entries(names).map(([key, name]) => <option key={key} value={key}>{name}</option>)}</select><button className="primary" disabled={busy || !question.trim()}>查询实际结果</button></div><div className="query-subset"><input aria-label="待分析用户集合" placeholder="用户集合，如 1,2,3；留空时使用问题中的 ID 或全体" value={queryUsers} onChange={e => setQueryUsers(e.target.value)} /><label><input type="checkbox" checked={refitSubset} onChange={e => setRefitSubset(e.target.checked)} />在集合上重新拟合聚类/降维</label></div><p className="muted">可在问题中指定“群数=5”“eps=2”“压缩到 2 维”；重新计算的结果另存版本。</p></form>
            <div className="example-questions">{["用户 1 属于哪个偏好群？", "查看用户 1 的降维坐标", "比较分类指标与数据版本", "还有哪些问题无法验证？"].map(text => <button key={text} onClick={() => { setQuestion(text); setAlgorithm(""); }}>{text}</button>)}<button disabled={busy} onClick={() => void showAllCoordinates()}>查看全体二维图</button></div>
            {answer && <AnswerView value={answer} />}
          </section>
          <section className="data-card"><div className="panel-title"><h2>分类：锁定参数后的最终测试</h2><span className="micro">高分 = Rating ≥ 4</span></div><p className="muted">同一事件集合、六项语义特征。验证 ROC-AUC 选参数，验证 F1 选阈值；测试不调参、不重训。</p>
            <div className="table-wrap"><table><thead><tr><th>算法</th><th>阈值</th><th>验证 F1</th><th>验证 AUC</th><th>测试 F1</th><th>测试 AUC</th><th>训练秒</th></tr></thead><tbody>{Object.entries(report.classification).map(([key, row]) => <tr key={key}><td>{names[key]}</td><td>{row.threshold}</td><td>{fmt(row.validation.f1)}</td><td>{fmt(row.validation.roc_auc)}</td><td className="cyan">{fmt(row.test.f1)}</td><td className="cyan">{fmt(row.test.roc_auc)}</td><td>{fmt(row.fit_and_select_seconds, 1)}</td></tr>)}<tr><td>全预测正类基线</td><td>0.5</td><td>{fmt(report.baselines.validation_all_positive.f1)}</td><td>0.5000</td><td>{fmt(report.baselines.test_all_positive.f1)}</td><td>0.5000</td><td>—</td></tr></tbody></table></div>
            {Object.entries(report.classification).map(([key, row]) => <details key={key}><summary>{names[key]} · 参数、模型、混淆矩阵与冷启动分组</summary><p><code>{row.model_version}</code> · {bytes(row.model_bytes)}</p><pre>{JSON.stringify(row.params, null, 2)}</pre><p>测试 Precision {fmt(row.test.precision)} / Recall {fmt(row.test.recall)}；混淆矩阵 [[TN, FP], [FN, TP]]：{JSON.stringify(row.test.confusion_matrix)}</p><div className="table-wrap"><table><thead><tr><th>分组</th><th>事件数</th><th>F1</th><th>ROC-AUC</th><th>说明</th></tr></thead><tbody>{Object.entries(row.test_groups).map(([name, value]) => <tr key={name}><td>{name}</td><td>{value.samples}</td><td>{fmt(value.f1)}</td><td>{fmt(value.roc_auc)}</td><td>{value.unavailable_reason || "可评价"}</td></tr>)}</tbody></table></div><p className="muted">特征关联或重要度：{row.top_features.map(f => `${f.feature}=${fmt(f.value, 3)}`).join("；")}。不解释为因果。</p></details>)}
          </section>
          <section className="data-card"><div className="panel-title"><h2>训练期画像与用户聚类</h2><a href={file("profiles.jsonl")}>获取画像</a></div><p>{count(report.profiles.eligible_users)} 位历史充足用户 / {count(report.profiles.total_users)} 位用户；{count(report.profiles.insufficient_history_users)} 位历史不足；画像 {report.profiles.dimensions} 维。</p>
            {Object.entries(report.clustering).map(([key, row]) => <article className="analysis-subcard" key={key}><h3>{names[key]}</h3><Quality value={row.metrics} /><p className="muted"><code>{row.model_version}</code> · 参数 {JSON.stringify(row.params)} · 拟合 {fmt(row.fit_seconds, 2)} 秒</p>{row.groups.map(group => <details key={group.cluster_id}><summary>{group.noise ? "噪声集合" : `群 ${group.cluster_id}`} · {count(group.users)} 人 · {group.summary}</summary><p>平均训练评分 {fmt(group.mean_history_count, 1)} 条。代表内容按群内训练评分次数统计：</p><ul>{group.representative_movies.map(movie => <li key={movie.movie_id}>{movie.title} · {movie.training_ratings} 次</li>)}</ul></details>)}</article>)}
          </section>
          <section className="data-card"><div className="panel-title"><h2>降维与聚类对照</h2><button className="icon-button" onClick={() => void showAllCoordinates()} disabled={busy}>打开交互二维图 ↗</button></div>
            {Object.entries(report.reduction).map(([key, row]) => <article key={key} className="analysis-subcard"><h3>{names[key]} · {row.original_dimensions} → {row.dimensions} 维</h3><div className="metric-line"><span>解释方差 <b>{fmt(row.explained_variance_ratio * 100, 2)}%</b></span><span>重构 MSE <b>{fmt(row.reconstruction_mse)}</b></span><span>降维耗时 <b>{fmt(row.resources.fit_transform_seconds, 3)} 秒</b></span></div>
              {row.requested_retention && <p className={row.retention_met ? "muted" : "amber"}>保留阈值 {row.requested_retention}：{row.retention_met ? "已达到" : "未达到"}</p>}<div className="reduction-compare"><div><h4>原始画像 · {names[row.comparison.algorithm]}</h4><Quality value={row.comparison.original} /><p className="muted">拟合 {fmt(row.comparison.original_fit_seconds, 3)} 秒</p></div><div><h4>降维表示 · {names[row.comparison.algorithm]}</h4><Quality value={row.comparison.reduced} /><p className="muted">拟合 {fmt(row.comparison.reduced_fit_seconds, 3)} 秒</p></div></div><p>标签一致性 ARI {fmt(row.comparison.adjusted_rand_including_noise)}；数组 {bytes(row.resources.input_bytes)} → {bytes(row.resources.output_bytes)}；模型与坐标包 {bytes(row.resources.model_bytes)}。</p><p className="muted">{row.resources.note}</p><img className="projection-image" src={file(row.chart_file)} alt={`${names[key]} 全体训练期用户画像二维投影，颜色表示降维后的聚类`} /><p className="muted">二维投影解释方差 {fmt(row.projection_2d_variance_ratio * 100, 2)}%；颜色对应实际 {row.dimensions} 维表示上的聚类。</p><a href={file(row.chart_file)}>下载 SVG 图表</a> · <a href={file(row.coordinate_file)}>下载全量坐标</a></article>)}
          </section>
          <section className="data-card"><div className="panel-title"><h2>产物样例</h2><select aria-label="产物样例类型" value={sampleKind} onChange={e => setSampleKind(e.target.value)}><option value="profiles">用户画像</option><option value="memberships">用户群体</option><option value="logistic_regression">逻辑回归预测</option><option value="decision_tree">决策树预测</option></select></div><div className="sample-list">{samples.map((row, index) => <pre key={index}>{JSON.stringify(row, null, 2)}</pre>)}</div><p><a href={file("report.json")}>完整 JSON 评价报告</a> · <a href={file("report.md")}>Markdown 报告</a> · <a href={file("memberships.jsonl")}>群体结果</a></p></section>
          <section className="limitations"><strong>证据边界与运行时备注</strong><p>算法选型已确认：聚类采用 K-Means、DBSCAN，降维采用 PCA、截断 SVD。以下保留原报告的运行时记录；其中课件备注不再表示实施选型待定。</p>{report.limitations.map(text => <p key={text}>{text}</p>)}</section>
        </>}
      </section>
    </div>
  </main>;
}
