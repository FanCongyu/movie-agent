import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import AnalysisPanel from "./AnalysisPanel";
import GraphPanel from "./GraphPanel";

const DEFAULT_PROMPT = "请使用默认规则清洗 MovieLens 1M，评估清洗前后的 Accurate、Complete、Unique、Up-to-date、Consistent 五个维度，并说明处理了哪些问题、还有哪些问题无法解决。";
const PHASES = ["VALIDATING", "PRE_EVALUATING", "CLEANING", "POST_EVALUATING", "REPORTING", "SUCCEEDED"];
const PHASE_LABEL: Record<string, string> = {
  QUEUED: "排队中", VALIDATING: "校验数据", PRE_EVALUATING: "清洗前评分", CLEANING: "Hadoop 清洗",
  POST_EVALUATING: "清洗后评分", REPORTING: "生成报告", SUCCEEDED: "已完成", FAILED: "执行失败"
};

type Task = {
  task_id: string; status: string; progress: number; prompt: string; created_at: string; updated_at: string;
  error?: string; hadoop_applications: string[]; data_version?: string; clean_version?: string;
};
type Health = { api: boolean; database: boolean; hdfs: boolean; yarn: boolean; mode: string; llm: string; details: Record<string, string> };
type ScoreMap = Record<string, number>;
type Result = {
  task_id: string; data_version: string; clean_version: string; rule_version: string; scoring_version: string;
  scores: { before: ScoreMap; after: ScoreMap };
  disposition: Record<string, { input: number; cleaned: number; repaired: number; duplicate: number; quarantine: number }>;
  fixes: Record<string, number>; quarantine_reasons: Record<string, number>;
  time_split: { t1: number; t2: number; t1_utc: string; t2_utc: string; counts: Record<string, number> };
  limitations: string[]; execution: { engine: string; verified_hadoop: boolean; applications: string[]; hdfs_root?: string };
};
type SampleResponse = { records: Record<string, unknown>[] };

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers || {}) } });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(body.detail || "请求失败");
  }
  return response.json();
}

function formatNumber(value: number | undefined) {
  return typeof value === "number" ? new Intl.NumberFormat("zh-CN").format(value) : "—";
}

function StatusDot({ ok }: { ok: boolean }) {
  return <span className={`status-dot ${ok ? "ok" : "bad"}`} aria-hidden="true" />;
}

function ScoreCard({ name, before, after }: { name: string; before: number; after: number }) {
  const change = after - before;
  return (
    <article className="score-card">
      <div className="score-head"><h3>{name}</h3><span className={change >= 0 ? "delta good" : "delta warn"}>{change >= 0 ? "+" : ""}{change.toFixed(2)}</span></div>
      <div className="score-values"><strong>{after.toFixed(2)}</strong><span>清洗前 {before.toFixed(2)}</span></div>
      <div className="bar" aria-label={`${name} 清洗后 ${after.toFixed(2)} 分`}><span style={{ width: `${after}%` }} /></div>
    </article>
  );
}

export default function App() {
  const [workspace, setWorkspace] = useState("analysis");
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [task, setTask] = useState<Task | null>(null);
  const [history, setHistory] = useState<Task[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState("");
  const [sampleKind, setSampleKind] = useState("clean");
  const [sampleTable, setSampleTable] = useState("ratings");
  const [samples, setSamples] = useState<Record<string, unknown>[]>([]);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);

  const loadHealth = useCallback(() => api<Health>("/api/health").then(setHealth).catch(() => setHealth(null)), []);
  const loadHistory = useCallback(() => api<Task[]>("/api/tasks").then(setHistory).catch(() => undefined), []);

  useEffect(() => { void loadHealth(); void loadHistory(); }, [loadHealth, loadHistory]);
  useEffect(() => {
    if (!task || ["SUCCEEDED", "FAILED"].includes(task.status)) return;
    const timer = window.setInterval(async () => {
      const next = await api<Task>(`/api/tasks/${task.task_id}`).catch(() => null);
      if (next) { setTask(next); if (["SUCCEEDED", "FAILED"].includes(next.status)) void loadHistory(); }
    }, 1800);
    return () => window.clearInterval(timer);
  }, [task, loadHistory]);
  useEffect(() => {
    if (task?.status === "SUCCEEDED") api<Result>(`/api/tasks/${task.task_id}/result`).then(setResult).catch((e) => setError(e.message));
  }, [task?.status, task?.task_id]);
  useEffect(() => {
    if (!task || task.status !== "SUCCEEDED") return;
    api<SampleResponse>(`/api/tasks/${task.task_id}/samples?kind=${sampleKind}&table=${sampleTable}&limit=8`).then((data) => setSamples(data.records)).catch(() => setSamples([]));
  }, [task, sampleKind, sampleTable]);

  const startTask = useCallback(async (requestedPrompt: string) => {
    setBusy(true); setError(""); setResult(null); setSamples([]); setAnswer("");
    try {
      const created = await api<Task>("/api/tasks", { method: "POST", body: JSON.stringify({ prompt: requestedPrompt }) });
      setTask(created); void loadHistory(); return { task_id: created.task_id, status: created.status };
    } catch (e) { setError((e as Error).message); throw e; }
    finally { setBusy(false); }
  }, [loadHistory]);

  useEffect(() => {
    const context = document.modelContext;
    if (!context?.registerTool) return;
    const lifecycle = new AbortController();
    void Promise.resolve(context.registerTool({
      name: "start_movielens_governance", title: "启动 MovieLens 数据治理",
      description: "使用已登记的默认规则提交 MovieLens 清洗和五维质量评估任务。",
      inputSchema: { type: "object", properties: { prompt: { type: "string" } }, required: ["prompt"], additionalProperties: false },
      annotations: { readOnlyHint: false, untrustedContentHint: true },
      execute: (input) => startTask(String((input as { prompt: string }).prompt))
    }, { signal: lifecycle.signal })).catch(() => undefined);
    return () => lifecycle.abort();
  }, [startTask]);

  const submit = (event: FormEvent) => { event.preventDefault(); if (prompt.trim()) void startTask(prompt.trim()); };
  const selectTask = async (selected: Task) => {
    setTask(selected); setResult(null); setError(""); setAnswer("");
    if (selected.status === "SUCCEEDED") setResult(await api<Result>(`/api/tasks/${selected.task_id}/result`));
  };
  const ask = async (event: FormEvent) => {
    event.preventDefault(); if (!task || !question.trim()) return;
    setBusy(true); setAnswer("");
    try {
      const response = await api<{ answer: string; mode: string }>(`/api/tasks/${task.task_id}/questions`, { method: "POST", body: JSON.stringify({ question }) });
      setAnswer(`${response.answer}\n\n回答模式：${response.mode}`);
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  const completedPhases = useMemo(() => task ? PHASES.indexOf(task.status) : -1, [task]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand"><span className="brand-mark">ML</span><div><strong>MovieLens 治理与分析</strong><span>Hadoop · Agent · 可追溯实验</span></div></div>
        <div className="health-strip" aria-label="系统健康状态">
          <span><StatusDot ok={health?.api === true} />API</span>
          <span><StatusDot ok={health?.hdfs === true} />HDFS</span>
          <span><StatusDot ok={health?.yarn === true} />YARN</span>
          <span className="mode-chip">{health?.llm === "configured" ? "大模型已连接" : "离线 Agent"}</span>
        </div>
      </header>
      <nav className="workspace-tabs" aria-label="选择迭代工作区"><button className={workspace === "governance" ? "active" : ""} onClick={() => setWorkspace("governance")}>迭代一 · 数据治理</button><button className={workspace === "analysis" ? "active" : ""} onClick={() => setWorkspace("analysis")}>迭代二 · 分类、聚类与降维</button><button className={workspace === "graph" ? "active" : ""} onClick={() => setWorkspace("graph")}>迭代三 · 知识图谱</button></nav>
      {workspace === "analysis" ? <AnalysisPanel /> : workspace === "graph" ? <GraphPanel /> : <main>
        <section className="command-card">
          <div className="section-kicker">自然语言任务</div>
          <form onSubmit={submit}>
            <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={4} aria-label="数据治理请求" />
            <div className="command-actions">
              <span>默认采用 clean-rules-v1.0.0 与 scoring-v1.0.0</span>
              <button className="primary" disabled={busy || !prompt.trim()}>{busy ? "正在提交…" : "运行完整治理任务"}<span>→</span></button>
            </div>
          </form>
          {error && <div className="error-banner" role="alert">{error}</div>}
        </section>

        <div className="workspace-grid">
          <aside className="history-panel">
            <div className="panel-title"><h2>任务记录</h2><button className="icon-button" onClick={() => void loadHistory()} aria-label="刷新任务">↻</button></div>
            <div className="history-list">
              {history.length === 0 && <p className="muted">尚无任务</p>}
              {history.map((item) => <button key={item.task_id} className={`history-item ${task?.task_id === item.task_id ? "active" : ""}`} onClick={() => void selectTask(item)}>
                <span className={`task-icon ${item.status.toLowerCase()}`}>{item.status === "SUCCEEDED" ? "✓" : item.status === "FAILED" ? "!" : "↗"}</span>
                <span><strong>{PHASE_LABEL[item.status] || item.status}</strong><small>{new Date(item.created_at).toLocaleString("zh-CN")}</small></span>
              </button>)}
            </div>
          </aside>

          <section className="result-space">
            {!task && <div className="empty-state"><div className="empty-glyph">⌁</div><h2>等待治理任务</h2><p>提交上方请求后，Agent 会依次调用 Hadoop 完成清洗前评分、数据清洗、清洗后评分与报告生成。</p></div>}
            {task && <>
              <article className="progress-card">
                <div className="panel-title"><div><div className="section-kicker">任务 {task.task_id.slice(0, 8)}</div><h2>{PHASE_LABEL[task.status] || task.status}</h2></div><span className={`status-pill ${task.status.toLowerCase()}`}>{task.progress}%</span></div>
                <div className="progress-track"><span style={{ width: `${task.progress}%` }} /></div>
                <div className="phase-row">{PHASES.map((phase, index) => <div key={phase} className={index <= completedPhases || task.status === "SUCCEEDED" ? "done" : ""}><i />{PHASE_LABEL[phase]}</div>)}</div>
                {task.hadoop_applications.length > 0 && <div className="application-ids">YARN 作业：{task.hadoop_applications.map((id) => <code key={id}>{id}</code>)}</div>}
                {task.status === "FAILED" && <div className="error-banner"><strong>失败阶段：{PHASE_LABEL[task.status]}</strong><br />{task.error}</div>}
              </article>

              {result && <>
                <section className="section-block"><div className="panel-title"><div><div className="section-kicker">QUALITY DELTA</div><h2>五维质量评分</h2></div><span className={`verified ${result.execution.verified_hadoop ? "yes" : "no"}`}>{result.execution.verified_hadoop ? "✓ Hadoop 已验证" : "测试模式"}</span></div>
                  <div className="score-grid">{Object.keys(result.scores.after).map((name) => <ScoreCard key={name} name={name} before={result.scores.before[name]} after={result.scores.after[name]} />)}</div>
                </section>

                <section className="split-grid">
                  <article className="data-card"><div className="panel-title"><h2>数据处置</h2><span className="micro">行数守恒</span></div>
                    <div className="table-wrap"><table><thead><tr><th>数据表</th><th>输入</th><th>保留</th><th>修复</th><th>去重</th><th>隔离</th></tr></thead><tbody>
                      {Object.entries(result.disposition).map(([name, values]) => <tr key={name}><td><strong>{name}</strong></td><td>{formatNumber(values.input)}</td><td>{formatNumber(values.cleaned)}</td><td className="cyan">{formatNumber(values.repaired)}</td><td>{formatNumber(values.duplicate)}</td><td className="amber">{formatNumber(values.quarantine)}</td></tr>)}
                    </tbody></table></div>
                  </article>
                  <article className="data-card timeline-card"><div className="panel-title"><h2>时间边界</h2><span className="micro">80 / 10 / 10</span></div>
                    <div className="time-axis"><span className="train" style={{width:"80%"}}>训练 {formatNumber(result.time_split.counts.train)}</span><span className="validation">验证</span><span className="test">测试</span></div>
                    <dl><div><dt>T1</dt><dd>{result.time_split.t1_utc}</dd></div><div><dt>T2</dt><dd>{result.time_split.t2_utc}</dd></div></dl>
                  </article>
                </section>

                <section className="data-card samples-card"><div className="panel-title"><div><div className="section-kicker">EVIDENCE</div><h2>记录样例</h2></div><div className="sample-controls"><select value={sampleKind} onChange={(e) => setSampleKind(e.target.value)}><option value="clean">清洗后</option><option value="quarantine">隔离</option><option value="duplicate">去重</option></select><select value={sampleTable} onChange={(e) => setSampleTable(e.target.value)}><option value="ratings">ratings</option><option value="users">users</option><option value="movies">movies</option></select></div></div>
                  <div className="sample-list">{samples.length === 0 ? <p className="muted">此分类暂无样例。</p> : samples.map((row, index) => <pre key={index}>{JSON.stringify(row, null, 2)}</pre>)}</div>
                </section>

                <section className="split-grid final-grid"><article className="data-card"><div className="panel-title"><h2>版本与产物</h2><a className="download" href={`/api/tasks/${task.task_id}/download`}>下载完整结果 ↓</a></div><dl className="versions"><div><dt>原始版本</dt><dd><code>{result.data_version}</code></dd></div><div><dt>清洗版本</dt><dd><code>{result.clean_version}</code></dd></div><div><dt>规则 / 评分</dt><dd>{result.rule_version}<br />{result.scoring_version}</dd></div></dl></article>
                  <article className="data-card question-card"><h2>向 Agent 追问</h2><form onSubmit={ask}><input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="例如：为什么 Unique 分数发生变化？" /><button disabled={busy || !question.trim()}>询问</button></form>{answer && <div className="agent-answer">{answer}</div>}</article>
                </section>

                <section className="limitations"><strong>评价边界</strong>{result.limitations.map((item) => <p key={item}>{item}</p>)}</section>
              </>}
            </>}
          </section>
        </div>
      </main>}
      <footer>MovieLens 1M · 治理与分析 Agent <span>所有展示结果均来自实际运行产物</span></footer>
    </div>
  );
}

