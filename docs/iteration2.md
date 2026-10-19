# 迭代二实现与验收说明

## 输入、时间与版本

正式输入沿用作业四：`final_submission/MovieLens_Iteration1_Final/results`，源版本 `raw-46bfa0020d750da3`，清洗版本 `clean-d801478378aa4b26`。输入有 5,969 位用户、3,894 部电影、959,834 条评分，来自含实验异常的迭代一数据，不能用官方未修改版本的常见规模替代。

每次训练核验三张 TSV 的 SHA-256、报告与 manifest 的版本/哈希/行数/T1/T2、派生版本、主键、评分域、孤立外键、重复或冲突事件。缺失或不符时保留失败阶段及错误，不生成模型结果。源表 SHA-256 用于核验迭代一登记信息；本轮直接输入清洗表，不宣称重新证明源表当时的 Hadoop 执行。

| 集合 | 时间条件 | 事件数 | 正类数 |
|---|---|---:|---:|
| 训练 | Timestamp ≤ 975693789 | 767,867 | 444,728 |
| 验证 | 975693789 < Timestamp ≤ 977984495 | 95,983 | 55,256 |
| 测试 | Timestamp > 977984495 | 95,984 | 52,196 |

同一时间戳整体归入一个集合；不重新估计分位点，不随机拆分。T1/T2 对应 UTC 2000-12-01 18:03:09 / 2000-12-28 06:21:35。

## 分类与作业四的对应

语义特征为 Gender、Occupation、Genres、用户历史均分、电影历史均分、电影历史评分次数。UserID/MovieID 只作关联键，Rating 只构成标签和许可时间内的历史。性别和职业用训练词表独热，电影类型用训练电影的多热词表；未知类别忽略并提示。逻辑回归的数值列使用训练特征拟合的 StandardScaler；决策树保留数值原值。

训练按时间升序，以同一时间戳为一批，整批生成特征后才更新历史。无用户或电影历史时回退到此前可用的全局均分；全局也无历史时用预定常量 3。验证、测试和公开推断使用完全冻结的 T1 历史，不滚动更新。用户和电影属性无变更时间，假定预测前已可获得，此假设保留为限制。

| 工具 | 算法和实际搜索网格 |
|---|---|
| `predict_high_score_lr` | LogisticRegression，L2，C=0.1/1/10，lbfgs，max_iter=1000，seed=42 |
| `predict_high_score_tree` | DecisionTreeClassifier，gini，max_depth=6/10/14，min_samples_leaf=50/200，seed=42 |

两模型使用相同事件与标签，验证 ROC-AUC 选参数，并列偏好更小 C 或更浅且叶节点更大的树。未收敛候选保留日志但不能入选。再用验证 F1 在 0、0.05…0.95、1 中选阈值，并列取较大阈值。两者的选择先保存 `selection-lock.json`，然后进行最终测试，不合并训练与验证重训，不以测试结果改参数。主指标是 F1 和 ROC-AUC，辅助记录 Precision/Recall、混淆矩阵、AP、固定 0.5 阈值、全预测正类基线及冷启动分组。AP 在报告字段 `pr_auc` 下明确注明不是梯形积分。

公开推断必须提供已知 UserID/MovieID 且时点 > T2；缺省 Agent 时点为请求发生的当前 UTC Unix 秒并随结果返回。没有训练历史的已知实体可用回退统计预测，并标记冷启动；主表也没有的实体返回 `UNKNOWN_ENTITY`。概率从模型 `classes_` 中的正类列读取，未经概率校准。自定阈值不会改变保存的评估口径。

## 训练期画像与聚类

画像仅汇总 Timestamp ≤ T1 的行为，低于 `min_history`（默认 5）条评分的用户标记 `INSUFFICIENT_HISTORY`，不伪造群体或坐标。

画像有 19 维：18 个电影类型的平滑均分 `(sum + 5×3)/(count+5)`，以及 `log1p(历史评分次数)`。列标准差仅在历史充足的训练期用户画像上拟合；不预先中心化，既控制数值尺度，也让 PCA 与未中心化的截断 SVD 保持各自定义。

| 工具 | 默认参数 | 结果 |
|---|---|---|
| `cluster_users_kmeans` | n_clusters=5、n_init=10、max_iter=300、seed=42 | 群体归属、训练类型摘要、代表电影、内部指标 |
| `cluster_users_dbscan` | eps=2、min_samples=10、欧氏距离、单线程 | 以上内容及 -1 噪声标记 |

代表电影按群内训练期评分次数排序，描述的是群体内容，不能当成新推荐。Silhouette 在非噪声人群中固定 seed=42、最多抽样 2,000 人；CH/DB 使用全部非噪声用户。群数不足 2、全是噪声或每人一群时返回空指标和原因。DBSCAN 与 K-Means 的指标人群可能不同，必须结合噪声率阅读。

## 降维与聚类对照

`reduce_users_pca` 使用完整 SVD 的 PCA，内部中心化；`reduce_users_svd` 使用 randomized TruncatedSVD、n_iter=7、seed=42，不中心化。两者收到同一缩放画像。默认选累计解释方差达到 0.90 的最小维数，至少 2 维；可指定 2–19 维。阈值无法达到时保留 `retention_met=false`，不把未达到的值说成达标。

记录每分量解释方差、总体解释方差、重构 MSE、能量保留、实际维数、数组字节、模型字节和拟合/变换耗时。能量保留和解释方差是两个不同量；数组字节数也不是进程峰值内存。

压缩前后使用同一用户集、同一聚类算法与同一参数，默认 K-Means，也可指定 DBSCAN；分别记录 Silhouette/CH/DB、噪声率、聚类耗时与 ARI。ARI 说明两套标签的一致程度，不证明语义正确。分析维数不是 2 时，另拟合一个明确标记的二维投影供展示；颜色依然来自实际压缩维数上的聚类。

查询可以筛选全体登记模型中的用户，指标仍保留全体口径。设 `refit_subset=true` 可在指定训练期用户集合重新计算。指定新群数、eps、维数或信息保留阈值也会实际重新计算；模型、结果与 SVG 保存到 `variants/variant-<hash>/`，接口返回新的版本和下载地址，不覆盖基准报告。

## 系统与产物

迭代一入口继续提供 Hadoop 清洗与报告。迭代二使用独立单线程任务队列和 `state/analysis.db`，状态包括输入核验、特征、两个分类训练、最终测试、画像、两个聚类、两个降维和报告。失败保留原环节；进程重启会把未完成任务登记为中断。只运行一个本地 API/训练进程，不支持同时用多个 uvicorn worker 写同一运行状态。

本轮 Agent 是确定性的受控工具路由，按自然语言、ID 和算法参数选择工具；未指定时默认两算法对照。报告、局限与证据追问直接读取登记产物；未支持问题、缺 ID、未完成任务明确返回状态。迭代二不把未校验的可选大模型文本当作模型证据。

每次成功运行位于 `artifacts/analysis/<run_id>/`：

| 产物 | 用途 |
|---|---|
| features.joblib | 训练词表、数值缩放器、T1 冻结历史、实体查询 |
| logistic_regression / decision_tree.joblib | 分类模型、阈值、参数、数据与特征版本 |
| profiles.jsonl / profiles.joblib | 可读用户画像、训练矩阵、画像缩放器和训练电影历史 |
| kmeans / dbscan.joblib、memberships.jsonl | 聚类模型、标签、群体版本、噪声标记 |
| pca / truncated_svd.joblib | 分析模型、二维模型、坐标、聚类对照模型与标签 |
| coordinates-*.tsv、projection-*.svg | 全量坐标和静态二维图 |
| predictions-*.tsv | 全部最终测试事件、标签、实际概率、类别和冷启动标记 |
| selection-lock.json | 测试前锁定的参数、阈值与验证指标 |
| source-manifest / source-report.json | 迭代一输入与历史执行证据 |
| report.json / report.md、manifest.json | 完整配置、依赖、代码哈希、评价及文件 SHA-256 |

运行登记另保存 manifest 与下载包的 SHA-256。加载模型时先核验登记哈希，再检查绑定版本；只反序列化本机训练器登记的文件，不提供模型上传或下载接口。报告 ZIP 不包含模型；模型保留在本机供第三轮复用，且被 Git 忽略。

前端有迭代切换、训练配置、阶段进度、问题与用户集合输入、预测、群体、二维图、算法对照、证据与局限、样例和下载。改变参数会保留独立结果版本；未知 ID 和不适用指标不显示伪造数值。

## 需求验收映射

| 课程要求 | 代码 / 证据 |
|---|---|
| 输入数据和版本前置检查 | analysis/data.py、InputIntegrityTests |
| 严格事件历史与冻结快照 | analysis/features.py、TemporalSafetyTests |
| 三类各两算法独立调用 | algorithms.py、service.py 的 TOOLS、六工具端到端测试 |
| 验证选型、最终测试 | training.py、selection-lock.json、全量预测 TSV |
| 可解释用户群体与历史不足 | features.py、summarize_groups、memberships.jsonl |
| 降维信息/质量/资源/图 | algorithms.py、variants.py、SVG/TSV/完整报告 |
| 参数与用户集合 | schemas.py、variants.py、参数与子集测试 |
| Agent 不伪造结果 | service.py、未知实体/模型缺失/缺 ID/不支持问题测试 |
| 前端与获取结果 | AnalysisPanel.tsx、本地浏览器验收记录 |
| 第三轮复用 | 绑定 versions 的模型/画像/群体/坐标及源 manifest |

## 运行与复核

Windows 本地页面：`powershell -ExecutionPolicy Bypass -File scripts/run-local.ps1`。依赖 Python 3.13 和 Node.js。它不启动 Docker；迭代一真实 Hadoop 路径仍通过 `docker compose up --build` 运行。

```powershell
$env:PYTHONPATH = 'backend'
.\.venv\Scripts\python.exe -X utf8 -m app.analysis.cli --clean-version clean-d801478378aa4b26
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 scripts/verify_analysis.py --write-docs
npm --prefix frontend run build
```

本次实现的 39 项自动测试通过；全量产物另有 63 项独立复核。真实浏览器检查涵盖默认双算法、独立算法、分群、指定维数、未知 ID、追问、10,502 个二维散点、真实报告下载、迭代切换及手机布局，结果见 `iteration2-browser-check.json`。浏览器复核是可选开发工具，需额外安装 Playwright 和本机 Chrome；启动页面后执行：

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.55.0
.\.venv\Scripts\python.exe -X utf8 scripts/browser-check.py --url http://127.0.0.1:8000 --write-docs
```

本轮已检查 Compose 配置语法，Docker Desktop 引擎未运行，因此未重新构建镜像或重跑 HDFS/YARN；原有历史清洗证据单独保留。

2026-10-19 已确认：聚类采用 K-Means、DBSCAN，降维采用 PCA、截断 SVD，沿用现有实现和训练结果。既有实验报告中的“待核对课件范围”是运行时记录，实施选型已确认；未取得 PPT 原文件不表述为已读取课件。真实 Docker/YARN 重新执行仍需使用已启动的课堂环境；本轮已有全量单机训练和历史 Hadoop 证据，不能把两者混称为新集群验收。

算法机制参考：[DBSCAN 官方文档](https://scikit-learn.org/1.7/modules/generated/sklearn.cluster.DBSCAN.html)、[TruncatedSVD 官方文档](https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.TruncatedSVD.html)、[LogisticRegression 官方文档](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html)。具体分类选型及限制沿用仓库作业四。
