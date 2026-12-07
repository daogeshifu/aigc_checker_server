# AIGC Checker 业务流程图

检测引擎 2.3.0 处理两类请求。**检测**给出文本的 AI 风格风险分和证据状态。**改写**在同一任务中检测两次，只有候选稿发生变化且复检风险分低于原文时才交付新稿。[请求入口](api/detect.py) · [检测与改写实现](services/checker.py)

## 1. 业务总览

```mermaid
flowchart TD
    submit["快速体验、接口测试页或外部系统提交文本"] --> admit{"凭据、请求字段、套餐和长度通过校验？"}
    admit -->|否| reject["拒绝请求"]
    admit -->|是| register["用任务标识登记本次请求"]
    register -->|标识已存在| conflict["返回 409，保留已有任务"]
    register -->|登记成功| task["任务开始处理 · running"]
    task -.-> progress["执行期间即可查询脱敏进度"]
    task -->|检测 · Free 或 Pro| scan["检测原文，生成风险报告"]
    task -->|改写 · Pro| reduce["检测原文 → 改写 → 完整复检 → 选定交付文本"]
    scan --> result["记录成功摘要，POST 同步返回结果和 task_id"]
    reduce --> result
```

检测和改写共用同一套检测逻辑。每次运行都重新评估是否调用模型、是否测量全文困惑度、是否需要复核。任务从受理到返回的异常路径见第 6 节。

## 2. 接口与权限

| 入口 | 调用条件 | 交付内容 |
|---|---|---|
| `POST /api/scan` | Free 或 Pro | 全文风险分、证据状态、分块明细、测量与复核信息 |
| `POST /api/reduce` | Pro | 最终保留的文本、前后风险分、证据状态、质量分和修改记录 |
| `GET /api/tasks` | 公开查询 | 全部保留任务的脱敏摘要，支持筛选和分页 |
| `GET /api/tasks/{task_id}` | 公开查询 | 当前阶段、分块进度、事件轨迹及已有的结果摘要 |

业务 Token 按 Pro、Free、兼容单一 `API_TOKEN` 的顺序匹配，兼容 Token 具有 Pro 权限。检测对两个套餐返回同一组字段。Demo、测试页和外部 API 仅在任务来源标记上有别。[接口权限与响应](api/detect.py)

## 3. 受理与建档

- 两个 POST 都要求清洗后至少 50 个字符。套餐上限按原始输入去除首尾空白后的长度检查，默认 Free 3,000、Pro 12,000 个字符。改写先检查最短长度，再检查套餐权限，最后检查套餐上限。
- 凭据无效返回 401，字段无效返回 422，长度不合规返回 400，Free 申请改写返回 403。这些请求在建立任务前结束。
- 调用方可随请求提交唯一 UUID 作为 `request_id`，以 `scan-` 或 `reduce-` 拼接 UUID 的 32 位十六进制形式预知任务 ID。未传时由服务端生成。同一类型的任务 ID 仍在记录中时，重复提交返回 409。

## 4. 文本检测

### 4.1 一次完整检测

```mermaid
flowchart TD
    prepare["清洗全文，识别语言和文体，提取全文统计"] --> chunks["按自然段分块，并发提取每块特征"]
    chunks --> route{"这个分块需要 Qwen 判别？"}
    route -->|是| judge["由服务端选定的 Ollama 或百炼调用 Qwen"]
    route -->|规则跳过或模型权重为零| stats["仅用统计分"]
    judge -->|超时或输出无效| stats
    judge -->|输出有效| mix["默认 70% 模型分 + 30% 统计分"]
    stats --> adjust["按文体和短文规则修正分块分数与置信度"]
    mix --> adjust
    adjust --> aggregate["按非空白字符数加权，得到全文风险分和置信度"]
    aggregate --> measure["可选测量全文 NLL 和 PPL，作为独立指标"]
    measure --> review{"Pro 已开启复核且命中触发条件？"}
    review -->|是| azure["Azure 复核全文和代表片段"]
    review -->|否| report["按最终置信度输出结论和分块明细"]
    azure -->|调用或校验失败| report
    azure -->|有效| merge["仅融合文档结论，保留各块原判"]
    merge --> report
```

同一篇文本可以有些块走模型、有些块走统计。并发数取块数、单篇并发上限和提供方请求上限三者的最小值，最多 10 路，结果按原文顺序聚合。请求中的 `api_source` 与服务端实际提供方一致时，`model` 可覆盖默认模型名。[分块调度](services/checker.py) · [模型路由](services/model_client.py)

### 4.2 全文测量与 Azure 复核

分块聚合后，可选 CPU 评分服务对清洗后的全文测量 NLL（负对数似然）和 PPL（困惑度）。`probability.status` 取 `disabled`、`measured` 或 `unavailable`。测量成功时附上数值，服务不可用时附上告警，继续判断是否复核。风险分使用前述评分链路。[全文测量](services/probability_client.py)

只有具备复核权限的 Pro 请求且全局开关开启时，以下任一条件才会触发 **Azure** 复核。

| 触发原因 | 主检测结果 |
|---|---|
| 低置信度 | `confidence=low` |
| 边界分 | 全文风险分在 40–65 之间，含两端 |
| 正式文体需保守处理 | 学术、商务、列表或表格文体，且分数 ≥65 的高风险块至多一个 |

Azure 根据文体、全文和最多四个代表块独立判断。复核有效时，原置信度低采用 60% 主检分加 40% 复核分，其他情况采用 72% 加 28%。主检与复核差值 ≥35 分或全文不足 120 个非空白字符时，最终仍为低置信度。其他情况下，复核自报置信度 ≥0.75 时设为 medium。复核异常时沿用主检结论，`review.used` 为 `false`。[复核条件与结果融合](services/checker.py)

### 4.3 如何读检测结果

先读证据状态。最终置信度为 low 时，`assessment_status` 为 `insufficient_evidence`，`label` 为 `Insufficient Evidence`（证据不足）。其余情况按分数给出标签，低于 40 为 `Human Written`，40 至不足 70 为 `Mixed`，70 及以上为 `AI Generated`。0–100 的 `risk_score` 是未校准的 AI 风格风险分，`ai_probability` 是同一分数的历史字段。各块的 `judge_mode` 记录了模型判别、规则跳过或统计回退。[分块与全文评分](services/aggregate.py)

## 5. 文本改写

```mermaid
flowchart TD
    baseline["完整检测原文，取得基准分与优先改写片段"] --> semantic["Azure 语义改写"]
    semantic -->|正常返回| changed{"草稿清洗后有变化？"}
    semantic -->|调用或解析异常| retry["OpenRouter 尝试语义改写"]
    retry -->|正常返回| changed
    retry -->|异常| original["以原文作为复检输入"]
    changed -->|否| original
    changed -->|是| perturb["Qwen 调整表达，失败时沿用语义稿"]
    perturb --> rules["本地规则整理列表、补回原文细节"]
    rules --> rescan["对选定文本执行第二次完整检测"]
    original --> rescan
    rescan --> decision{"有改写且复检分严格低于基准分？"}
    decision -->|是| keep["返回改写稿和前后风险分"]
    decision -->|已改写但分数持平或上升| rollback["回滚原文，将后分还原为基准分"]
    decision -->|无改写| unchanged["返回原文，保留第二次实测的风险分"]
```

**生成候选稿。** 语义改写参考原文、文体、统计特征和最多八个分数 ≥40 的片段，按风险从高到低选择。Azure 正常返回相同文本时直接复检原文。仅语义改写遇到异常时尝试 OpenRouter。获得有效草稿后才执行 Qwen 表达调整和本地规则，两步都可以沿用当前稿继续。

**复检与交付。** 同一 `task_id` 下先后记录 `original_scan` 和 `reduced_scan`。两轮都可独立测量 PPL 和触发 Azure 复核。质量分对发生改写的候选稿按下式计算，交付判断只比较前后风险分。

```text
内容保留分 = 100 × (0.7 × 词汇重叠度 + 0.3 × 长度比)
改善分 = 100 × min(max(原文分 − 复检分, 0), 60) / 60
质量分 = 0.6 × 内容保留分 + 0.4 × 改善分
```

| 情形 | 接口如何返回 |
|---|---|
| 采纳候选稿 | `rewrite=true`，返回候选稿和复检分。三个改写步骤全部生效为 `deep`，其余有效改写为 `moderate`，修改记录最多八条 |
| 语义步骤没有产生有效新稿 | `rewrite=false`，返回清洗后的原文和原文第二次检测所得的后分。质量分 55，等级 `light`，修改记录为空 |
| 有改写但风险分未下降 | `rewrite=false`，返回清洗后的原文，后分恢复为原文分。质量分 55，等级 `light`，清空修改记录 |

`reduced` 是最终交付的文本。前后风险分字段为 `ai_probability` 和 `ai_reduced_probability`。仅在采纳候选稿时，`detection_status_after` 取自复检结果，否则取自原文检测。`model` 在改写响应中表示处理等级。[改写编排与回滚](services/checker.py) · [响应字段](api/contracts.py)

## 6. 任务进度与异常

```mermaid
flowchart TD
    running["任务已建立 · running"] --> work["执行检测或改写，写入脱敏事件"]
    work -.-> read["GET 任务详情可读取阶段、分块进度和轨迹"]
    work -->|正常完成| success["success · 进度 100"]
    work -->|未能完成| failed["failed · 保留失败时的进度"]
    success --> ok["POST 返回 200、业务结果和 task_id"]
    failed --> error["POST 返回 502 或 500，响应头带 X-Task-ID"]
```

- **进行中**。任务详情根据已记录的步骤和已完成分块计算进度。改写进入第二轮检测时重新统计当前轮的分块，整体进度单调不减。任务尚未建立或已超出保留范围时，详情返回 404。
- **正常完成**。模型回退统计、证据不足或改写回滚都可以是 `success`。检测应读 `assessment_status`、`confidence` 和 `warnings`，改写应读 `rewrite` 及前后分。
- **处理失败**。已建档的任务遇到引擎解析错误返回 502，其他未处理异常返回 500。客户端可用响应头中的任务 ID 查看失败阶段。
- **查询范围**。任务列表和详情无需 Token，默认保留最近 200 条。详情只提供脱敏元数据和结果摘要，原文分块和改写正文通过相应 POST 响应交付。[任务存储](services/task_log.py) · [进度计算](services/task_progress.py)

## 7. 影响流程的配置

| 配置 | 对处理路径的影响 |
|---|---|
| `DETECTION_PROVIDER` | 服务端选择 Ollama 或百炼，同时用于 Qwen 分块判别与表达调整。代码默认 `ollama` |
| `FREE_MAX_CHARS` / `PRO_MAX_CHARS` | 调整两档套餐的输入上限 |
| `QWEN_SCORE_WEIGHT` / `LOCAL_JUDGE_SKIP_*` | 配置模型权重和按语言跳过模型的阈值 |
| `SCAN_CHUNK_CONCURRENCY` 和提供方并发上限 | 限制同篇并发和跨任务的模型调用数 |
| `PROBABILITY_ENABLED` | 控制每次完整检测是否请求全文测量，代码默认关闭 |
| `REMOTE_REVIEW_ENABLED` / `AZURE_REVIEW_DEPLOYMENT` | 控制 Pro 条件复核及其 Azure 部署，复核开关代码默认开启 |
| `AZURE_REWRITE_DEPLOYMENT` / `OPENROUTER_REWRITE_MODEL` | 指定语义改写的首选和异常回退模型 |
| `TASK_LOG_MAX_RECORDS` | 控制可查询的最近任务数量 |

完整参数和部署示例见[项目配置](.env.example)与[部署说明](docs/DEPLOYMENT.md)。

## 附录　分块与评分细则

### 语言识别（`preprocess.py::detect_language`）

- 当中文 ≥8 字且英文达到 8 词或 40 个拉丁字母时，用中文字数与拉丁字母数中的较小值除以较大值。比值 ≥0.18 判为 `mixed`，否则取占优方
- 单语种按字符量判定 `zh` / `en`
- 影响：连接词统计、细节信号规则、n-gram 重复率算法、分块跳过阈值

### 文体识别（`preprocess.py::detect_genre`）

按优先级从上到下命中即返回：

| 文体 | 判定条件 | 业务影响 |
|---|---|---|
| `list_or_table` | 列表行/表格行 ≥ 40% | 评分 -15，触发保守策略 |
| `academic` | 学术关键词 ≥ 3 或含 `[数字]` | 评分 -8，保守 |
| `business_doc` | PRD/KPI/OKR 等 ≥ 3 | 评分 -8，保守 |
| `seo_blog` | SEO 关键词 ≥ 2 | 无特殊修正 |
| `marketing` | 营销词 ≥ 3 | 评分 +3（激进） |
| `translation_like` | 命中翻译标记词，或中英混排且前 60 字符含全角冒号 | 评分 -6 |
| `general` | 兜底 | 无 |

### 分块策略（`preprocess.py::chunk_text`）

- 分块和统计共用自然段边界。一个换行和段间空一行得到相同的块边界和模型输入。相邻短段和对话可以合并，目标为 900 个字符，软下限为 450 个字符。
- 每块最多 1,200 个字符。超过上限的自然段优先在句尾切开，其次按词边界切分，连续无空格文本按字符切分。
- 每个检测块独立评分，返回连续的 `chunk_id` 和清洗后文本中的字符偏移。句子统计仍以单句为单位。

### 分块判别（`judges.py::judge_chunk_with_qwen`）

下列条件任一命中时使用统计分，分块标记为 `heuristic_skip`。字符数按非空白字符计，表中列出代码默认阈值。

| 条件 | 说明 |
|---|---|
| `QWEN_SCORE_WEIGHT=0` | 全部块走统计路径 |
| 至多一句且 ≤ 阈值字符 | 短句块，en 阈值 110，其他 170 |
| `list_or_table` 文体或列表行占比 ≥ 阈值 | 结构化块，en 阈值 0.75，其他 0.55 |
| 非英文且字符 ≤ 170 | 短块 |

调用超时或输出校验失败时也使用统计分，分块标记为 `heuristic_fallback`。两种统计路径的初始置信度均为 0.38，短文或单句修正可进一步下调。

模型返回的风险分、置信度、标签和四个风格信号都要通过校验。字段缺失或值无效时，当前块改走统计路径。[输出校验](services/schemas.py)

### 分块评分（`aggregate.py::score_chunk`）

```text
final_chunk_score = QWEN_SCORE_WEIGHT * qwen_score
                  + (1 - QWEN_SCORE_WEIGHT) * feature_score
```

默认 Qwen 权重为 0.70。模型跳过或失败时使用 `feature_score`。`style_score` 仅用于解释模型判断。[融合权重评测](README.md#23-分段和融合权重评测)

随后规则修正：

| 修正 | 规则 |
|---|---|
| 文体 | business_doc/academic -8；list_or_table -15；translation_like -6；marketing +3 |
| 短文本 | < 120 字符向 50 收缩 ×0.7，置信度 ×0.72 |
| 单句 | 置信度 ×0.85 |

置信度：

```text
confidence = qwen_confidence * scale
```

统计路径的置信度最多为 0.38。两路参与融合且分数相差至少 35 分，或分块不足 120 个非空白字符时，置信度最多为 0.44。

### 文档聚合（`aggregate.py::aggregate_document`）

- 主检测分为各块 `ai_score` 按实际检测的非空白字符数加权的平均值。`risk_score` 为 0–100 的未校准 AI 风格风险分，`ai_probability` 是同一数值的历史字符串字段。
- 文体与短文本评分修正仅在分块执行一次，不在文档重复扣分
- `confidence`：按字符权重聚合分块置信度，≥0.72 为 high，≥0.45 且 <0.72 为 medium，其余为 low。统计判别覆盖至少一半的字符、存在模型与统计分歧，或全文不足 120 个非空白字符时，主检测置信度为 low
- `score_label` 按分数区间映射为 `AI Generated`（≥70）、`Mixed`（≥40 且 <70）或 `Human Written`（<40）。若最终置信度为 low，`label` 返回 `Insufficient Evidence`，`assessment_status` 为 `insufficient_evidence`。
- `high_risk_chunks`：`ai_score ≥ 65` 的 chunk id 列表（用于正式文体的复核条件）
- `metrics.burstiness` 为句长波动统计，`metrics.perplexity` 和 `metrics.nll` 仅在全文测量成功时有值。`metrics.binoculars` 当前为 `null`。
- `segments` 与兼容字段 `sentences` 均按分块展示文本位置对应的风险，热力级别为 1–10
- `vocab` 展示重复词，供定位表达模式时参考

### 统计特征（`features.py`）

真实计算的特征：`char_count`、`sentence_count`、`avg_sentence_length`、`sentence_length_std`、`burstiness`（变异系数）、`lexical_diversity`、`repeated_ngram_ratio`（中文 4-gram / 英文词 3-gram / mixed 取高）、`punctuation_density`、`connector_density`、`paragraph_length_variance`、`detail_signal_count`、`digit_density`、`list_line_ratio`、`suspicious_terms`。
