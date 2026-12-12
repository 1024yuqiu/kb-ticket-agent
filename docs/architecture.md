# 架构设计说明

本文说明 kb-ticket-agent 的目录布局、分层职责、10 个 MCP 工具的落点、工单状态机规则，以及后续各阶段往哪里填实现。演示环境，数据全合成。

## 1. 技术选型

| 项 | 选择 | 理由 |
|---|---|---|
| 语言 | Python ≥ 3.11 | RAG、LLM 调用、MCP SDK 生态最全；单机可跑 |
| MCP | 官方 Python SDK（`mcp`，FastMCP） | 工具定义即函数签名 + docstring，参数结构自动生成；支持 stdio / SSE / streamable-http 三种传输 |
| 工单与审计库 | 标准库 `sqlite3` | 零部署；部分唯一索引、CHECK 约束、`BEGIN IMMEDIATE` 足够表达去重与流转一致性；不引 ORM，SQL 直接可读 |
| Web 演示台 | Starlette + Uvicorn + 单个 HTML | 两者已是 MCP SDK 的依赖，不新增依赖；页面无需构建链 |
| 配置 | 环境变量 + 可选 `.env`，自写约 20 行解析 | 不为读几个键引 python-dotenv |
| 测试 | 标准库 `unittest` + 冒烟脚本 | 不引 pytest，`python -m unittest` 即可跑 |
| 向量库（向量检索与问答阶段） | SQLite 表 `kb_chunks`（块原文 + float32 向量 BLOB），余弦相似度在本进程内用标准库计算 | 单机、单文件、可一键重灌；十几篇文档只有一百多块，全量比对是毫秒到几十毫秒级，不需要向量库或数值框架 |
| 向量端点（向量检索与问答阶段） | 兼容 OpenAI `/embeddings` 接口的服务，用 `httpx`（MCP SDK 已带）调用 | 端点、密钥、模型名只来自配置，代码里不写死 |

直接依赖是 `mcp`、`starlette`、`uvicorn`、`httpx`（都随 `mcp` 已装，没有新增安装项）。

## 2. 目录布局

```
kb-ticket-agent/
├─ pyproject.toml            # 包定义、依赖、命令入口 kbta-mcp / kbta-web
├─ .env.example              # 配置示例（只有假值）
├─ README.md
├─ docs/
│  ├─ architecture.md        # 本文
│  └─ pitfalls.md            # 踩坑记录
├─ scripts/
│  ├─ build_index.py         # 一键构建文档向量索引：切分 → 调向量端点 → 写 kb_chunks（幂等）
│  ├─ smoke_test.py          # 冒烟自检：起真实 MCP 服务子进程，按客户端身份调工具
│  └─ seed_demo.py           # 一键灌演示数据：登记 12 篇文档 + 经工单服务建 7 张示例工单（幂等）
├─ tests/                    # 单元测试（状态机穷举、工单服务、配置）
└─ src/kbta/
   ├─ config.py              # 配置加载（环境变量 > .env > 默认值）
   ├─ clock.py               # 时钟抽象（真实时钟 / 手动时钟，催办与升级阶段的加速时钟接这里）
   ├─ placeholder.py         # 接口桩统一占位结果
   ├─ web/                   # 【演示台层】Web 两页
   │  ├─ app.py              #   托管页面、健康检查、只读接口 /api/tickets /api/docs（全 GET，无写路径）
   │  └─ static/             #   index.html + qa.js 问答页（真实问答）、board.html + board.js 工单看板、style.css；无外部资源
   ├─ agent/                 # 【Agent 层】
   │  ├─ qa_agent.py         #   问答 Agent：检索 + 拒答判定 + 带引用生成（向量检索与问答阶段）
   │  ├─ ticket_steward.py   #   工单管家：查单播报、去重挂单（工单闭环阶段）；催办、升级（催办与升级阶段）
   │  └─ classifier.py       #   初步分类器（工单闭环阶段）
   ├─ mcp_server/            # 【MCP 工具层】
   │  ├─ server.py           #   组装 FastMCP、注册工具、按配置选传输启动
   │  ├─ tools_kb.py         #   kb_* 三个工具
   │  └─ tools_ticket.py     #   ticket_* 七个工具
   ├─ tickets/               # 工单域（工单骨架阶段真实实现）
   │  ├─ state_machine.py    #   状态枚举、合法流转表、判定函数（纯逻辑）
   │  ├─ normalize.py        #   问题归一化，生成去重键
   │  ├─ errors.py           #   业务错误及稳定 error_code
   │  └─ service.py          #   TicketService：建单 / 查单 / 列表 / 更新 / 去重查询
   ├─ kb/                    # 知识库域
   │  ├─ doc_index.py        #   文档索引登记：扫描 corpus/，登记元信息与正文路径到 kb_documents
   │  ├─ chunker.py          #   按标题结构切块，带文档编号、章节路径、块序号
   │  ├─ embedding.py        #   向量端点客户端（批量、重试）与向量编码、余弦相似度
   │  ├─ indexer.py          #   索引构建：切分 + 向量化 + 幂等写 kb_chunks
   │  └─ retriever.py        #   kb_search（向量检索）与 kb_get_doc（取整篇或某一块）
   └─ data/                  # 【数据层】
      └─ db.py               #   SQLite 建表（tickets / ticket_events / audit_log / kb_documents / kb_chunks）、连接、写事务
```

运行期产物（不入库）：`data/kbta.db`（演示库：文档索引、工单、审计、调用链）、`data/eval-run.db`（评测专用库，每次评测重建）。`KBTA_LOG_DIR`（`logs/`）是预留键，当前不写文件，调用链与审计都在 SQLite 里。

评测收口阶段新增：`eval/dataset.json`（评测题集）、`src/kbta/evaluation/`（题集加载、计分、报告渲染、运行器）、`scripts/run_eval.py`（一条命令复跑）、`results/`（评测报告，入库）、演示台 `/scorecard` 成绩单页。

## 3. 分层职责与交互

```
 浏览器演示台 ──HTTP──▶ web/app.py ──MCP 客户端──┐
                                                ▼
 任意 MCP 客户端 ──stdio / HTTP──▶ mcp_server（10 个工具）
                                     │
                     ┌───────────────┼────────────────┐
                     ▼               ▼                ▼
               agent/qa_agent   agent/ticket_steward  tickets/service
                     │               │                ▲
                     ▼               └──（调用）───────┘
                kb/retriever                          │
                     │                                ▼
                     ▼                          data/db.py
         向量端点 + kb_chunks（向量检索与问答）      SQLite：tickets / ticket_events / audit_log
```

- **演示台层**：只做展示与触发。工单骨架阶段的看板为只读，直接调用工单服务 `TicketService` 的 `list_tickets` / `get_ticket` 取数（不碰 SQL、不提供写接口）；这是对「演示页只经 MCP 调用」的工单骨架阶段临时偏离，后续阶段加 `/api/mcp` 转发后改走 MCP 工具，保证与外部 MCP 客户端同一套工具。
- **MCP 工具层**：薄封装。负责参数结构（由函数签名生成）、docstring 说明、把业务错误转成 `{ok: false, error_code, message}` 结构化结果。不写业务规则。
- **Agent 层**：业务编排。问答 Agent 决定答还是拒；工单管家决定挂单、播报、催办、升级（定时器 + 规则，不必全用 LLM）；分类器给新单打分类。
- **领域层（tickets / kb）**：工单状态机与持久化规则、检索。工单的一切合法性判定集中在 `tickets/`，工单管家和工具层都不能绕过它改状态。
- **数据层**：表结构、连接与事务；库层约束（CHECK、部分唯一索引）兜住应用层的漏判。

工具返回约定：成功 `ok: true` 加业务字段；业务失败 `ok: false` + `error_code` + 中文 `message`（Agent 可读懂原因后调整）；接口桩 `ok: false` + `placeholder: true` + `error_code: "NOT_IMPLEMENTED"` + `planned_phase`，其余字段与正式结构同形但为空，调用方不会把占位误当成功。

## 4. 10 个 MCP 工具的落点

| 工具 | 注册位置 | 实现位置 | 工单骨架阶段状态 | 接实现的阶段 |
|---|---|---|---|---|
| kb_search | mcp_server/tools_kb.py | kb/retriever.py `search` | **真实实现**（向量检索） | 向量检索与问答阶段第 1 单；后续加关键词召回与拒答阈值 |
| kb_get_doc | mcp_server/tools_kb.py | kb/retriever.py `get_doc` | **真实实现** | 向量检索与问答阶段第 1 单 |
| kb_answer | mcp_server/tools_kb.py | agent/qa_agent.py `answer` | **真实实现**（检索 + 拒答 + 带引用生成） | 向量检索与问答阶段第 2 单 |
| ticket_create | mcp_server/tools_ticket.py | tickets/service.py `create_ticket` | **真实实现** | 工单闭环阶段：未给分类时自动分类；拒答建单由 agent/desk.py 调用 |
| ticket_get | mcp_server/tools_ticket.py | tickets/service.py `get_ticket` | **真实实现** | — |
| ticket_list | mcp_server/tools_ticket.py | tickets/service.py `list_tickets` | **真实实现** | — |
| ticket_update | mcp_server/tools_ticket.py | tickets/service.py `update_ticket` | **真实实现** | — |
| ticket_query_by_user | mcp_server/tools_ticket.py | agent/ticket_steward.py `query_status` | **真实实现** | 工单闭环 |
| ticket_takeover | mcp_server/tools_ticket.py | tickets/service.py `takeover` | **真实实现** | 工单闭环阶段新增 |
| ticket_close | mcp_server/tools_ticket.py | tickets/service.py `close_ticket` | **真实实现** | 工单闭环阶段新增 |
| ticket_remind | mcp_server/tools_ticket.py | tickets/service.py `remind_ticket`（节流在服务层） | **真实实现** | 催办与升级 |
| ticket_escalate | mcp_server/tools_ticket.py | tickets/service.py `escalate_ticket` | **真实实现** | 催办与升级 |
| trace_replay | mcp_server/tools_ticket.py | trace.py `TraceRecorder.replay` | **真实实现** | 催办与升级阶段新增 |

工单闭环阶段起 `kb_answer` 经 agent/desk.py `ServiceDesk.ask`：去重判定 → （已人工接管则不调问答）→ qa_agent.answer（三层闸原样）→ 拒答则建单或挂单。催办、升级口径见 tickets/policy.py 模块说明（逐条对应 corpus/12），自动巡检在 agent/ticket_steward.py `sweep`，由 runtime.py 的后台线程定时调用（MCP 服务与演示台各起一个，`KBTA_SWEEP_INTERVAL_SECONDS=0` 关闭）。演示时钟 clock.py `DemoClock` 锚点存库表 demo_clock，两个进程共用。库结构版本 4：tickets 加 refusal_reason / top_score / trace_id / human_takeover / taken_over_by / taken_over_at，audit_log 加 trace_id，新增 traces、trace_log、notifications、demo_clock，旧库打开时自动补列。

参数与任务书第 4 章一致；在表中参数之外加了少量可选参数，均有默认值，不影响按表调用：

- `ticket_create`：`source`（refusal / user_request / manual），区分拒答转单、用户主动报障、手工建单，工单闭环阶段的「用户主动转人工」需要它。
- `ticket_list`：`open_only`、`limit`。`open_only` 是去重和看板都要用的「未关闭」过滤。
- `ticket_update`：`assignee`（处理人）、`actor`（操作人，进时间线与审计）。表中「状态流转、处理记录」对应 `to_status`、`note`。
- `kb_search`：返回的每条结果除文档名、片段、相似度外，还带 `rank`、`doc_id`、`doc_no`（文件编号）、`chunk_id`、`section`（章节路径）。
- `kb_get_doc`：可选参数 `chunk_idx`（块序号，从 0 起），不填返回整篇，填了只返回那一块。`doc_id` 写 `doc-03`，也容忍 `03` / `3`。

## 5. 工单状态机

### 状态

| 代码 | 中文名 | 含义 |
|---|---|---|
| new | 新建 | 刚建单，待分派 |
| in_progress | 处理中 | 处理人已接手 |
| pending_info | 待补充 | 等提问人补充信息 |
| resolved | 已解决 | 处理人给出解决，等提问人确认 |
| closed | 已关闭 | 终态 |
| escalated | 已升级 | 超时或人工升级，交上级角色 |

工具入参里状态写英文代码或中文名都可以。

### 流转图

```mermaid
stateDiagram-v2
    [*] --> new
    new --> in_progress
    in_progress --> pending_info
    pending_info --> in_progress : 提问人已补充
    pending_info --> resolved
    in_progress --> resolved
    resolved --> closed : 提问人确认
    resolved --> in_progress : 提问人反馈未解决（重开）
    closed --> [*]

    new --> escalated
    in_progress --> escalated
    pending_info --> escalated
    resolved --> escalated
    escalated --> in_progress : 上级接手
    escalated --> resolved
```

### 合法性规则

1. 合法流转只认 `tickets/state_machine.py` 的 `TRANSITIONS` 表（13 条边，见上图），不在表里的一律拒绝。
2. 原地流转（如已升级 → 已升级）拒绝，原因「工单已处于「X」，无需流转」。
3. 已关闭是终态：任何流转都拒绝；只追加处理记录或改处理人也拒绝（`TICKET_CLOSED`）。问题复发应新建工单，关单后同一问题允许重新建单。
4. 任一未关闭状态都可升级；已升级只能回处理中或直接已解决，不能跳过「已解决」直接关闭，保证每张单关闭前都有人给出解决。
5. 拒绝时返回 `ILLEGAL_TRANSITION`，`message` 写明「从哪到哪不允许」以及当前状态能去哪些状态；业务数据回滚，不进时间线，另记一条 `outcome=rejected` 审计。
6. 时间点字段随流转写入：首次进入处理中写 `first_response_at`（之后不覆盖，用于算首次响应时长）；进入已解决 / 已关闭 / 已升级分别写 `resolved_at` / `closed_at` / `escalated_at`（取最近一次）。
7. 流转到已升级时 `escalation_level` 加 1，时间线记 `escalated` 事件。催办与升级阶段的 `ticket_escalate` 走同一条服务层路径，再加优先级上调与通知上级，所以无论从 `ticket_update` 还是 `ticket_escalate` 升级，升级字段口径一致。
8. 可选参数传空串视同未提供（大模型调工具时常把可选参数填成 `""`）；处理人与原值相同且没有别的改动时是无变化更新：不改库、不刷新 `updated_at`，只记一条审计。

主线以外补的两条回边：待补充 → 处理中（补充完继续处理）、已解决 → 处理中（提问人说没解决）。没有回边时这两种日常情况只能关单重建，时间线会断。

### 一致性

- 更新在 `BEGIN IMMEDIATE` 写事务里「读当前状态 → 判定 → 写」，事务开始即持写锁，判定与写入之间不会有别的写者改状态；`UPDATE ... WHERE status = 当前状态` 再做一层防御。
- 业务改动、时间线事件、成功审计在同一事务提交，要么全有要么全无；提交本身失败也回滚。
- 被拒绝的写操作回滚后另起事务补记审计；补记失败（如库被长时间锁住）只写错误日志，调用方仍拿到原始的业务错误，不会被「database is locked」盖掉。
- 查单（详情 + 时间线）在同一读事务里完成，两者来自同一快照。
- 库开 WAL 模式，读写互不阻塞。新库首次打开时，切 WAL 和建表都放在加锁路径里，多个连接同时初始化也只建一次（见踩坑流水第 4 条）。

## 6. 数据设计

### tickets（工单表）

| 字段 | 说明 |
|---|---|
| id / ticket_id | 内部序号 / 对外工单号 `TK-000001`（由序号生成，一键重置后从 1 重新编号） |
| requester | 提问人 |
| question / question_key | 原问题（原样保存）/ 归一化问题键（去重用） |
| retrieval_log | 已尝试的检索记录，JSON 数组，原样保存 kb_answer 给的检索结果 |
| category | 初步分类，缺省「未分类」 |
| source | refusal / user_request / manual |
| status / priority / assignee | 状态（CHECK 约束）/ 优先级 normal·high·urgent / 处理人（NULL = 待分派） |
| remind_count / last_reminded_at / escalation_level | 催办次数、最近催办时间、升级级数（催办与升级阶段的节流与升级用，工单骨架阶段先建好免迁移） |
| created_at / updated_at / first_response_at / resolved_at / closed_at / escalated_at | 时间线关键时间点，UTC ISO-8601 |

### ticket_events（时间线）

给人看的业务事件：created / status_changed / note / assigned / follow_up（工单闭环阶段追问）/ reminded（催办与升级）/ escalated（催办与升级），带 from/to 状态、操作人、内容、时间。`ticket_get` 按发生顺序返回。

### audit_log（审计表）

每次写类工具调用一条：时间、操作人、动作、工单号、结果（ok / rejected / error）、参数 JSON、说明或拒绝原因。被拒绝的调用也记，用来回答「谁在什么时候试图做什么、为什么没成」。读操作不记审计；问答的调用链日志（检索结果、模型输入输出、token、耗时）另存，催办与升级阶段补全。

### kb_documents（文档索引登记表，库结构版本 2 新增）

一篇文档一行：doc_id（`doc-NN`，取文件名数字前缀）、title、file_name、path（相对仓库根目录）、issuer、doc_no、version、effective_date、size_bytes、content_sha256、registered_at。工单骨架阶段只登记元信息与正文路径，`scripts/seed_demo.py` 整表替换式登记；向量检索与问答阶段的检索索引据 `content_sha256` 判断文档是否变更。旧的版本 1 库打开时自动补建该表。

### kb_chunks（文档块与向量表，库结构版本 3 新增）

一块一行，由 `scripts/build_index.py` 写入：`chunk_id`（`doc-03#02`，文档编号 + 块序号）、`doc_id`、`doc_no`（文件编号）、`doc_title`、`file_name`、`chunk_idx`（文档内序号，从 0 起）、`section_path`（章节路径，如「打印机与扫描设备使用说明 > 六、常见问题」）、`content`（块原文，Markdown 原样）、`embed_sha256`（送嵌文本哈希）、`model`（向量模型名）、`dim`（维度）、`embedding`（小端 float32 BLOB）、`indexed_at`。`(doc_id, chunk_idx)` 唯一。旧的版本 1、2 库打开时自动补建该表。

已知限制：操作人 `actor` 由调用方自报，没有身份校验。演示环境只有三个演示角色、默认 stdio 本机接入，可以接受；如果开放 HTTP 传输给外部客户端，需改为由会话身份决定操作人。

## 7. 防重复建单的数据层基础

- **同一问题的口径（工单骨架阶段）**：同一提问人，问题文本经 NFKC 全半角统一、大小写统一、去掉空白与句读类标点后相同，即为同一问题（`tickets/normalize.py`）。会改变含义的符号保留：数字之间的小数点（「1.5 万」≠「15 万」），以及 `# % @ & _`（「C#」≠「C」）。提问人按账号标识精确比较（只去两端空白、不做大小写合并），默认提问人来自统一的演示账号。
- **已裁定（不再列为待确认项）**：
  1. 问题归一化规则：去掉空白与句读类标点，保留数字之间的小数点和 `# % @ & _` 等符号。因此「1.5万」与「15万」、「C#」与「C」视为不同问题。
  2. 提问人标识按大小写敏感的精确比较。演示数据统一走同一套账号口径，不做大小写合并。
- **唯一性约束**：部分唯一索引 `ux_tickets_open_question ON tickets(requester, question_key) WHERE status <> 'closed'`。含义：未关闭的单里，同一提问人同一问题键最多一张；已关闭的不占位，所以关单后可重新建单。已升级、已解决都算未关闭。
- **查询能力**：`TicketService.find_open_ticket(requester, question)` 返回既有未关闭单；`ticket_list(requester=..., open_only=true)` 列出该提问人所有未关闭单。
- **建单行为**：`ticket_create` 在写事务内先查既有单，命中则返回 `DUPLICATE_OPEN_TICKET` 和 `existing_ticket_id`，不建新单；查与插之间若有并发写入，库层唯一索引报冲突，同样转成该错误。
- **工单闭环阶段接什么**：工单管家在建单前调用 `find_open_ticket`，命中则写一条 follow_up 事件挂到原单（「用户主动转人工」同理在原单上标记），不再走到重复建单错误。语义层面的「同一问题」（改写、近义）在归一化键之上加判定，判定结果仍落到原单号上，库层约束不变。

## 7.5 文档索引与向量检索（向量检索与问答阶段第 1 单）

当前主用向量端点为 Colab 自建 bge-m3 服务，详见 README「向量端点：Colab 自建 bge-m3（当前主用）」一节。


- **切分**（`kb/chunker.py`）：按 Markdown 标题结构切，一个标题下的正文是一块；三级标题继续往章节路径后接；第一个二级标题之前的文档信息表单独成块。单块超过 600 字时按空行分段再贪心合并，表格被切开时每块都带表头。切分只看标题与长度，不看内容语义。
- **送嵌文本**：「章节路径 + 换行 + 块原文」。库里 `content` 存的是纯原文，章节路径单独存。
- **构建**（`scripts/build_index.py`，`kb/indexer.py`）：切分 → 对比库里已有块（送嵌文本哈希与模型都没变就沿用旧向量）→ 只对新增或变动的块调端点 → 在一个写事务里落库。端点中途失败时库保持原样。重复执行结果不变；`--force` 全部重新向量化；模型换了则全部重新向量化。日志只打印文档数、块数、模型名、维度与新向量化块数，不打印端点地址与密钥。
- **检索**（`kb/retriever.py`）：把 query 送端点得查询向量，与全部块向量算余弦相似度，按相似度降序取 top-k（1 到 20）。索引模型与当前配置的 `KBTA_EMBED_MODEL` 不一致、或维度不符时返回 `INDEX_MODEL_MISMATCH`，不拿不同空间的向量硬比。`score` 是纯余弦相似度，`kb_search` 本身不设拒答阈值，拒答判定在 `kb_answer`（见 7.6）。
- **错误码**：`INVALID_ARGUMENT`、`INDEX_NOT_BUILT`、`INDEX_MODEL_MISMATCH`、`EMBED_UNAVAILABLE`（向量端点不可用或拒绝）、`DOC_NOT_FOUND`、`CHUNK_NOT_FOUND`。
- **取文**：`kb_get_doc` 整篇直接读 `corpus/` 原文件（不依赖索引），按块读 `kb_chunks`。

## 7.6 带出处问答与拒答（向量检索与问答阶段第 2 单）

- **代码**：`agent/llm.py`（问答模型客户端，OpenAI `/chat/completions` 形状，重试 5xx/429/网络错误，错误信息不带密钥）、`agent/qa_agent.py`（流程）。MCP 工具 `kb_answer` 与演示台 `POST /api/ask` 调同一个 `qa_agent.answer`。
- **流程**：参数校验（问题 1 到 200 字）→ `retriever.search`（top-k，`KBTA_QA_TOP_K`）→ 最高分低于 `KBTA_QA_MIN_SCORE` 则拒答且不调模型 → 达阈值的块按排名编号 `[1]..[n]` 连同文档名、章节路径、块编号喂给模型 → 按回答里实际出现的有效 `[n]` 生成 `citations`（`ref` 与回答中的编号一致）。
- **拒答三种情形**：低于阈值；模型回复 `NO_ANSWER`；回答无有效出处标注。拒答时 `ok=true, answered=false, answer="知识库中没有找到相关内容"`，`refusal_reason` 写原因，`retrieval_log` 仍返回，供工单闭环阶段拒答后建单原样带入。
- **错误**：向量端点或问答模型不可用时返回 `ok=false` 与 `EMBED_UNAVAILABLE` / `LLM_UNAVAILABLE`，不降级成无出处回答。
- **阈值与依据**：默认 0.55（bge-m3 余弦相似度）。已知应答类探针 top-1 为 0.69–0.77；索引内跨文档块两两相似度的中位数 0.55、P90 0.64。阈值取在应答探针下方、无关内容典型水平处。库外问题的相似度分布需端点在线实测后复核；换向量模型必须重新标定。
## 7.7 评测（评测收口阶段）

- **题集**：`eval/dataset.json`，60 道有答案题（12 篇各 5 道，标注答案要点与应命中文档；11 道「不该转单」对照题）+ 20 道文档外题。题集带版本号与 changelog，修正题目时升版本并留原版本的运行结果。
- **运行器**（`evaluation/runner.py`）：自检端点（维度、探针差距、问答模型可调用）→ 新建 `data/eval-run.db` 并重新向量化全部块 → 逐题调 `ServiceDesk.ask`（即 `kb_answer`）→ 作答题交 LLM 裁判逐条判定要点 → `evaluation/scoring.py` 汇总 → `evaluation/report.py` 写 `results/eval-report.md|json` 并刷新 README 数字表。
- **口径**：见 `evaluation/scoring.py` 模块说明；判定参数（阈值、top-k、三层闸、去重口径）评测时一律不改。
- **成本单价**：`scoring.PRICING`，按接口返回的实际服务模型取价，没有登记单价的模型直接报错，不估。

## 8. 配置约定

`src/kbta/config.py` 的 `load_settings()` 读取顺序：进程环境变量 > 仓库根目录 `.env` > 默认值。全部键见 `.env.example`，相对路径以仓库根目录为基准；`.env` 带不带 BOM 都能读。端口、倍率（须为大于 0 的有限数）、传输方式非法时抛 `ConfigError` 并说明哪个键、什么值。模型端点与密钥走 `.env` 配置（见 `.env.example`），也可用同名环境变量覆盖；`Settings` 的 repr 不显示密钥。

向量检索用三个键：`KBTA_EMBED_BASE_URL`（写到 `/v1` 之类的前缀，程序补 `/embeddings`；写成完整的 `/embeddings` 地址也行）、`KBTA_EMBED_API_KEY`、`KBTA_EMBED_MODEL`。三项齐全 `Settings.embed_configured` 才为真，缺项时建索引与检索报「向量端点未配置」。对话模型用 `KBTA_LLM_BASE_URL` / `KBTA_LLM_API_KEY` / `KBTA_LLM_MODEL`，后续单使用。

可选调优：`KBTA_EMBED_TIMEOUT`（单次请求超时秒数，可小数，默认 60）与 `KBTA_EMBED_BATCH_SIZE`（每批条数，默认 16）。慢端点（如 Colab CPU 自建服务）可调大超时、调小批量，示例 timeout=300、batch=8；非数字或 ≤0 启动时报配置错误。

## 9. 运行

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -e .
copy .env.example .env                           # 填入向量端点三项（KBTA_EMBED_*）
.venv\Scripts\python.exe scripts\build_index.py   # 构建文档向量索引（可重复执行）
.venv\Scripts\python.exe -m kbta.mcp_server      # 启动 MCP 服务（默认 stdio）
.venv\Scripts\python.exe -m kbta.web             # 启动演示台空架子，默认 http://127.0.0.1:8080
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe scripts\smoke_test.py   # 冒烟自检，退出码 0 为全部通过
```

## 10. 后续各阶段往哪里填

| 阶段 | 填在哪里 | 要点 |
|---|---|---|
| 工单骨架后续单 | `corpus/`（已建）、`web/static/`、`web/app.py`、`scripts/seed_demo.py`（已建） | 12 篇合成文档；看板页（工单骨架阶段读 TicketService，后续改走 MCP）；一键灌数据脚本；演示台加 `/api/mcp` 转发 |
| 向量检索与问答 | `kb/`（导入、切分、索引、检索）、`agent/qa_agent.py`、`data/`（向量表） | 第 1 单已完成切分、向量索引、`kb_search` 与 `kb_get_doc`；第 2 单完成 `kb_answer`（拒答阈值写进配置并记录来源，不许为演示放宽）与问答页接真；关键词召回尚未做 |
| 工单闭环 | `agent/ticket_steward.py`（`query_by_user`、去重挂单、转人工）、`agent/classifier.py`、`tickets/service.py` 加 follow_up 写入 | 自动建单 = kb_answer 拒答 → 分类 → 去重查询 → 建单或挂单 |
| 催办与升级 | `agent/ticket_steward.py`（`remind`、`escalate`、定时器）、`clock.py`（加速时钟）、调用链日志、一键重置 | 节流依赖 `remind_count` / `last_reminded_at`；升级经 `TicketService` 按状态机流转到 escalated 并上调优先级 |
| 评测收口（已完成） | `eval/dataset.json`、`src/kbta/evaluation/`、`scripts/run_eval.py`、`results/eval-report.md` 与 `.json`、`web/static/scorecard.*` | 数字三处同源：评测报告、README 数字表、成绩单面板都用 `eval-report.json` 里 headline 的同一批字符串 |
