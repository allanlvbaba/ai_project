# 尚硅谷「AI 智教」项目综合学习指南

> 一个基于 **大模型 Agent + 知识图谱（Neo4j）** 的在线教育智能客服系统。
> 用户用自然语言提问（如"Java 课程有哪些章节"），系统通过 Agent 自动生成 Cypher 查询知识图谱并回答。
> 本指南基于 `3.代码` 目录的实际源码梳理，可直接对照学习。

---

## 一、项目定位与价值

| 维度 | 说明 |
|------|------|
| **是什么** | 在线教育平台的智能问答客服，对接课程/章节/视频/试卷/知识点/用户行为数据 |
| **核心能力** | 自然语言 → 知识图谱查询 → 自然语言回答（NL2Cypher） |
| **技术亮点** | LangGraph Agent + 工具调用、Cypher 自校验闭环、实体对齐、知识体系自动构建、流式输出 |
| **学习价值** | 完整覆盖"大模型应用开发"的工程化全链路：离线数据工程 + 在线推理服务 |

项目分**两条主线**，务必先建立这个认知：
- 🟢 **在线服务**（`backend` + `agent`）：FastAPI 接收问题 → Agent 调工具查 Neo4j → 流式回复
- 🔵 **离线数据工程**（`datasync`）：MySQL 源数据 → UIE 抽知识点 → 实体对齐 → 向量索引 → 灌入 Neo4j

---

## 二、技术栈一览

| 层 | 技术 | 用途 |
|----|------|------|
| Web 框架 | FastAPI + Uvicorn + Starlette | HTTP 服务、流式响应、Session |
| 大模型 | DeepSeek（deepseek-chat） | Agent 推理、Cypher 生成与校验 |
| Agent 框架 | LangChain + LangGraph | Agent 编排、工具调用、多轮记忆 |
| 知识图谱 | Neo4j 5.x + APOC | 图存储、`apoc.meta.data` 读 schema |
| 向量库 | ChromaDB（PersistentClient） | 实体检索、实体对齐兜底 |
| 嵌入模型 | bge-base-zh-v1.5（SentenceTransformer） | 文本向量化 |
| 实体抽取 | UIE（PyTorch 版，`uie_pytorch`） | 从课程文本抽"知识点" |
| 关系库 | MySQL | 源业务数据 + `entity_mapping` 同义词表 |
| 机器学习 | scikit-learn（DBSCAN） | 知识点聚类对齐 |

---

## 三、整体架构

### 在线问答架构

```mermaid
flowchart TD
    A["浏览器 index.html"] -->|"POST /chat {message}"| B["FastAPI app.py"]
    B -->|"维护 session_id"| C["ChatService.chat"]
    C --> D["Agent（LangGraph create_agent）<br/>system_prompt 内嵌 neo4j_schema"]
    D --> E1["entity_alignment 实体对齐工具"]
    D --> E2["check_syntax_error Cypher校验工具"]
    D --> E3["neo4j_query 查询工具"]
    E1 --> F1["EntityAlignment 同义词表+向量"]
    E2 --> F2["DeepSeek 结构化输出"]
    E3 --> F3["Neo4j driver execute_query"]
    D --> G["流式 yield → 前端逐字渲染"]
```

### 离线数据架构

```mermaid
flowchart TD
    A[/"data/edu.sql"/] --> B[("MySQL smart_edu")]
    B --> C1["课程/章节/视频"]
    B --> C2["试卷/试题"]
    B --> C3["用户行为"]
    C1 --> D["data_cleaning 清洗"]
    C2 --> D
    D --> E["entity_extract<br/>UIE 抽知识点"]
    E --> F["entity_alignment<br/>DBSCAN 聚类对齐 → 标准词"]
    F --> G["vector_indexing<br/>ChromaDB 向量索引"]
    G --> H["import_course_data_to_neo4j"]
    H --> I["自动派生 先修/包含/相关 关系"]
    H --> J[("Neo4j 知识图谱")]
    I --> J
    C3 -. 用户行为单独入图 .-> J
```

---

## 四、目录结构

```
3.代码/
├── .env                         # DEEPSEEK_API_KEY 等环境变量
├── data/
│   ├── edu.sql                  # 课程源数据（MySQL 导入用）
│   ├── doccano_ext.jsonl        # UIE 微调标注样本
│   └── vectorstore/             # ChromaDB 持久化目录
├── pretrained/ 或 D:\my_models  # bge 嵌入模型权重
├── finetuned/checkpoint/model_best  # UIE 微调权重（知识点抽取）
├── uie_pytorch/                 # UIE 的 PyTorch 推理实现
└── src/
    ├── configuration/           # 配置中心
    │   ├── config.py            # MySQL/Neo4j/路径/开关
    │   └── dependency.py        # 模块级单例（driver/schema/embedding）
    ├── backend/                 # 在线服务
    │   ├── app.py               # FastAPI 入口
    │   ├── chat_service.py      # ChatService（agent 编排 + 流式）
    │   ├── schemas.py           # Question/Answer
    │   └── templates/           # 前端页面（index.html）
    ├── agent/                   # 智能体
    │   ├── __init__.py          # get_agent() —— 组装 agent
    │   ├── tools_def.py         # 3 个工具实现
    │   ├── prompts.py           # 系统提示词
    │   └── schema.py            # pydantic 参数/输出模型
    └── datasync/                # 离线数据工程
        ├── data_prepare.py      # 数据管道主流程（DataPipeline）
        ├── entity_alignment.py  # 实体对齐 + 向量索引
        ├── entity_extractor_model_base.py  # UIE 封装
        └── db_utils.py          # MySQLReader / Neo4jWriter 工具类
```

---

## 五、核心模块详解

### 5.1 configuration（配置中心）

- `config.py`：集中管理 MySQL/Neo4j 连接、路径（ROOT_DIR/模型/向量库）、两个关键开关
  - `AGENT_WITH_MEMORY`：是否开启多轮记忆
  - `AGENT_STREAM_OUTPUT`：是否流式输出
- `dependency.py`：**模块级单例**，import 时即创建（这是为什么启动慢、且连不上库会直接崩在 import 阶段）
  - `neo4j_driver`：Neo4j 连接
  - `neo4j_schema`：`Neo4jGraph(...).get_schema`（依赖 APOC）
  - `embedding_model`：bge 嵌入模型

### 5.2 backend（在线服务）

- `app.py`
  - `GET /`：重定向到静态页 `/static/index.html`
  - `POST /chat`：核心问答接口，用 session 维护会话 ID，返回 `StreamingResponse`（`text/plain` 流）
- `chat_service.py` → `ChatService`
  - `__init__`：初始化 embeddings + Neo4jGraph + agent
  - `chat(user_query, session_id)`：根据 `AGENT_STREAM_OUTPUT` 走流式（`agent.stream(stream_mode="messages")`）或非流式
- 前端 `index.html`：用 `fetch` + `ReadableStream` 逐块读取并渲染 Markdown（marked.js + DOMPurify）

### 5.3 agent（智能体，本项目灵魂）

#### 5.3.1 Agent 组装（`agent/__init__.py:16` `get_agent`）
```python
agent = create_agent(
    model=ChatDeepSeek(model="deepseek-chat"),
    tools=[neo4j_query_tool, check_syntax_tool, entity_alignment_tool],
    checkpointer=InMemorySaver(),          # 多轮记忆
    system_prompt=major_agent_system_prompt_template.format(neo4j_schema=neo4j_schema)
)
```
> 关键点：**把整个 Neo4j schema 塞进 system prompt**，让 LLM 知道图里有哪些标签/关系/属性，才能生成合法 Cypher。

#### 5.3.2 三大工具（`agent/tools_def.py`）

| 工具 | 作用 | 实现要点 |
|------|------|----------|
| `entity_alignment` | 实体对齐（如 "JAVA"→"Java基础"） | 调 `EntityAlignment`：先查同义词表，miss 则向量检索 |
| `check_syntax_error` | Cypher 语法/结构校验 | DeepSeek + `with_structured_output`，返回是否合法 + 修改建议 |
| `neo4j_query` | 执行 Cypher | `driver.execute_query` |

#### 5.3.3 工作流（`prompts.py` 主 prompt 定义了 6 步）
1. **意图判断**：修改类操作直接拒绝，查询类才执行（安全护栏）
2. **实体对齐**：提取实体 → 调对齐工具映射到图谱标准词
3. **Cypher 生成**：结合 schema 生成查询语句
4. **语法校验**：调校验工具，按反馈循环修正直到无误
5. **执行查询**：调 neo4j_query
6. **组织回复**：以易懂方式返回

### 5.4 datasync（离线数据工程，本项目深度所在）

`data_prepare.py` 的 `DataPipeline` 采用**链式调用**风格（每个方法 `return self`）：

```python
(DataPipeline()
    .query_course_data_from_mysql()   # 1. 取数
    .data_cleaning()                  # 2. 清洗
    .entity_extract(eemodel, ["知识点"])  # 3. UIE 抽取
    .entity_alignment()               # 4. 知识点对齐
    .vector_indexing()                # 5. 向量索引
    .import_course_data_to_neo4j())   # 6. 入图
```

各阶段：
- **取数**：多表 JOIN 查出 课程/章节/视频/试卷/试题、用户行为
- **清洗** `_standardize_text`：去 HTML 标签、全角转半角、合并空格、小写
- **知识点抽取** `entity_extract`：用微调 UIE 从「课程介绍」「章节名」抽"知识点"
- **知识点对齐** `entity_alignment`（见 5.4.1，重点）
- **向量索引** `vector_indexing`：10 类实体（category/subject/course/chapter/video/paper/question/3种concept）写入 ChromaDB
- **入图** `import_course_data_to_neo4j`：MERGE 节点与关系，并**自动派生知识体系关系**（见 5.4.2）

#### 5.4.1 实体对齐算法（`entity_alignment.py:27`，本项目最有技术含量的一段）
目标：把"同义但写法不同"的知识点统一到标准词（如 `JAVA基础`/`Java 基础`/`java基础` → 标准词）。

- **向量化**：bge 把知识点编码
- **聚类**：DBSCAN（`eps=0.15, metric=cosine`）把相似知识点聚成一簇
- **选标准词**：每簇选**出现频率最高**的词作为标准词
- **增量更新**：新知识点先聚类选临时标准词，再与旧标准词算相似度（阈值 0.85），命中则用旧词，否则当新词
- 结果写入 MySQL `entity_mapping`（synonym → std_name）

> 在线对齐（`EntityAlignment` 类）：先查 `entity_mapping`（已审核同义词），miss 才走向量检索，命中后回写——**缓存优先，向量兜底**。

#### 5.4.2 知识体系自动派生（`data_prepare.py:493-527`）
图谱导入后，用 Cypher 模式匹配自动生成三种知识点关系：
- **先修 NEED**：同一课程里，后章节的知识点 → 依赖 → 前章节知识点
- **包含 BELONG**：章节级知识点 → 属于 → 课程级知识点
- **相关 RELATED**：同一试卷不同试题的知识点互为相关

> 这一步是"图谱推理"的体现——不是人工标注，而是用图结构模式自动发现知识间的关联。

### 5.5 uie_pytorch（实体抽取模型）
- `uie_predictor.py`：`UIEPredictor` 封装 UIE（百度提出的通用信息抽取模型），支持 PyTorch / ONNX 后端
- 项目用**微调后**的 UIE（`finetuned/checkpoint/model_best`）专门抽取"知识点"实体
- 微调数据来自 `data/doccano_ext.jsonl`（人工标注）

---

## 六、知识图谱 Schema

```mermaid
graph LR
    COU(["Course 课程"]) -->|BELONG 归属链| SUB(["Subject 学科"])
    SUB -->|BELONG| CAT(["Category 分类"])
    CHA(["Chapter 章节"]) -->|BELONG| COU
    VID(["Video 视频"]) -->|BELONG| CHA
    PAP(["Paper 试卷"]) -->|BELONG| COU
    QUE(["Question 试题"]) -->|BELONG| PAP
    COU -->|HAVE 拥有| TCH(["Teacher 教师"])
    COU -->|HAVE| PRI(["Price 价格"])
    COU -->|HAVE 知识点挂载| CON((("Concept 知识点")))
    CHA -->|HAVE| CON
    QUE -->|HAVE| CON
    CON -->|NEED 先修| CON
    CON -->|BELONG 包含| CON
    CON -->|RELATED 相关| CON
    USR(["User 用户"]) -->|FAVOR| COU
    USR -->|ANSWER| QUE
    USR -->|WATCH| CHA
```

---

## 七、关键技术点拆解（学习重点）

### ① LangGraph Agent + Tool Calling
- `create_agent` 把 LLM、工具、记忆、system prompt 组装成可流式调用的 agent
- Agent **自主决定**何时调哪个工具、调几次（ReAct 思路）
- `checkpointer=InMemorySaver()` + `thread_id=session_id` 实现**按会话隔离的多轮记忆**

### ② NL2Cypher + 自校验闭环
- 把图谱 schema 注入 prompt → LLM 生成 Cypher
- `check_syntax_error` 工具形成"生成→校验→修正"闭环，降低 Cypher 出错率
- **这是 GraphRAG / NL2GQL 的典型范式**，可迁移到其他图数据库问答场景

### ③ 实体对齐：离线聚类 + 在线检索
- 离线用 DBSCAN 聚类建标准词表（解决"一词多写"）
- 在线用"同义词表 + 向量检索"两级匹配（缓存优先、向量兜底）
- 体现"先离线沉淀、再在线加速"的工程思路

### ④ 流式输出
- 后端 `StreamingResponse` + `agent.stream(stream_mode="messages")` 逐 token 产出
- 前端 `fetch` + `getReader()` 逐块读取、增量渲染 Markdown
- 解决大模型"等很久才出字"的体验问题

### ⑤ 安全护栏
- system prompt 第 1 步明确"修改类操作立即拒绝"——防止用户通过自然语言篡改数据库

---

## 八、环境与运行（含实战踩坑）

### 运行前置
| 组件 | 要求 |
|------|------|
| Python | `D:\devEnv\12_anaconda`（base 环境） |
| numpy | **必须 1.26.4**（sklearn/pandas/pyarrow 是按 1.x ABI 编译，装 2.x 会崩） |
| Neo4j | 社区版 5.26.9，需手动装 APOC core jar + 配 `dbms.security.procedures.unrestricted=apoc.*` |
| MySQL | 8.x，root 密码与 `config.py` 一致 |
| bge 模型 | 本地权重（用户放 `D:\my_models\bge-base-zh-v1.5`） |
| UIE 权重 | `finetuned/checkpoint/model_best`（课程资料包提供） |
| DeepSeek | 项目根 `.env` 里配 `DEEPSEEK_API_KEY` |
| GPU | **无 NVIDIA 显卡时，所有 `device="cuda"/"gpu"` 改成 CPU** |

### 两条启动命令
```bash
# 1. 离线数据准备（首次或数据更新时跑）
cd src/datasync
python data_prepare.py
#   ⚠️ 运行目录必须是 src/datasync（相对导入）
#   ⚠️ data_prepare.py 和 db_utils.py 里的 device 要改成 cpu

# 2. 在线服务（日常启动）
cd src/backend
set PYTHONPATH=<项目根>\src     # 或 PyCharm 把 src 标 Sources Root
python app.py
#   访问 http://localhost:8000
```

### 常见坑（已验证）
1. `No module named 'configuration'` → 运行目录/sys.path 没配对
2. NumPy ABI 冲突 → 降级 `numpy==1.26.4`
3. `apoc.meta.data not found` → Neo4j 没装 APOC 或没重启
4. `Torch not compiled with CUDA` → device 没改 cpu
5. 前端 `/api/chat 404` → 浏览器缓存旧页面，Ctrl+Shift+R 强刷
6. 启动卡在 import → 多半是 Neo4j/MySQL 连接或 APOC 问题（dependency.py 模块级即连接）

---

## 九、建议学习路径

**第一阶段：跑起来看效果（1 天）**
1. 配好环境，启动 app.py，问几个问题感受 Agent 问答
2. 看 `prompts.py` 理解 Agent 被要求怎么做

**第二阶段：理解在线链路（2-3 天）**
3. 精读 `backend/app.py` → `chat_service.py` → `agent/__init__.py`
4. 精读 `agent/tools_def.py`，理解 3 个工具各自做什么
5. 调试：在工具函数里打断点，观察 Agent 一次问答调用了哪些工具、传了什么参数

**第三阶段：理解离线数据工程（3-4 天，难点）**
6. 跑通 `data_prepare.py`，看每一步打印
7. 精读 `entity_alignment.py` 的 DBSCAN 聚类对齐逻辑（最值得学）
8. 理解 `import_course_data_to_neo4j` 如何用 Cypher 自动派生知识体系关系

**第四阶段：迁移与扩展（持续）**
9. 换成自己的数据集（改 MySQL 源 + 图谱 schema + prompt）
10. 换 LLM（通义千问/GLM，改 base_url + model）
11. 优化：向量检索改混合检索、Agent 加更多工具、记忆持久化到 Redis

---

## 十、扩展思考与优化方向

| 方向 | 现状 | 可优化 |
|------|------|--------|
| 记忆 | `InMemorySaver`（重启丢失） | 换 Redis/Postgres checkpointer 持久化 |
| 实体检索 | ChromaDB 向量 | 引入 Neo4j 全文+向量混合检索（代码里 `hybrid_search_query` 已有雏形） |
| Cypher 校验 | LLM 校验（有幻觉风险） | 增加"执行计划校验"或 `EXPLAIN` 预检 |
| 安全 | prompt 护栏 + 只读查询 | Cypher 白名单、参数化、限流 |
| 评估 | 无 | 建立问答测试集，评测 Cypher 准确率/回答满意度 |
| 数据更新 | 全量重跑 data_prepare | 改为增量更新（entity_alignment 已支持增量思路） |
| 成本 | 每次问答多次调 DeepSeek | 缓存常见问题、schema 精简、小模型做意图判断 |

---

## 附：一句话总结各模块

- **configuration**：配置与全局单例，启动时即建连接
- **backend**：FastAPI 外壳，Session + 流式
- **agent**：大脑，DeepSeek + 3 工具 + 6 步工作流
- **datasync**：造血，MySQL→UIE→对齐→向量→Neo4j
- **uie_pytorch**：抽知识点的眼睛

> 学完这个项目，你掌握的是**"大模型 + 知识图谱"应用的全栈工程能力**——这是当前企业级 AI 应用最主流、最缺人的方向之一。
