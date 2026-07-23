# AI 智教 · 大模型智能教育客服

> 基于 **大模型 Agent + 知识图谱（Neo4j）** 的在线教育智能问答系统。
> 用户用自然语言提问（如「Java 课程有哪些章节」），系统通过 Agent 自动生成 Cypher 查询知识图谱并流式回复。

本仓库为课程实战项目源码。模型权重、`.env`、数据库密码等**不入库**，需按下方「快速开始」自行准备。

---

## ✨ 核心功能

- **自然语言问答**：查询课程 / 章节 / 视频 / 试卷 / 知识点
- **NL2Cypher**：Agent 自动把问题转成图查询语句，带语法自校验闭环
- **实体对齐**：离线 DBSCAN 聚类建标准词表 + 在线「同义词表 + 向量检索」两级匹配
- **知识体系自动构建**：用 Cypher 模式匹配派生知识点的「先修 / 包含 / 相关」关系
- **流式输出 + 多轮记忆**：基于 LangGraph，逐 token 回复、按会话隔离记忆

---

## 🧱 技术栈

| 层 | 技术 |
|----|------|
| Web 服务 | FastAPI + Uvicorn |
| 大模型 | DeepSeek（deepseek-chat） |
| Agent | LangChain + LangGraph（工具调用 / 记忆 / 流式） |
| 知识图谱 | Neo4j 5.x + APOC |
| 向量库 | ChromaDB |
| 嵌入模型 | bge-base-zh-v1.5 |
| 实体抽取 | UIE（PyTorch 版） |
| 关系库 | MySQL 8.x |
| 聚类 | scikit-learn（DBSCAN） |

---

## 📐 架构

```mermaid
flowchart TD
    A["浏览器"] -->|"POST /chat"| B["FastAPI"]
    B --> C["ChatService"]
    C --> D["Agent（DeepSeek + LangGraph）"]
    D --> E1["entity_alignment 实体对齐"]
    D --> E2["check_syntax_error Cypher校验"]
    D --> E3["neo4j_query 图查询"]
    E1 --> F1["同义词表 + 向量检索"]
    E2 --> F2["DeepSeek 结构化输出"]
    E3 --> F3[("Neo4j 知识图谱")]
    D --> G["流式回复 → 前端渲染"]
```

> 完整架构、模块详解、数据流、学习路径见 [`src/docs/smart_edu项目综合学习指南.md`](src/docs/smart_edu项目综合学习指南.md)。

---

## 📂 目录结构

```
.
├── .env.example              # 环境变量模板（复制为 .env 后填写）
├── data/
│   ├── edu.sql               # 课程源数据（MySQL 导入用）
│   ├── doccano_ext.jsonl     # UIE 微调标注样本
│   └── vectorstore/          # ChromaDB 持久化（运行时生成，已 gitignore）
├── pretrained/               # 【需自备】bge 等模型权重（已 gitignore）
├── finetuned/checkpoint/     # 【需自备】UIE 微调权重（已 gitignore）
├── uie_pytorch/              # UIE 的 PyTorch 推理实现
└── src/
    ├── configuration/        # 配置中心（config.py / dependency.py）
    ├── backend/              # 在线服务（FastAPI + ChatService）
    ├── agent/                # 智能体（工具 / 提示词 / schema）
    ├── datasync/             # 离线数据工程（MySQL→UIE→对齐→向量→Neo4j）
    └── docs/                 # 项目文档
```

---

## 🚀 快速开始

### 1. 环境与依赖

- **Python 3.12**
- ⚠️ **numpy 必须为 1.26.4**（项目里的 sklearn / pandas / pyarrow 按 numpy 1.x ABI 编译，装 2.x 会启动崩溃）

```bash
pip install numpy==1.26.4
# 其余依赖：fastapi uvicorn langchain langgraph langchain-deepseek langchain-neo4j
# neo4j py2pymysql chromadb sentence-transformers scikit-learn tqdm python-dotenv
```

### 2. 数据库准备

**MySQL（8.x）**
- 需有 root 权限；密码等连接信息写在 `.env`（见第 4 步）
- 课程数据由 `data_prepare.py` 自动建库导入 `data/edu.sql`，无需手动操作

**Neo4j（社区版 5.x）**
- 需手动安装 **APOC** 插件：把 `apoc-<版本>-core.jar` 放入 `plugins/`，并在 `conf/neo4j.conf` 加：
  ```properties
  dbms.security.procedures.unrestricted=apoc.*
  ```
  随后重启 Neo4j（项目依赖 `apoc.meta.data` 读取 schema）
- 浏览器验证：`RETURN apoc.version()` 能返回版本号即成功

### 3. 模型权重（仓库不含，需自备）

| 权重 | 放置位置 | 获取方式 |
|------|----------|----------|
| `bge-base-zh-v1.5` | `pretrained/bge-base-zh-v1.5/`（或在 `.env` 用 `EMBEDDING_MODEL_PATH` 指定） | HuggingFace / ModelScope 下载 |
| UIE 微调权重 | `finetuned/checkpoint/model_best/` | 课程配套资料包 |

> `uie_pytorch/` 代码已在仓库，无需额外获取。

### 4. 配置环境变量

```bash
cp .env.example .env
```

在 `.env` 中填写：
- `DEEPSEEK_API_KEY` 等 LLM key
- `MYSQL_PASSWORD`、`NEO4J_PASSWORD` 等数据库密码

### 5. 离线数据准备（首次必跑）

```bash
cd src/datasync
python data_prepare.py
```
- ⚠️ 运行目录必须是 `src/datasync`（脚本使用相对导入）
- ⚠️ **无 NVIDIA 显卡时**，确认 `data_prepare.py`、`db_utils.py` 中的 `device` 为 `"cpu"`（`uie_pytorch/uie_predictor.py` 会按此选择推理后端）
- 流程：MySQL 取数 → 清洗 → UIE 抽知识点 → DBSCAN 对齐 → 向量索引 → 导入 Neo4j

### 6. 启动在线服务

```bash
cd src/backend
# Windows
set PYTHONPATH=<项目根>\src
# 或在 PyCharm 中将 src 目录 Mark为 Sources Root
python app.py
```

访问 http://localhost:8000 ，即可自然语言提问。

---

## ⚙️ 关键配置（`.env`）

| 变量 | 说明 |
|------|------|
| `DEEPSEEK_API_KEY` | DeepSeek API 密钥（项目主 LLM） |
| `MYSQL_HOST/PORT/USER/PASSWORD/DATABASE` | MySQL 连接 |
| `NEO4J_URI/USER/PASSWORD` | Neo4j 连接 |
| `EMBEDDING_MODEL_PATH` | bge 模型路径（可选，默认 `pretrained/bge-base-zh-v1.5`） |
| `LANGSMITH_*` | LangSmith 链路追踪（可选） |

---

## ❓ 常见问题

| 现象 | 原因 / 解决 |
|------|-------------|
| `No module named 'configuration'` | 运行目录或 `PYTHONPATH` 未配对（见第 6 步） |
| NumPy `dtype size changed` 崩溃 | numpy 装成了 2.x，降级 `pip install numpy==1.26.4` |
| `apoc.meta.data not found` | Neo4j 未装 APOC 或未重启 |
| `Torch not compiled with CUDA enabled` | device 设成了 gpu，改为 cpu |
| 前端 `/api/chat 404` | 浏览器缓存旧页面，`Ctrl+Shift+R` 强刷 |
| 启动卡在 import 阶段 | 多为 Neo4j/MySQL 连不上或 APOC 缺失（`dependency.py` 在 import 时即连接） |

---

## 📖 更多文档

- [项目综合学习指南](src/docs/smart_edu项目综合学习指南.md) —— 架构、模块详解、数据流、知识点拆解、学习路径

---

## 📝 说明

本项目为学习/教学用途。模型权重、API 密钥、数据库密码均不入库，请勿将 `.env` 提交到 git。
