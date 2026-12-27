# 求职助手 Agent

上传简历 + 粘贴岗位 JD → 匹配度分析（规则 + 大模型）→ ReAct Agent 模拟面试 → 面试评分报告。

一个从 0 到 1 实现的个人项目：FastAPI 后端 + 纯中文前端，覆盖简历/JD 结构化解析、规则与模型混合打分、ReAct 工具调用 Agent、SSE 流式输出、面试题库 RAG 与检索评测。

技术栈：Python 3.12 · FastAPI · OpenAI 兼容接口（DeepSeek / 智谱 GLM）· SQLite · ChromaDB · sentence-transformers · SSE · pytest

## 功能一览

- **简历解析**：上传 .txt / .md / .pdf 或粘贴文本 → LLM 解析为结构化 JSON（基本信息、教育、实习、项目、技能、证书）；输出不合法时把错误反馈给模型重试
- **JD 解析**：粘贴 JD 原文 → 提取必备技能、加分项、职责、年限、学历
- **匹配分析**
  - 规则层：必备/加分技能覆盖率（英文词边界匹配、容忍空格与大小写、中文子串匹配、去重）
  - 模型层：LLM 输出评分、总体评价、匹配点、缺口、改写建议，强制引用原文作为依据
  - 综合分 = 规则分 × 40% + 模型分 × 60%
- **模拟面试（ReAct Agent）**
  - 5 个工具：`search_text`（检索简历/JD 原文）、`get_resume_section`（读取简历分段）、`search_questions`（检索面试题库）、`score_answer`（回答打分）、`save_note`（记录薄弱点/亮点）
  - ReAct 循环：流式调用 → 工具调用 → 结果回填 → 直到最终回答；最大 6 轮、工具报错回传模型、限流/超时自动等待重试、已输出不重试
  - 每轮回答自动评分并落库；模型漏调 `score_answer` 时由代码兜底补评
  - SSE 事件流：`token` / `tool_call` / `tool_result` / `retry` / `done` / `error`
  - 面试报告：汇总各轮评分与笔记，生成准备度、总体评语、优势、不足、改进计划
- **面试题库 RAG**
  - 143 道面试题（后端/通用为主，含前端/测试/数据方向），字段含题目、评分要点、参考答案、岗位标签、难度
  - 两阶段检索：召回（BM25 自实现中文二元组 + 向量 bge-small-zh-v1.5 + ChromaDB 加权融合 0.6/0.4）→ 重排（bge-reranker-base CrossEncoder 对前 8 个候选二次打分，最终分 = 0.5 融合分 + 0.5 重排分），支持岗位标签过滤
  - 评测：25 条（10 条常规 + 15 条口语化）查询，CPU 运行

    | 模式 | Recall@3 | MRR@5 | 平均耗时 |
    |---|---|---|---|
    | BM25 | 80.0% | 0.723 | 0.4 ms |
    | 向量 | 80.0% | 0.776 | 15.6 ms |
    | 混合（无重排） | 88.0% | 0.793 | 11.6 ms |
    | **混合 + 重排** | **92.0%** | **0.833** | 830.8 ms |

    重排把 Recall@3 从 88% 提到 92%，代价是 CPU 上每次查询约慢 0.8 秒；数据量小、对延迟不敏感的场景值得开启（可通过 `RERANKER_ENABLED=false` 关闭）

- **中文界面**：匹配分析单页 + 模拟面试聊天页 + 中文接口文档 + 中文参数校验错误
- **LLM 适配层**：Provider 抽象，OpenAI 兼容实现；智谱模型自动关闭思考模式（按模型名判断）；429/超时/连接错误按指数等待重试
- **测试**：108 个 pytest 用例，全部使用假 LLM / 内存数据库，不消耗 API 额度

## 系统架构

```mermaid
flowchart LR
    subgraph FE[前端 纯中文单页]
        A["index.html 匹配分析"]
        B["interview.html 模拟面试聊天"]
    end

    FE -->|HTTP / SSE| API

    subgraph API[FastAPI 接口层]
        R["/api/resumes /api/jds /api/match"]
        I["/api/interviews /messages(SSE) /report"]
        D["/docs 中文文档页"]
    end

    API --> SVC[业务层 services]
    SVC --> AGENT[ReAct Agent 循环]
    SVC --> RAG[题库 RAG 混合检索]
    SVC --> PARSE[简历/JD 解析器]

    AGENT --> TOOLS[工具集 search_text / get_resume_section / search_questions / score_answer / save_note]
    TOOLS --> RAG
    TOOLS --> LLM[LLM Provider 抽象]
    PARSE --> LLM
    SVC --> LLM

    RAG --> BM25[BM25 索引]
    RAG --> VEC["bge-small-zh + ChromaDB"]
    SVC --> DB[(SQLite)]
    LLM --> EXT[DeepSeek / 智谱 GLM API]
```

**一次面试对话的流程**：前端 POST 消息 → `interview_service.stream_turn` 落库用户消息、组装「系统提示词 + 历史」→ `run_agent` 流式调模型 → 模型决定调用工具（检索题库 / 检索简历原文 / 打分 / 记笔记）→ 工具结果回填 → 下一轮 → 输出最终回答 → 持久化回答、评分、笔记；前端边收 SSE 边渲染。

## 快速开始

```bash
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
.venv\Scripts\activate        # Windows；Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置 Key（.env 已被 .gitignore 忽略，不会提交）
copy .env.example .env        # 然后用记事本填入 LLM_API_KEY

# 3. 导入面试题库到向量库（首次会下载 bge-small-zh 模型约 100MB）
python -m scripts.ingest_questions

# 4. 启动后端
uvicorn app.main:app --reload --port 8000

# 5. 可选：跑 RAG 评测、跑测试
python -m scripts.eval_rag
pytest
```

> Windows 用户也可以直接双击项目根目录的 `start.bat`（启动服务）或 `start-interview.bat`（启动并打开模拟面试页），保持弹窗不关即可；按 `Ctrl+C` 或关闭窗口停止服务。

启动后访问：

| 地址 | 说明 |
|---|---|
| http://localhost:8000/ | 匹配分析单页：上传简历 → 贴 JD → 匹配分析 |
| http://localhost:8000/interview.html | 模拟面试聊天页：选简历/JD 面试、实时工具调用、面试报告 |
| http://localhost:8000/docs | 中文接口文档（可在线发送请求） |
| http://localhost:8000/api/health | 健康检查（看 LLM 是否已配置） |

### 5 分钟演示步骤

1. 打开 `/` → 上传 `testdata/sample_resume.md` → 粘贴 `testdata/sample_jd.md` 全文 → 点「开始匹配分析」，看评分、技能覆盖率、匹配点/缺口/建议。
2. 打开 `/interview.html` → 选择刚创建的简历和 JD → 「开始面试」，得到开场问题。
3. 用一段自我介绍回答 → 观察文字逐字输出、工具调用状态（`search_questions`、`score_answer`、`save_note`）由黄变绿。
4. 继续回答 2~3 轮 → 点「生成面试报告」，看综合分、准备度、优势、不足、改进计划。
5. 左侧「面试记录」可回放历史面试与评分。

### Docker（未在本机实际构建验证）

本机未安装 Docker，`Dockerfile` 按常规写法提供、**尚未实际 `docker build` 验证**，首次使用可能需要根据网络情况调整：

```bash
docker build -t job-agent .

# 首次运行：--env-file 传入 .env；持久化 /app/data（SQLite 与向量库）
docker run --rm --env-file .env -p 8000:8000 -v job-agent-data:/app/data job-agent \
  sh -c "python -m scripts.ingest_questions && uvicorn app.main:app --host 0.0.0.0 --port 8000"
```

## 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查 |
| POST | `/api/resumes/upload` | 上传简历文件（.txt / .md / .pdf） |
| POST | `/api/resumes` | 提交简历文本（JSON） |
| GET | `/api/resumes`、`/api/resumes/{id}` | 列表 / 详情 |
| DELETE | `/api/resumes/{id}` | 删除 |
| POST | `/api/jds/raw` | 粘贴 JD 原文（纯文本，推荐） |
| POST | `/api/jds` | 创建 JD（JSON） |
| GET | `/api/jds`、`/api/jds/{id}` | 列表 / 详情 |
| DELETE | `/api/jds/{id}` | 删除 |
| POST | `/api/match` | 匹配分析 `{resume_id, jd_id}` |
| POST | `/api/interviews` | 创建模拟面试 `{resume_id, jd_id}`，返回开场问题 |
| POST | `/api/interviews/{id}/messages` | 发送面试回答，SSE 流式返回（token/tool_call/tool_result/retry/done/error） |
| GET | `/api/interviews`、`/api/interviews/{id}` | 面试列表 / 详情（消息、评分、笔记） |
| GET | `/api/interviews/{id}/report` | 生成面试报告 |
| DELETE | `/api/interviews/{id}` | 删除面试会话 |

## 目录结构

```
app/
├── main.py              # FastAPI 入口：CORS、路由、异常处理、静态前端挂载
├── config.py            # 配置（.env）
├── schemas.py           # Pydantic 数据模型（简历、JD、匹配分析、面试报告）
├── llm/client.py        # LLM Provider 抽象 + OpenAI 兼容实现 + 错误分类/友好提示
├── parsers/
│   ├── common.py        # JSON 清洗、Schema 校验、失败反馈重试、限流等待
│   ├── resume_parser.py # 简历文本提取 + 结构化解析
│   └── jd_parser.py     # JD 结构化解析
├── services/            # resume / job / match / interview 业务层
├── api/                 # resumes / jds / match / interviews / docs(中文文档页) / errors(中文报错)
├── db/                  # SQLAlchemy 模型与会话（SQLite）
├── agent/
│   ├── loop.py          # ReAct 循环 + SSE 事件
│   ├── tools.py         # 5 个工具 + ToolContext + 统一执行入口
│   └── prompts.py       # 面试官系统提示词
├── rag/                 # 面试题库 RAG：bm25 / embedder / vector_store / retriever / pipeline
└── context/             # （预留）
frontend/index.html      # 匹配分析单页（纯中文、无外部依赖）
frontend/interview.html  # 模拟面试聊天页
scripts/                 # 题库入库、RAG 评测
testdata/                # 样例简历/JD、面试题库（143 题）、RAG 评测集
tests/                   # pytest（假 LLM / 内存数据库，不消耗额度）
```

## 已知限制与后续规划

- **SQLite 单机**：适合个人演示，多人并发写入需要换 PostgreSQL
- **SSE 断线**：客户端中途断开时本轮回答可能来不及落库（未做断点续传）
- **RAG 召回**：口语化查询仍有 2/25 未命中，可尝试更大 embedding 模型或更多训练数据
- **测试数据**：143 道题由 AI 生成初稿整理，题目与参考答案建议人工复核
- **Dockerfile 未实机验证**（本机无 Docker）
- **后续**：语音面试、简历改写对比、多岗位题库方向扩展、Docker Compose 一键起
