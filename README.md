# 求职助手 Agent

上传简历 + 粘贴岗位 JD → 匹配度分析（规则 + 大模型）→ 模拟面试 + 评分报告（开发中）。

技术栈：Python 3.12 · FastAPI · OpenAI 兼容接口（默认智谱 GLM-4.7-Flash，可切 DeepSeek）· SQLite · pytest

## 快速开始

```bash
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. 配置 Key（.env 不会进 git）
copy .env.example .env        # 然后用记事本填入 LLM_API_KEY

# 3. 启动后端
uvicorn app.main:app --reload --port 8000

# 4. 导入面试题库到向量库（首次会下载 bge-small-zh 模型约 100MB）
python -m scripts.ingest_questions

# 5. 可选：跑 RAG 评测（对比 BM25 / 向量 / 混合）
python -m scripts.eval_rag

# 6. 跑测试
pytest
```

启动后访问：

| 地址 | 说明 |
|---|---|
| http://localhost:8000/ | 匹配分析单页：上传简历 → 贴 JD → 匹配分析 |
| http://localhost:8000/interview.html | 模拟面试聊天页：选简历/JD 面试、实时工具调用、面试报告 |
| http://localhost:8000/docs | 中文接口文档（可在线发送请求） |
| http://localhost:8000/api/health | 健康检查（看 LLM 是否已配置） |

## 已有功能（第 1 周）

- **简历解析**：上传 .txt / .md / .pdf 或粘贴文本 → LLM 解析为结构化 JSON（基本信息、教育、实习、项目、技能、证书），失败带错误反馈自动重试
- **JD 解析**：粘贴 JD 原文 → 提取必备技能、加分项、职责、年限、学历
- **匹配分析**：
  - 规则层：必备/加分技能覆盖率（英文词边界匹配、容忍空格与大小写、中文子串匹配）
  - 模型层：LLM 输出评分、总体评价、匹配点、缺口、改写建议，强制引用原文作为依据
  - 综合分 = 规则分 × 40% + 模型分 × 60%
- **面试题库 RAG**：
  - 143 道面试题（后端/通用为主，含前端/测试/数据方向），字段含题目、评分要点、参考答案、岗位标签、难度
  - 检索：BM25（自实现，中文二元组）+ 向量检索（bge-small-zh-v1.5 + ChromaDB），加权融合 0.6/0.4，支持岗位标签过滤
  - 评测：25 条口语化查询，Recall@3 —— BM25 80.0% / 向量 80.0% / 混合 88.0%，MRR@5 混合 0.793
  - 接入面试 Agent：`search_questions` 工具，出题与打分前先检索题目，`key_points` 作为评分要点
- **中文界面**：前端单页 + 中文接口文档 + 中文错误提示（含参数校验）
- **LLM 适配层**：Provider 抽象，支持 OpenAI 兼容接口；智谱模型自动关闭思考模式；429 限流 / 超时自动等待重试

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
├── main.py              # FastAPI 入口：CORS、路由、静态前端挂载
├── config.py            # 配置（.env）
├── schemas.py           # Pydantic 数据模型（简历、JD、匹配分析）
├── llm/client.py        # LLM Provider 抽象 + OpenAI 兼容实现
├── parsers/
│   ├── common.py        # JSON 清洗、Schema 校验、失败反馈重试、限流等待
│   ├── resume_parser.py # 简历文本提取 + 结构化解析
│   └── jd_parser.py     # JD 结构化解析
├── services/            # resume_service / job_service / match_service
├── api/                 # resumes / jds / match / docs(中文文档页) / errors(中文报错)
├── db/                  # SQLAlchemy 模型与会话（SQLite）
├── agent/               # ReAct 循环、工具集、面试官提示词
├── rag/                 # 面试题库 RAG：bm25 / embedder / vector_store / retriever / pipeline
└── parsers/
frontend/index.html      # 匹配分析单页（纯中文、无外部依赖）
frontend/interview.html  # 模拟面试聊天页
scripts/                 # 题库入库、RAG 评测
testdata/                # 样例简历/JD、面试题库（143 题）、RAG 评测集
tests/                   # pytest（全部使用假 LLM / 内存数据库，不消耗额度）
```
