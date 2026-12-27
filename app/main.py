"""应用入口：FastAPI 初始化、CORS、路由注册。"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import docs, interviews, jds, match, resumes
from app.api.errors import register_error_handlers
from app.config import settings
from app.db.session import init_db

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
# 第三方库默认会打英文日志（如 HTTP 请求、重试提示），调高到警告级别以保持输出整洁
for _noisy in ("httpx", "httpx2", "openai", "httpcore"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

TAGS_METADATA = [
    {"name": "默认", "description": "健康检查等基础接口"},
    {"name": "简历", "description": "简历上传、解析与查询"},
    {"name": "岗位 JD", "description": "岗位 JD 解析与查询"},
    {"name": "匹配分析", "description": "简历与岗位的匹配度分析"},
    {"name": "模拟面试", "description": "面试会话、流式对话与评分"},
]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not settings.llm_configured:
        logger.warning(
            "LLM_API_KEY 尚未配置（当前为空或仍是占位符）。"
            "请复制 .env.example 为 .env 并填入你的 API Key，"
            "否则调用大模型的接口会失败。"
        )
    else:
        logger.info("LLM 已配置：%s / %s", settings.llm_provider, settings.llm_model)

    logger.info("初始化数据库...")
    init_db()
    logger.info("数据库初始化完成")
    yield


app = FastAPI(
    title="求职助手 Agent",
    description=(
        "上传简历 + 粘贴岗位 JD → 匹配度分析 → 模拟面试 → 评分报告。\n\n"
        "在下方展开任意接口，修改参数后点击「发送请求」即可在线调试。"
    ),
    version="0.1.0",
    lifespan=lifespan,
    openapi_tags=TAGS_METADATA,
    docs_url=None,   # 关闭默认英文 Swagger 文档
    redoc_url=None,  # 关闭默认英文 ReDoc 文档
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_error_handlers(app)

app.include_router(docs.router)  # 中文接口文档页 /docs
app.include_router(resumes.router)
app.include_router(jds.router)
app.include_router(match.router)
app.include_router(interviews.router)


@app.get("/api/health", summary="健康检查", tags=["默认"])
async def health():
    """检查服务是否正常，同时返回 LLM 是否已配置（不泄露 Key 内容）。"""
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_configured": settings.llm_configured,
    }


# 前端单页（必须放在所有路由之后：/api 等路由优先匹配，其余交给静态目录）
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
