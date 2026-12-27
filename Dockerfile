# 求职助手 Agent 镜像
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    DATABASE_URL=sqlite:////app/data/job_agent.db

# 先装 CPU 版 torch（体积小很多），再装其余依赖
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY frontend/ ./frontend/
COPY scripts/ ./scripts/
COPY testdata/ ./testdata/
COPY pytest.ini ./

# 数据目录：SQLite 数据库与 Chroma 向量库
RUN mkdir -p /app/data
VOLUME ["/app/data"]

EXPOSE 8000

# 首次运行前需要先构建向量索引（见 README 的 Docker 说明）
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
