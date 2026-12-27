"""应用配置：从 .env 读取，统一由 settings 访问。"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

PLACEHOLDER_KEY = "your_deepseek_api_key_here"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_provider: str = "openai_compatible"  # openai_compatible | claude
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    # 智谱 GLM-4.7-Flash 等模型默认开启思考模式，耗时长且费 token；设为 true 可关闭
    llm_disable_thinking: bool = True
    # 单次 LLM 请求的超时秒数（免费模型高峰期可能较慢）
    llm_timeout_seconds: float = 120.0

    # 应用
    app_name: str = "Job Agent"
    debug: bool = True
    database_url: str = "sqlite:///./job_agent.db"

    # RAG / 面试题库
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "auto"  # auto | cpu | cuda
    chroma_dir: str = "data/chroma"
    question_bank_path: str = "testdata/question_bank.jsonl"
    # 重排序（CrossEncoder）：对混合检索的召回结果二次精排
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_enabled: bool = True
    reranker_weight: float = 0.5  # 最终分 = (1-w)*混合分 + w*重排分
    reranker_candidates: int = 8  # 最多对前多少个候选重排（控制耗时）

    @property
    def llm_configured(self) -> bool:
        """Key 是否已真实填写（占位符或空值都视为未配置）。"""
        return bool(self.llm_api_key) and self.llm_api_key != PLACEHOLDER_KEY


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
