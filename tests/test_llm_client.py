import asyncio
from types import SimpleNamespace

from app.llm.client import OpenAICompatibleProvider


class _FakeCompletions:
    def __init__(self):
        self.last_params = None

    async def create(self, **params):
        self.last_params = params
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="你好", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )


def _provider(base_url, disable_thinking=True, model="glm-4.7-flash"):
    p = OpenAICompatibleProvider(
        api_key="test-key",
        base_url=base_url,
        model=model,
        disable_thinking=disable_thinking,
    )
    fake = _FakeCompletions()
    p._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return p, fake


def test_zhipu_disables_thinking_by_default():
    p, fake = _provider("https://open.bigmodel.cn/api/paas/v4")
    asyncio.run(p.complete([{"role": "user", "content": "hi"}]))
    assert fake.last_params["extra_body"] == {"thinking": {"type": "disabled"}}


def test_zhipu_can_keep_thinking_enabled():
    p, fake = _provider("https://open.bigmodel.cn/api/paas/v4", disable_thinking=False)
    asyncio.run(p.complete([{"role": "user", "content": "hi"}]))
    assert "extra_body" not in fake.last_params


def test_zhipu_old_model_does_not_get_thinking_param():
    p, fake = _provider("https://open.bigmodel.cn/api/paas/v4", model="glm-4-flash-250414")
    asyncio.run(p.complete([{"role": "user", "content": "hi"}]))
    assert "extra_body" not in fake.last_params


def test_deepseek_does_not_send_thinking_param():
    p, fake = _provider("https://api.deepseek.com", model="deepseek-chat")
    asyncio.run(p.complete([{"role": "user", "content": "hi"}]))
    assert "extra_body" not in fake.last_params
