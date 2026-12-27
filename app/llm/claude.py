"""Claude Provider 占位（暂不启用）。

以后要接入 Claude 时：
1. pip install anthropic
2. 在本文件实现 ClaudeProvider（complete / stream 两个方法）
3. 在 app/llm/client.py 的 get_provider() 里按 settings.llm_provider == "claude" 返回它
"""
