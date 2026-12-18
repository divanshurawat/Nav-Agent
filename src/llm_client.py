import os
from openai import OpenAI


class LLMClient:
    """Unified LLM adapter supporting OpenAI-compatible endpoints and local Ollama."""

    def __init__(self):
        provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        if provider == "ollama":
            base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
            api_key = os.getenv("LLM_API_KEY", "ollama")
            model = os.getenv("LLM_MODEL", "qwen3:0.6b")
        else:
            base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
            api_key = os.getenv("LLM_API_KEY", "")
            model = os.getenv("LLM_MODEL", "gpt-4o-mini")

        if not api_key:
            raise RuntimeError("LLM_API_KEY is missing in environment configuration.")

        self.provider = provider
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)

    def chat(self, messages: list[dict], tools: list[dict]):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.1,
        )
        return response.choices[0].message