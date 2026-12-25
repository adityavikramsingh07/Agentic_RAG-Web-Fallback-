"""Connects to a language model. Any service with an OpenAI-style API works, also Ollama."""

import os
import re
from dataclasses import dataclass

import httpx

OLLAMA_URL = "http://localhost:11434/v1"


class ModelError(RuntimeError):
    """The model did not answer. The message is safe to show to the user."""


@dataclass(frozen=True)
class ChatModel:
    base_url: str
    model: str
    api_key: str = ""

    def __call__(self, system: str, user: str) -> str:
        try:
            response = httpx.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
                json={
                    "model": self.model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                },
                timeout=120.0,
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"] or ""
        except httpx.HTTPStatusError as error:
            raise ModelError(f"The model {self.model} answered with error {error.response.status_code}.") from error
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            raise ModelError(f"The model {self.model} could not be reached.") from error
        # Models such as DeepSeek R1 write down their thinking first.
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def choose_model() -> ChatModel | None:
    """The model from the settings, else one from a running Ollama, else None."""
    if model := os.getenv("LLM_MODEL"):
        return ChatModel(os.getenv("LLM_BASE_URL", OLLAMA_URL), model, os.getenv("LLM_API_KEY", ""))
    try:
        found = httpx.get(f"{OLLAMA_URL}/models", timeout=1.0).json()["data"] or []
        names = [row["id"] for row in found if "embed" not in row["id"]]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None
    return ChatModel(OLLAMA_URL, names[0]) if names else None
