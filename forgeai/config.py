"""Runtime configuration for ForgeAI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ForgeConfig:
    """Central configuration loaded from environment variables and CLI overrides."""

    provider: str = os.getenv("LLM_PROVIDER", "openai_compat")
    base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    api_key: str = os.getenv("LLM_API_KEY", "")
    model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
    judge_model: str = os.getenv("LLM_JUDGE_MODEL", "")
    temperature: float = float(os.getenv("FORGEAI_TEMPERATURE", "0.2"))
    max_iterations: int = int(os.getenv("FORGEAI_MAX_ITERATIONS", "3"))
    token_budget: int = int(os.getenv("FORGEAI_TOKEN_BUDGET", "450000"))
    time_budget_sec: int = int(os.getenv("FORGEAI_TIME_BUDGET_SEC", "1500"))
    request_timeout_sec: int = int(os.getenv("FORGEAI_REQUEST_TIMEOUT_SEC", "180"))
    max_retries: int = int(os.getenv("FORGEAI_MAX_RETRIES", "6"))

    def effective_judge_model(self) -> str:
        return self.judge_model.strip() or self.model
