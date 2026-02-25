from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(slots=True)
class AppConfig:
    telegram_bot_token: str
    gemini_api_key: str
    gemini_model: str
    gemini_embed_model: str
    data_dir: Path
    default_timezone: str
    default_digest_time: str


def load_config() -> AppConfig:
    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    gemini_embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    data_dir = Path(os.getenv("DATA_DIR", "./data")).expanduser()
    default_timezone = os.getenv("DEFAULT_TIMEZONE", "Europe/Moscow").strip()
    default_digest_time = os.getenv("DEFAULT_DIGEST_TIME", "19:30").strip()

    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")
    if not gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    return AppConfig(
        telegram_bot_token=token,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        gemini_embed_model=gemini_embed_model,
        data_dir=data_dir,
        default_timezone=default_timezone,
        default_digest_time=default_digest_time,
    )
