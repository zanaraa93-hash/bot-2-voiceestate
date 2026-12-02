"""Конфигурация бота через pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# .env всегда рядом с проектом, даже если бот запущен из другой папки
_PROJECT_DIR = Path(__file__).resolve().parent.parent
_ENV_FILE = _PROJECT_DIR / ".env"


class Settings(BaseSettings):
    """Переменные окружения для VoiceEstate."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    bot_token: str
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"
    # 2 минуты — удобный лимит для риелтора после показа
    max_voice_duration_sec: int = Field(default=120)
    # Telegram Bot API отдаёт файлы до ~20 МБ; Whisper — до 25 МБ
    max_voice_file_bytes: int = Field(default=20 * 1024 * 1024)
    openai_timeout_sec: float = Field(default=90.0)


@lru_cache
def get_settings() -> Settings:
    """Один раз читаем настройки и кэшируем."""
    return Settings()
