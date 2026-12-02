"""
VoiceEstate — голосовой помощник риелтора (Алматы).
Точка входа: инициализация бота, OpenAI и диспетчера.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from openai import AsyncOpenAI

from app.config import get_settings
from app.handlers import router, setup_handlers


def setup_logging() -> None:
    """Простой логгер в консоль."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
    )


async def main() -> None:
    setup_logging()
    logger = logging.getLogger("voice_estate")

    settings = get_settings()
    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    openai_client = AsyncOpenAI(
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_sec,
    )


    dp = Dispatcher()
    setup_handlers(router, settings, openai_client)
    dp.include_router(router)

    logger.info(
        "VoiceEstate запущен. Модель: %s, лимит голосового: %s сек",
        settings.openai_model,
        settings.max_voice_duration_sec,
    )

    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()
        await openai_client.close()


if __name__ == "__main__":
    asyncio.run(main())
