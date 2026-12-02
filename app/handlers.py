"""Обработчики сообщений: /start, голосовые, fallback."""

from __future__ import annotations

import asyncio
import logging
import traceback

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction, ParseMode
from aiogram.filters import CommandStart
from aiogram.types import Message
from openai import AsyncOpenAI, APITimeoutError, OpenAIError

from app.config import Settings
from app.services import (
    EMPTY_SPEECH_USER_MESSAGE,
    EmptySpeechError,
    process_voice_message,
    split_for_telegram,
)

logger = logging.getLogger(__name__)

router = Router(name="voice_estate")


def _format_duration(seconds: int) -> str:
    """Человекочитаемый лимит: «120 секунд (2 мин)»."""
    if seconds >= 60 and seconds % 60 == 0:
        minutes = seconds // 60
        return f"{seconds} секунд ({minutes} мин)"
    return f"{seconds} секунд"


def setup_handlers(
    dp_router: Router,
    settings: Settings,
    openai_client: AsyncOpenAI,
) -> None:
    """Подключить хендлеры и пробросить зависимости через замыкание."""

    @dp_router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        await message.answer(
            "🏠 <b>VoiceEstate</b> — голосовой помощник риелтора в Алматы.\n\n"
            "Отправьте голосовое после показа: адрес/ЖК, площадь, этаж, "
            "ремонт, плюсы/минусы, цена в тенге.\n\n"
            "Я верну 3 текста:\n"
            "📸 пост для Instagram\n"
            "🏢 объявление для Krisha.kz\n"
            "💬 сообщение клиенту в WhatsApp / Telegram\n\n"
            f"⏱ Голосовое — до <b>{_format_duration(settings.max_voice_duration_sec)}</b>, "
            f"файл — до "
            f"<b>{settings.max_voice_file_bytes // (1024 * 1024)}</b> МБ.",
            parse_mode=ParseMode.HTML,
        )

    @dp_router.message(F.voice)
    async def handle_voice(message: Message, bot: Bot) -> None:
        voice = message.voice
        if voice is None:
            return

        if voice.duration > settings.max_voice_duration_sec:
            await message.answer(
                f"🎙 Голосовое слишком длинное "
                f"({voice.duration} сек).\n"
                f"Запишите, пожалуйста, короче — "
                f"до {_format_duration(settings.max_voice_duration_sec)}.",
                parse_mode=ParseMode.HTML,
            )
            return

        if (
            voice.file_size is not None
            and voice.file_size > settings.max_voice_file_bytes
        ):
            max_mb = settings.max_voice_file_bytes / (1024 * 1024)
            await message.answer(
                f"🎙 Файл слишком большой "
                f"({voice.file_size / (1024 * 1024):.1f} МБ).\n"
                f"Отправьте голосовое до {max_mb:.0f} МБ — "
                f"короче запись обычно помогает.",
                parse_mode=ParseMode.HTML,
            )
            return

        # Сразу показываем, что бот занят — без тишины для пользователя
        await bot.send_chat_action(message.chat.id, ChatAction.TYPING)
        status = await message.answer(
            "Слушаю... Обрабатываю голосовое...",
            parse_mode=ParseMode.HTML,
        )
        typing_task = asyncio.create_task(
            _keep_typing(bot, message.chat.id),
        )

        try:
            result = await process_voice_message(
                bot=bot,
                client=openai_client,
                settings=settings,
                file_id=voice.file_id,
            )
            chunks = split_for_telegram(result)

            await _deliver_result(status, message, chunks[0])
            for chunk in chunks[1:]:
                await _deliver_result(status, message, chunk, prefer_edit=False)

        except EmptySpeechError:
            logger.warning("Речь не распознана — LLM не вызывали")
            await _safe_error_reply(
                status,
                message,
                EMPTY_SPEECH_USER_MESSAGE,
            )
        except APITimeoutError:
            logger.error("Таймаут OpenAI:\n%s", traceback.format_exc())
            await _safe_error_reply(
                status,
                message,
                "⚠️ OpenAI слишком долго отвечает. "
                "Попробуйте ещё раз чуть позже.",
            )
        except OpenAIError:
            logger.error("Ошибка OpenAI API:\n%s", traceback.format_exc())
            await _safe_error_reply(
                status,
                message,
                "⚠️ Не удалось обработать голосовое через OpenAI. "
                "Проверьте ключ API или попробуйте чуть позже.",
            )
        except Exception:
            logger.error(
                "Сбой пайплайна VoiceEstate:\n%s",
                traceback.format_exc(),
            )
            await _safe_error_reply(
                status,
                message,
                "⚠️ Что-то пошло не так при обработке голосового. "
                "Попробуйте ещё раз или запишите сообщение заново.",
            )
        finally:
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass

    @dp_router.message()
    async def fallback(message: Message) -> None:
        await message.answer(
            "Отправьте <b>голосовое сообщение</b> с описанием объекта "
            "после показа — и я подготовлю 3 маркетинговых текста.",
            parse_mode=ParseMode.HTML,
        )


async def _keep_typing(bot: Bot, chat_id: int, interval_sec: float = 4.0) -> None:
    """Пока идёт обработка — периодически показываем «печатает…»."""
    try:
        while True:
            await bot.send_chat_action(chat_id, ChatAction.TYPING)
            await asyncio.sleep(interval_sec)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("Не удалось обновить typing", exc_info=True)


async def _deliver_result(
    status: Message,
    original: Message,
    text: str,
    *,
    prefer_edit: bool = True,
) -> None:
    """
    Доставить готовый текст пользователю.
    Сначала пробуем edit статуса (HTML → plain), иначе — новое сообщение.
    Так тексты не теряются, даже если правка статуса не удалась.
    """
    if prefer_edit:
        if await _try_edit(status, text, parse_mode=ParseMode.HTML):
            return
        if await _try_edit(status, text, parse_mode=None):
            return
        logger.warning("Не удалось отредактировать статус — шлю новым сообщением")

    if await _try_answer(original, text, parse_mode=ParseMode.HTML):
        return
    await _try_answer(original, text, parse_mode=None)


async def _try_edit(
    message: Message,
    text: str,
    *,
    parse_mode: ParseMode | None,
) -> bool:
    try:
        await message.edit_text(text, parse_mode=parse_mode)
        return True
    except Exception:
        return False


async def _try_answer(
    message: Message,
    text: str,
    *,
    parse_mode: ParseMode | None,
) -> bool:
    try:
        await message.answer(text, parse_mode=parse_mode)
        return True
    except Exception:
        logger.exception("Не удалось отправить сообщение пользователю")
        return False


async def _safe_error_reply(
    status: Message,
    original: Message,
    text: str,
) -> None:
    """Обновить статус или отправить новое сообщение об ошибке."""
    if await _try_edit(status, text, parse_mode=ParseMode.HTML):
        return
    if await _try_edit(status, text, parse_mode=None):
        return
    await _try_answer(original, text, parse_mode=ParseMode.HTML)
