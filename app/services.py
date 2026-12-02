"""Бизнес-логика: скачивание аудио, Whisper, генерация текстов."""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path

from aiogram import Bot
from openai import AsyncOpenAI

from app.config import Settings
from app.prompts import SYSTEM_PROMPT, WHISPER_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

TELEGRAM_MESSAGE_LIMIT = 4096
BLOCK_SEPARATOR = "\n---\n"

# Текст для пользователя при тишине / мусоре от Whisper
EMPTY_SPEECH_USER_MESSAGE = (
    "Не удалось распознать речь. Пожалуйста, запишите голосовое ещё раз, "
    "говорите чётко и ближе к микрофону."
)

# На тишине Whisper часто выдаёт короткий «осмысленный» мусор (16 символов и т.п.)
# Реальной заметке риелтора нужно больше текста и слов.
MIN_TRANSCRIPT_CHARS = 25
MIN_TRANSCRIPT_WORDS = 4

# Типичный мусор Whisper на тишине / коротком шуме (полное совпадение текста)
_GARBAGE_TRANSCRIPTS = {
    ".",
    "..",
    "...",
    "…",
    "♪",
    "музыка",
    "music",
    "thanks for watching",
    "thank you for watching",
    "продолжение следует",
    "субтитры создавал dimatorzok",
    "редактор субтитров",
    "ам",
    "мм",
    "эм",
    "аа",
    "угу",
    "алматы",
    "алматы.",
}

# Фразы, при вхождении в текст считаем мусором (не короткие слова вроде «алматы»)
_GARBAGE_SUBSTRINGS = {
    "thanks for watching",
    "thank you for watching",
    "продолжение следует",
    "субтитры создавал",
    "редактор субтитров",
}

# Слова, которые Whisper любит «слышать» из старого prompt на тишине
_PROMPT_ECHO_WORDS = {
    "алматы",
    "бостандыкский",
    "медеуский",
    "алмалинский",
    "ауэзовский",
    "наурызбайский",
    "жетысуский",
    "турксибский",
    "алатауский",
    "жк",
    "квадратура",
    "санузел",
    "застройщик",
    "тенге",
    "лям",
    "миллионов",
    "черновая",
    "предчистовая",
    "евроремонт",
    "group",
    "rams",
    "базис",
    "bi",
}

# Слово = минимум 2 буквы подряд (кириллица или латиница)
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁёӘәІіҢңҒғҮүҰұҚқӨөҺһ]{2,}")


class EmptySpeechError(ValueError):
    """Расшифровка пустая, слишком короткая или без осмысленных слов."""


def is_meaningful_transcript(text: str) -> bool:
    """
    True только если похоже на реальную речь риелтора:
    достаточно длинно, несколько слов, не мусор Whisper на тишине.
    """
    cleaned = (text or "").strip()
    if len(cleaned) < MIN_TRANSCRIPT_CHARS:
        return False

    lowered = cleaned.lower().strip(" .…!?,-—")
    if lowered in _GARBAGE_TRANSCRIPTS:
        return False
    for junk in _GARBAGE_SUBSTRINGS:
        if junk in cleaned.lower():
            return False

    words = [w.lower() for w in _WORD_RE.findall(cleaned)]
    if len(words) < MIN_TRANSCRIPT_WORDS:
        return False

    # Если все слова — эхо старого Whisper-prompt (Алматы/ЖК/тенге…) — это не речь
    non_echo = [w for w in words if w not in _PROMPT_ECHO_WORDS]
    if not non_echo:
        return False

    return True


async def download_voice_ogg(
    bot: Bot,
    file_id: str,
    *,
    max_bytes: int,
) -> Path:
    """Скачать голосовое во временный .ogg файл."""
    file = await bot.get_file(file_id)
    if not file.file_path:
        raise RuntimeError("Telegram не вернул путь к голосовому файлу.")

    if file.file_size is not None and file.file_size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise RuntimeError(
            f"Голосовой файл слишком большой "
            f"({file.file_size / (1024 * 1024):.1f} МБ). "
            f"Лимит — {max_mb:.0f} МБ."
        )

    tmp = tempfile.NamedTemporaryFile(suffix=".ogg", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    try:
        await bot.download_file(file.file_path, destination=tmp_path)
        return tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


async def transcribe_voice(client: AsyncOpenAI, audio_path: Path) -> str:
    """Распознать речь через Whisper API. Без осмысленного текста — EmptySpeechError."""
    # prompt намеренно пустой: длинный список «Алматы, ЖК…» на тишине
    # заставляет Whisper выдумывать эти слова (баг с 16 символами).
    create_kwargs = {
        "model": "whisper-1",
        "language": "ru",
    }
    if WHISPER_PROMPT.strip():
        create_kwargs["prompt"] = WHISPER_PROMPT

    with audio_path.open("rb") as audio_file:
        result = await client.audio.transcriptions.create(
            file=audio_file,
            **create_kwargs,
        )
    text = (result.text or "").strip()
    logger.info("Whisper сырой текст (%s символов): %r", len(text), text)
    if not is_meaningful_transcript(text):
        logger.warning(
            "Пустая/мусорная расшифровка Whisper (не уходит в LLM): %r",
            text,
        )
        raise EmptySpeechError(EMPTY_SPEECH_USER_MESSAGE)
    return text


async def generate_marketing_texts(
    client: AsyncOpenAI,
    settings: Settings,
    transcript: str,
) -> str:
    """Сгенерировать 3 маркетинговых текста через Chat Completions."""
    completion = await client.chat.completions.create(
        model=settings.openai_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(transcript)},
        ],
    )
    content = completion.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError("Модель вернула пустой ответ.")
    return content.strip()


async def process_voice_message(
    bot: Bot,
    client: AsyncOpenAI,
    settings: Settings,
    file_id: str,
) -> str:
    """Полный пайплайн: скачать → Whisper → LLM. Файл всегда удаляется."""
    audio_path: Path | None = None
    try:
        audio_path = await download_voice_ogg(
            bot,
            file_id,
            max_bytes=settings.max_voice_file_bytes,
        )
        logger.info("Голосовое сохранено: %s", audio_path)
        transcript = await transcribe_voice(client, audio_path)
        logger.info("Расшифровка готова, символов: %s", len(transcript))
        return await generate_marketing_texts(client, settings, transcript)
    finally:
        if audio_path is not None:
            audio_path.unlink(missing_ok=True)
            logger.info("Временный файл удалён: %s", audio_path)


def split_for_telegram(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Разбить длинный ответ на сообщения по блокам или по лимиту."""
    text = text.strip()
    if len(text) <= limit:
        return [text]

    parts: list[str] = []
    blocks = [b.strip() for b in text.split(BLOCK_SEPARATOR) if b.strip()]

    if len(blocks) > 1:
        current = ""
        for block in blocks:
            candidate = block if not current else f"{current}{BLOCK_SEPARATOR}{block}"
            if len(candidate) <= limit:
                current = candidate
                continue
            if current:
                parts.append(current)
            if len(block) <= limit:
                current = block
            else:
                parts.extend(_chunk_hard(block, limit))
                current = ""
        if current:
            parts.append(current)
        return parts

    return _chunk_hard(text, limit)


def _chunk_hard(text: str, limit: int) -> list[str]:
    """Жёстко режем по лимиту, стараясь резать по переносу строки."""
    chunks: list[str] = []
    rest = text
    while rest:
        if len(rest) <= limit:
            chunks.append(rest)
            break
        cut = rest.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    return chunks
