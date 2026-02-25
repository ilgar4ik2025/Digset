from __future__ import annotations

import html
import secrets
import time
from dataclasses import dataclass

from aiogram import Bot
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message

from .models import DigestGenerationResult, DigestItemView


@dataclass(slots=True)
class AccordionItem:
    collapsed: str
    expanded: str
    feedback_title: str
    feedback_text: str


class DigestAccordionStore:
    def __init__(self, ttl_sec: int = 3600, max_sessions: int = 100) -> None:
        self._ttl_sec = ttl_sec
        self._max_sessions = max_sessions
        self._store: dict[str, tuple[float, list[AccordionItem]]] = {}

    def put(self, items: list[AccordionItem]) -> str:
        self._cleanup()
        token = secrets.token_hex(4)
        self._store[token] = (time.time(), items)
        if len(self._store) > self._max_sessions:
            oldest = sorted(self._store.items(), key=lambda x: x[1][0])[: len(self._store) - self._max_sessions]
            for key, _ in oldest:
                self._store.pop(key, None)
        return token

    def get(self, token: str, index: int) -> AccordionItem | None:
        self._cleanup()
        payload = self._store.get(token)
        if payload is None:
            return None
        _, items = payload
        if not (0 <= index < len(items)):
            return None
        return items[index]

    def _cleanup(self) -> None:
        now = time.time()
        expired = [token for token, (ts, _) in self._store.items() if now - ts > self._ttl_sec]
        for token in expired:
            self._store.pop(token, None)


digest_accordion_store = DigestAccordionStore()


async def send_digest_to_message(
    message: Message,
    result: DigestGenerationResult,
    store: DigestAccordionStore = digest_accordion_store,
) -> None:
    if result.view is None or not result.view.items:
        await _send_text_chunks_message(message, result.markdown)
        return

    header = _render_digest_header(result)
    await _send_text_chunks_message(message, header)

    cards = [_render_digest_card(item, idx) for idx, item in enumerate(result.view.items, start=1)]
    token = store.put(cards)

    # Native Telegram expandable blockquotes (collapse), similar to the screenshot UX.
    for idx, item in enumerate(result.view.items, start=1):
        html_text = _render_native_expandable_item_html(item, idx)
        fb_markup = build_feedback_keyboard(token, idx - 1)
        if len(html_text) > 3900:
            card = cards[idx - 1]
            await message.answer(
                card.collapsed,
                disable_web_page_preview=True,
                reply_markup=build_digest_toggle_and_feedback_keyboard(token, idx - 1, expanded=False),
            )
            continue
        await message.answer(
            html_text,
            disable_web_page_preview=True,
            parse_mode="HTML",
            reply_markup=fb_markup,
        )

    if result.errors:
        error_lines = "\n".join(f"- {err.source_url}: {err.error}" for err in result.errors[:5])
        await _send_text_chunks_message(message, f"Не удалось получить часть источников:\n{error_lines}")


async def send_digest_to_chat(
    bot: Bot,
    chat_id: int,
    result: DigestGenerationResult,
    store: DigestAccordionStore = digest_accordion_store,
) -> None:
    if result.view is None or not result.view.items:
        await _send_text_chunks_bot(bot, chat_id, result.markdown)
        return

    header = _render_digest_header(result)
    await _send_text_chunks_bot(bot, chat_id, header)

    cards = [_render_digest_card(item, idx) for idx, item in enumerate(result.view.items, start=1)]
    token = store.put(cards)

    for idx, item in enumerate(result.view.items, start=1):
        html_text = _render_native_expandable_item_html(item, idx)
        fb_markup = build_feedback_keyboard(token, idx - 1)
        if len(html_text) > 3900:
            card = cards[idx - 1]
            await bot.send_message(
                chat_id,
                card.collapsed,
                disable_web_page_preview=True,
                reply_markup=build_digest_toggle_and_feedback_keyboard(token, idx - 1, expanded=False),
            )
            continue
        await bot.send_message(
            chat_id,
            html_text,
            disable_web_page_preview=True,
            parse_mode="HTML",
            reply_markup=fb_markup,
        )

    if result.errors:
        error_lines = "\n".join(f"- {err.source_url}: {err.error}" for err in result.errors[:5])
        await _send_text_chunks_bot(bot, chat_id, f"Не удалось получить часть источников:\n{error_lines}")


def parse_digest_callback(data: str) -> tuple[str, int, bool] | None:
    # dig:<token>:<index>:exp|col
    parts = data.split(":")
    if len(parts) != 4 or parts[0] != "dig":
        return None
    token = parts[1]
    try:
        index = int(parts[2])
    except ValueError:
        return None
    mode = parts[3]
    if mode not in {"exp", "col"}:
        return None
    return token, index, mode == "exp"


def build_digest_item_keyboard(token: str, item_index: int, *, expanded: bool) -> InlineKeyboardMarkup:
    action = "col" if expanded else "exp"
    label = "Свернуть" if expanded else "Развернуть"
    data = f"dig:{token}:{item_index}:{action}"
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text=label, callback_data=data)]]
    )


def build_feedback_keyboard(token: str, item_index: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="👍 Интересно", callback_data=f"fb:{token}:{item_index}:up"),
                InlineKeyboardButton(text="👎 Мимо", callback_data=f"fb:{token}:{item_index}:down"),
            ],
            [InlineKeyboardButton(text="🔕 Меньше такого", callback_data=f"fb:{token}:{item_index}:less")],
        ]
    )


def build_digest_toggle_and_feedback_keyboard(
    token: str,
    item_index: int,
    *,
    expanded: bool,
) -> InlineKeyboardMarkup:
    action = "col" if expanded else "exp"
    label = "Свернуть" if expanded else "Развернуть"
    toggle_data = f"dig:{token}:{item_index}:{action}"
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=label, callback_data=toggle_data)],
            [
                InlineKeyboardButton(text="👍 Интересно", callback_data=f"fb:{token}:{item_index}:up"),
                InlineKeyboardButton(text="👎 Мимо", callback_data=f"fb:{token}:{item_index}:down"),
            ],
            [InlineKeyboardButton(text="🔕 Меньше такого", callback_data=f"fb:{token}:{item_index}:less")],
        ]
    )


def parse_feedback_callback(data: str) -> tuple[str, int, str] | None:
    # fb:<token>:<index>:up|down|less
    parts = data.split(":")
    if len(parts) != 4 or parts[0] != "fb":
        return None
    token = parts[1]
    try:
        index = int(parts[2])
    except ValueError:
        return None
    kind = parts[3]
    if kind not in {"up", "down", "less"}:
        return None
    return token, index, kind


def render_digest_card(item: DigestItemView, number: int) -> AccordionItem:
    return _render_digest_card(item, number)


def render_digest_header(result: DigestGenerationResult) -> str:
    return _render_digest_header(result)


def _render_digest_header(result: DigestGenerationResult) -> str:
    view = result.view
    if view is None:
        return result.markdown

    lines: list[str] = []
    lines.append("1. Короткий итог дня")
    for point in view.short_summary[:7]:
        lines.append(f"- {point}")

    lines.append("")
    lines.append(f"2. Основные новости ({len(view.items)})")
    lines.append("- Ниже карточки. Нажмите «Развернуть» для деталей.")

    lines.append("")
    lines.append("3. Повторяющиеся темы / тренды")
    if view.trends:
        for trend in view.trends[:5]:
            lines.append(f"- {trend}")
    else:
        lines.append("- Явно выраженных повторяющихся тем не выделено")

    lines.append("")
    lines.append("4. Что посмотреть отдельно")
    if view.watch_more:
        for item in view.watch_more[:3]:
            lines.append(f"- {item.title}: {item.url}")
    else:
        lines.append("- Нет дополнительных ссылок")

    if (
        result.relevant_publications
        and result.fetched_publications
        and result.relevant_publications < result.fetched_publications
    ):
        lines.append("")
        lines.append(
            f"Релевантно теме: {result.relevant_publications}. "
            f"Собрано всего публикаций: {result.fetched_publications}."
        )

    return "\n".join(lines).strip()


def _render_digest_card(item: DigestItemView, number: int) -> AccordionItem:
    collapsed_lines = [
        f"{number}. {item.title}",
        f"Время: {item.time_label}",
    ]
    if item.why_important:
        collapsed_lines.append(f"Почему важно: {item.why_important}")
    if item.summary:
        collapsed_lines.append(
            f"Коротко: {item.summary[:180].rstrip()}…" if len(item.summary) > 180 else f"Коротко: {item.summary}"
        )
    collapsed_lines.append(f"Источников: {len(item.sources)}")

    expanded_lines = [
        f"{number}. {item.title}",
        "",
    ]
    if item.summary:
        expanded_lines.append(item.summary)
        expanded_lines.append("")
    if item.why_important:
        expanded_lines.append(f"Почему это важно: {item.why_important}")
    expanded_lines.append(f"Время: {item.time_label}")
    expanded_lines.append("Оригинальные источники:")
    for src in item.sources:
        expanded_lines.append(f"- {src.title}: {src.url}")

    return AccordionItem(
        collapsed="\n".join(collapsed_lines).strip(),
        expanded="\n".join(expanded_lines).strip(),
        feedback_title=item.title,
        feedback_text="\n".join(
            part for part in [item.summary.strip(), item.why_important.strip()] if part
        ).strip(),
    )


def _render_native_expandable_item_html(item: DigestItemView, number: int) -> str:
    # Telegram native collapsible element: <blockquote expandable>...</blockquote>
    # Clients usually show the first ~3 lines before expanding.
    title = html.escape(item.title)
    summary = html.escape(_truncate(item.summary, 2200))
    why = html.escape(_truncate(item.why_important, 300))
    time_label = html.escape(item.time_label)

    lines: list[str] = []
    lines.append(f"<b>{number}. {title}</b>")
    if summary:
        lines.append(summary)
    if why:
        lines.append(f"Почему это важно: {why}")
    lines.append(f"Время: {time_label}")
    lines.append("Оригинальные источники:")
    for src in item.sources[:8]:
        src_title = html.escape(src.title)
        src_url = html.escape(src.url, quote=True)
        lines.append(f"• <a href=\"{src_url}\">{src_title}</a>")
    if len(item.sources) > 8:
        lines.append(f"• и еще {len(item.sources) - 8} источник(ов)")

    body = "\n".join(lines)
    return f"<blockquote expandable>{body}</blockquote>"


async def _send_text_chunks_message(message: Message, text: str, chunk_size: int = 3900) -> None:
    for chunk in _split_text((text or "").strip() or "Пустой ответ", chunk_size):
        await message.answer(chunk, disable_web_page_preview=True)


async def _send_text_chunks_bot(bot: Bot, chat_id: int, text: str, chunk_size: int = 3900) -> None:
    for chunk in _split_text((text or "").strip() or "Пустой ответ", chunk_size):
        await bot.send_message(chat_id, chunk, disable_web_page_preview=True)


def _split_text(text: str, chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    parts: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > chunk_size and current:
            parts.append(current.rstrip())
            current = line
        else:
            current += line
    if current:
        parts.append(current.rstrip())
    return parts


def _truncate(value: str, max_len: int) -> str:
    text = (value or "").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"
