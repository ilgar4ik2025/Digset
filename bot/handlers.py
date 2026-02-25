from __future__ import annotations

import logging

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from .assistant import AssistantHandleResult, AssistantService
from .digest_accordion import (
    build_digest_toggle_and_feedback_keyboard,
    digest_accordion_store,
    parse_digest_callback,
    parse_feedback_callback,
    send_digest_to_message,
)
from .feedback import FeedbackPayload, FeedbackService
from .storage import UserStorage
from .tools import SettingsToolbox
from .wizard import SetupWizardService

logger = logging.getLogger(__name__)


def build_router(
    assistant_service: AssistantService,
    storage: UserStorage,
    toolbox: SettingsToolbox,
    digest_service,
    wizard_service: SetupWizardService,
    feedback_service: FeedbackService,
) -> Router:
    router = Router()

    @router.message(CommandStart())
    async def start_handler(message: Message) -> None:
        if not message.from_user:
            return
        profile = await storage.get_or_create_user(message.from_user.id, message.chat.id)
        result = wizard_service.start(profile, force=False)
        if result.changed:
            await storage.save_user(profile)
        await _reply_long(message, result.reply or "Готово", reply_markup=_wizard_keyboard(profile))

    @router.message(Command("help"))
    async def help_handler(message: Message) -> None:
        text = (
            "Примеры:\n"
            "- Добавь этот канал: https://t.me/example\n"
            "- Сделай дайджест в 19:30\n"
            "- Показывай по 7 новостей\n"
            "- Ищи все про AI-стартапы в Европе\n"
            "- На сегодня больше про регулирование\n"
            "- Покажи список источников\n"
            "- Сделай дайджест сейчас\n\n"
            "Команды:\n"
            "/settings — показать настройки\n"
            "/sources — список источников\n"
            "/digest — сделать дайджест сейчас\n"
            "/setup — пошаговая настройка заново"
        )
        await _reply_long(message, text)

    @router.message(Command("setup"))
    async def setup_handler(message: Message) -> None:
        if not message.from_user:
            return
        profile = await storage.get_or_create_user(message.from_user.id, message.chat.id)
        result = wizard_service.start(profile, force=True)
        if result.changed:
            await storage.save_user(profile)
        await _reply_long(message, result.reply or "Начинаем настройку", reply_markup=_wizard_keyboard(profile))

    @router.message(Command("settings"))
    async def settings_handler(message: Message) -> None:
        if not message.from_user:
            return
        profile = await storage.get_or_create_user(message.from_user.id, message.chat.id)
        result = await toolbox.execute(profile, "show_settings", {})
        await _reply_long(message, result.message)

    @router.message(Command("sources"))
    async def sources_handler(message: Message) -> None:
        if not message.from_user:
            return
        profile = await storage.get_or_create_user(message.from_user.id, message.chat.id)
        result = await toolbox.execute(profile, "list_sources", {})
        await _reply_long(message, result.message)

    @router.message(Command("digest"))
    async def digest_handler(message: Message) -> None:
        if not message.from_user:
            return
        profile = await storage.get_or_create_user(message.from_user.id, message.chat.id)
        result = await digest_service.generate_digest(profile, hours=24)
        await send_digest_to_message(message, result, digest_accordion_store)

    @router.callback_query(F.data.startswith("dig:"))
    async def digest_toggle_callback_handler(callback: CallbackQuery) -> None:
        if not callback.message or not callback.data:
            return
        parsed = parse_digest_callback(callback.data)
        if parsed is None:
            await callback.answer("Неизвестное действие", show_alert=False)
            return
        token, item_index, expand = parsed
        item = digest_accordion_store.get(token, item_index)
        if item is None:
            await callback.answer("Карточка устарела. Сформируйте дайджест заново.", show_alert=False)
            try:
                await callback.message.edit_reply_markup(reply_markup=None)
            except Exception:  # noqa: BLE001
                pass
            return
        text = item.expanded if expand else item.collapsed
        markup = build_digest_toggle_and_feedback_keyboard(token, item_index, expanded=expand)
        try:
            await callback.message.edit_text(text, disable_web_page_preview=True, reply_markup=markup)
        except Exception:  # noqa: BLE001
            await callback.answer("Не удалось обновить сообщение", show_alert=False)
            return
        await callback.answer()

    @router.callback_query(F.data.startswith("fb:"))
    async def feedback_callback_handler(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.message or not callback.data:
            return
        parsed = parse_feedback_callback(callback.data)
        if parsed is None:
            await callback.answer("Неизвестная реакция", show_alert=False)
            return
        token, item_index, kind = parsed
        item = digest_accordion_store.get(token, item_index)
        if item is None:
            await callback.answer("Карточка устарела. Сформируйте дайджест заново.", show_alert=False)
            return

        profile = await storage.get_or_create_user(callback.from_user.id, callback.message.chat.id)
        msg = await feedback_service.record_feedback(
            profile,
            FeedbackPayload(title=item.feedback_title, text=item.feedback_text),
            kind,
        )
        await storage.save_user(profile)
        await callback.answer(msg, show_alert=False)

    @router.callback_query(F.data.startswith("wiz:"))
    async def wizard_callback_handler(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.message or not callback.data:
            return
        profile = await storage.get_or_create_user(callback.from_user.id, callback.message.chat.id)
        mapped_text = _map_wizard_callback_to_text(callback.data)
        if mapped_text is None:
            await callback.answer("Неизвестное действие", show_alert=False)
            return

        wizard_result = await wizard_service.handle_message(profile, mapped_text)
        if wizard_result is None:
            await callback.answer("Пошаговая настройка уже завершена. Используйте /setup", show_alert=False)
            try:
                await callback.message.edit_reply_markup(reply_markup=None)
            except Exception:  # noqa: BLE001
                pass
            return

        if wizard_result.changed:
            await storage.save_user(profile)
        await callback.answer()
        try:
            await callback.message.edit_reply_markup(reply_markup=None)
        except Exception:  # noqa: BLE001
            pass
        await _reply_long(
            callback.message,
            wizard_result.reply or "Продолжаем настройку",
            reply_markup=_wizard_keyboard(profile),
        )

    @router.message(F.text)
    async def text_handler(message: Message) -> None:
        if not message.from_user or not message.text:
            return
        profile = await storage.get_or_create_user(message.from_user.id, message.chat.id)

        wizard_result = await wizard_service.handle_message(profile, message.text)
        if wizard_result is not None and wizard_result.handled:
            if wizard_result.changed:
                await storage.save_user(profile)
            await _reply_long(
                message,
                wizard_result.reply or "Продолжаем настройку",
                reply_markup=_wizard_keyboard(profile),
            )
            return

        try:
            assistant_result = await assistant_service.handle_text(profile, message.text)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to handle user message")
            assistant_result = AssistantHandleResult(text=f"Не удалось обработать запрос: {exc}")
        if assistant_result.text:
            await _reply_long(message, assistant_result.text)
        if assistant_result.digest is not None:
            await send_digest_to_message(message, assistant_result.digest, digest_accordion_store)

    return router


async def _reply_long(
    message: Message,
    text: str,
    chunk_size: int = 3900,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    text = (text or "").strip() or "Пустой ответ"
    chunks = _split_text(text, chunk_size)
    for idx, chunk in enumerate(chunks):
        is_last = idx == len(chunks) - 1
        await message.answer(
            chunk,
            disable_web_page_preview=True,
            reply_markup=reply_markup if is_last else None,
        )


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


def _wizard_keyboard(profile) -> InlineKeyboardMarkup | None:
    onboarding = getattr(profile, "onboarding", None)
    if not onboarding or not onboarding.active:
        return None

    step = onboarding.step or "sources"
    rows: list[list[InlineKeyboardButton]] = []

    if step == "sources":
        rows.append([InlineKeyboardButton(text="Отмена", callback_data="wiz:cancel")])
    elif step == "sources_more":
        rows.append([InlineKeyboardButton(text="Далее", callback_data="wiz:next")])
        rows.append([InlineKeyboardButton(text="Отмена", callback_data="wiz:cancel")])
    elif step == "interests":
        rows.append([InlineKeyboardButton(text="Общий профиль (по умолчанию)", callback_data="wiz:skip")])
        rows.append([InlineKeyboardButton(text="Отмена", callback_data="wiz:cancel")])
    elif step == "temporary_focus":
        rows.append([InlineKeyboardButton(text="Нет временного фокуса", callback_data="wiz:no_focus")])
        rows.append([InlineKeyboardButton(text="Отмена", callback_data="wiz:cancel")])
    elif step == "digest_time":
        rows.append(
            [
                InlineKeyboardButton(text="09:00", callback_data="wiz:time:09:00"),
                InlineKeyboardButton(text="19:30", callback_data="wiz:time:19:30"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text="По умолчанию", callback_data="wiz:skip"),
                InlineKeyboardButton(text="Отмена", callback_data="wiz:cancel"),
            ]
        )
    elif step == "timezone":
        rows.append(
            [
                InlineKeyboardButton(text="Europe/Moscow", callback_data="wiz:tz:Europe_Moscow"),
                InlineKeyboardButton(text="UTC", callback_data="wiz:tz:UTC"),
            ]
        )
        rows.append([InlineKeyboardButton(text="Europe/Berlin", callback_data="wiz:tz:Europe_Berlin")])
        rows.append(
            [
                InlineKeyboardButton(text="По умолчанию", callback_data="wiz:skip"),
                InlineKeyboardButton(text="Отмена", callback_data="wiz:cancel"),
            ]
        )
    elif step == "news_limit":
        rows.append(
            [
                InlineKeyboardButton(text="5", callback_data="wiz:limit:5"),
                InlineKeyboardButton(text="7", callback_data="wiz:limit:7"),
                InlineKeyboardButton(text="10", callback_data="wiz:limit:10"),
                InlineKeyboardButton(text="20", callback_data="wiz:limit:20"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text="По умолчанию", callback_data="wiz:skip"),
                InlineKeyboardButton(text="Отмена", callback_data="wiz:cancel"),
            ]
        )
    elif step == "auto_send":
        rows.append(
            [
                InlineKeyboardButton(text="Да", callback_data="wiz:yes"),
                InlineKeyboardButton(text="Нет", callback_data="wiz:no"),
            ]
        )
        rows.append([InlineKeyboardButton(text="Отмена", callback_data="wiz:cancel")])

    if not rows:
        return None
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _map_wizard_callback_to_text(data: str) -> str | None:
    mapping = {
        "wiz:next": "далее",
        "wiz:skip": "по умолчанию",
        "wiz:cancel": "отмена",
        "wiz:no_focus": "нет",
        "wiz:yes": "да",
        "wiz:no": "нет",
    }
    if data in mapping:
        return mapping[data]
    if data.startswith("wiz:time:"):
        return data.removeprefix("wiz:time:")
    if data.startswith("wiz:limit:"):
        return data.removeprefix("wiz:limit:")
    if data.startswith("wiz:tz:"):
        return data.removeprefix("wiz:tz:").replace("_", "/")
    return None
