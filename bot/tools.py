from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .models import Source, UserProfile
from .utils import infer_source_kind, normalize_source_url


@dataclass(slots=True)
class ToolExecutionResult:
    tool: str
    success: bool
    message: str
    changed_settings: bool = False
    data: dict[str, Any] = field(default_factory=dict)


class SettingsToolbox:
    def tool_specs(self) -> list[dict[str, Any]]:
        return [
            {"name": "add_source", "args": {"url": "string"}},
            {"name": "remove_source", "args": {"url": "string optional", "index": "integer optional"}},
            {"name": "list_sources", "args": {}},
            {"name": "set_digest_time", "args": {"time": "HH:MM"}},
            {"name": "set_timezone", "args": {"timezone": "IANA timezone"}},
            {"name": "set_auto_send", "args": {"enabled": "boolean"}},
            {"name": "set_news_limit", "args": {"limit": "integer 1..50"}},
            {"name": "set_interests_profile", "args": {"profile_text": "string"}},
            {"name": "set_temporary_focus", "args": {"focus_text": "string"}},
            {"name": "clear_temporary_focus", "args": {}},
            {"name": "show_settings", "args": {}},
            {"name": "generate_digest_now", "args": {}},
        ]

    async def execute(
        self,
        profile: UserProfile,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> ToolExecutionResult:
        arguments = arguments or {}
        method = getattr(self, f"_tool_{tool_name}", None)
        if method is None:
            return ToolExecutionResult(tool=tool_name, success=False, message=f"Неизвестный инструмент: {tool_name}")
        try:
            return await method(profile, **arguments)
        except TypeError as exc:
            return ToolExecutionResult(
                tool=tool_name,
                success=False,
                message=f"Неверные аргументы для `{tool_name}`: {exc}",
            )
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionResult(
                tool=tool_name,
                success=False,
                message=f"Ошибка инструмента `{tool_name}`: {exc}",
            )

    async def _tool_add_source(self, profile: UserProfile, url: str) -> ToolExecutionResult:
        normalized = normalize_source_url(url)
        for src in profile.settings.sources:
            if src.url == normalized:
                return ToolExecutionResult("add_source", True, "Источник уже есть в списке")
        profile.settings.sources.append(Source(url=normalized, kind=infer_source_kind(normalized)))
        return ToolExecutionResult("add_source", True, f"Источник добавлен: {normalized}", changed_settings=True)

    async def _tool_remove_source(
        self,
        profile: UserProfile,
        url: str | None = None,
        index: int | None = None,
    ) -> ToolExecutionResult:
        if index is not None:
            idx = int(index) - 1
            if idx < 0 or idx >= len(profile.settings.sources):
                return ToolExecutionResult("remove_source", False, "Нет источника с таким номером")
            removed = profile.settings.sources.pop(idx)
            return ToolExecutionResult(
                "remove_source",
                True,
                f"Источник удален: {removed.url}",
                changed_settings=True,
            )
        if url:
            normalized = normalize_source_url(url)
            before = len(profile.settings.sources)
            profile.settings.sources = [src for src in profile.settings.sources if src.url != normalized]
            if len(profile.settings.sources) == before:
                return ToolExecutionResult("remove_source", False, "Источник не найден")
            return ToolExecutionResult(
                "remove_source",
                True,
                f"Источник удален: {normalized}",
                changed_settings=True,
            )
        return ToolExecutionResult("remove_source", False, "Укажите `url` или `index`")

    async def _tool_list_sources(self, profile: UserProfile) -> ToolExecutionResult:
        if not profile.settings.sources:
            return ToolExecutionResult("list_sources", True, "Список источников пуст")
        lines = ["Источники:"]
        for i, src in enumerate(profile.settings.sources, start=1):
            marker = "вкл" if src.enabled else "выкл"
            lines.append(f"{i}. {src.url} ({src.kind}, {marker})")
        return ToolExecutionResult("list_sources", True, "\n".join(lines))

    async def _tool_set_digest_time(self, profile: UserProfile, time: str) -> ToolExecutionResult:  # noqa: A002
        normalized = self._validate_hhmm(time)
        profile.settings.digest_time = normalized
        return ToolExecutionResult(
            "set_digest_time",
            True,
            f"Время дайджеста обновлено: {normalized}",
            changed_settings=True,
        )

    async def _tool_set_timezone(self, profile: UserProfile, timezone: str) -> ToolExecutionResult:
        try:
            ZoneInfo(timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Неизвестный часовой пояс: {timezone}") from exc
        profile.settings.timezone = timezone
        return ToolExecutionResult(
            "set_timezone",
            True,
            f"Часовой пояс обновлен: {timezone}",
            changed_settings=True,
        )

    async def _tool_set_auto_send(self, profile: UserProfile, enabled: bool) -> ToolExecutionResult:
        profile.settings.auto_send_enabled = bool(enabled)
        state = "включена" if profile.settings.auto_send_enabled else "выключена"
        return ToolExecutionResult(
            "set_auto_send",
            True,
            f"Автоотправка {state}",
            changed_settings=True,
        )

    async def _tool_set_news_limit(self, profile: UserProfile, limit: int) -> ToolExecutionResult:
        value = int(limit)
        if not 1 <= value <= 50:
            raise ValueError("Лимит должен быть в диапазоне 1..50")
        profile.settings.news_limit = value
        return ToolExecutionResult(
            "set_news_limit",
            True,
            f"Лимит новостей обновлен: {value}",
            changed_settings=True,
        )

    async def _tool_set_interests_profile(self, profile: UserProfile, profile_text: str) -> ToolExecutionResult:
        text = profile_text.strip()
        if not text:
            raise ValueError("Профиль интересов не может быть пустым")
        profile.settings.interests_profile = text
        return ToolExecutionResult(
            "set_interests_profile",
            True,
            "Профиль интересов обновлен",
            changed_settings=True,
        )

    async def _tool_set_temporary_focus(self, profile: UserProfile, focus_text: str) -> ToolExecutionResult:
        text = focus_text.strip()
        if not text:
            raise ValueError("Временный фокус не может быть пустым")
        profile.settings.temporary_focus = text
        return ToolExecutionResult(
            "set_temporary_focus",
            True,
            f"Временный фокус установлен: {text}",
            changed_settings=True,
        )

    async def _tool_clear_temporary_focus(self, profile: UserProfile) -> ToolExecutionResult:
        if not profile.settings.temporary_focus:
            return ToolExecutionResult("clear_temporary_focus", True, "Временный фокус уже пуст")
        profile.settings.temporary_focus = None
        return ToolExecutionResult(
            "clear_temporary_focus",
            True,
            "Временный фокус очищен",
            changed_settings=True,
        )

    async def _tool_show_settings(self, profile: UserProfile) -> ToolExecutionResult:
        s = profile.settings
        sources_count = len(s.sources)
        lines = [
            "Текущие настройки:",
            f"- Источники: {sources_count}",
            f"- Расписание: {s.digest_time}",
            f"- Часовой пояс: {s.timezone}",
            f"- Автоотправка: {'вкл' if s.auto_send_enabled else 'выкл'}",
            f"- Лимит новостей: {s.news_limit}",
            f"- Профиль интересов: {s.interests_profile or 'не задан'}",
            f"- Временный фокус: {s.temporary_focus or 'нет'}",
            (
                "- Фидбэк: "
                f"👍 {profile.learning.interesting.count} / "
                f"👎 {profile.learning.skip.count} / "
                f"🔕 {profile.learning.less_like.count}"
            ),
        ]
        return ToolExecutionResult("show_settings", True, "\n".join(lines))

    async def _tool_generate_digest_now(self, profile: UserProfile) -> ToolExecutionResult:
        return ToolExecutionResult("generate_digest_now", True, "Запускаю дайджест сейчас")

    def _validate_hhmm(self, value: str) -> str:
        parts = value.strip().split(":")
        if len(parts) != 2:
            raise ValueError("Время должно быть в формате HH:MM")
        h, m = int(parts[0]), int(parts[1])
        if not (0 <= h <= 23 and 0 <= m <= 59):
            raise ValueError("Некорректное время")
        return f"{h:02d}:{m:02d}"
