from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from .models import UserProfile
from .tools import SettingsToolbox, ToolExecutionResult
from .utils import extract_news_limit, extract_time, extract_urls


HANDLE_IN_TEXT_RE = re.compile(r"(?<![\w.])@([A-Za-z0-9_]{4,})\b")
DURATION_LIKE_RE = re.compile(
    r"^\s*(?:на\s+)?\d+\s*(?:д(?:н(?:я|ей)?|ень)?|нед(?:ел[юьи])?|час(?:а|ов)?)\s*$",
    re.IGNORECASE,
)

SKIP_WORDS = {
    "пропустить",
    "скип",
    "дальше",
    "далее",
    "готово",
    "по умолчанию",
    "оставь по умолчанию",
    "оставить по умолчанию",
}

YES_WORDS = {"да", "ага", "ok", "ок", "yes", "включи", "вкл", "включить"}
NO_WORDS = {"нет", "не", "no", "выключи", "выкл", "выключить"}


@dataclass(slots=True)
class WizardResult:
    handled: bool
    reply: str | None = None
    changed: bool = False


class SetupWizardService:
    def __init__(self, toolbox: SettingsToolbox) -> None:
        self._toolbox = toolbox

    def is_active(self, profile: UserProfile) -> bool:
        return bool(profile.onboarding.active)

    def start(self, profile: UserProfile, *, force: bool = False) -> WizardResult:
        if force:
            profile.onboarding.active = True
            profile.onboarding.step = "sources"
            return WizardResult(
                handled=True,
                reply="Начинаем пошаговую настройку.\n\n" + self._prompt_for_step(profile),
                changed=True,
            )

        # Resume existing wizard; for older profiles without onboarding state this still works.
        if not profile.onboarding.active:
            if self._is_profile_ready(profile):
                return WizardResult(
                    handled=True,
                    reply=(
                        "Настройка уже заполнена. Можете написать `сделай дайджест сейчас` "
                        "или `/setup`, чтобы пройти шаги заново."
                    ),
                    changed=False,
                )
            profile.onboarding.active = True
            if profile.onboarding.step == "done":
                profile.onboarding.step = "sources"
            return WizardResult(
                handled=True,
                reply="Продолжим пошаговую настройку.\n\n" + self._prompt_for_step(profile),
                changed=True,
            )

        return WizardResult(
            handled=True,
            reply="Продолжим настройку.\n\n" + self._prompt_for_step(profile),
            changed=False,
        )

    async def handle_message(self, profile: UserProfile, text: str) -> WizardResult | None:
        if not profile.onboarding.active:
            return None

        raw = (text or "").strip()
        if not raw:
            return WizardResult(True, "Напишите ответ на текущий шаг.\n\n" + self._prompt_for_step(profile), False)

        lowered = raw.lower().strip()
        if lowered in {"отмена", "cancel", "/cancel", "пропустить настройку", "стоп"}:
            profile.onboarding.active = False
            profile.onboarding.step = "done"
            return WizardResult(
                handled=True,
                reply="Остановил пошаговую настройку. Можете вернуться командой `/setup`.",
                changed=True,
            )

        step = profile.onboarding.step or "sources"

        if step == "sources":
            return await self._handle_sources(profile, raw)
        if step == "sources_more":
            return await self._handle_sources_more(profile, raw)
        if step == "interests":
            return await self._handle_interests(profile, raw)
        if step == "temporary_focus":
            return await self._handle_temporary_focus(profile, raw)
        if step == "digest_time":
            return await self._handle_digest_time(profile, raw)
        if step == "timezone":
            return await self._handle_timezone(profile, raw)
        if step == "news_limit":
            return await self._handle_news_limit(profile, raw)
        if step == "auto_send":
            return await self._handle_auto_send(profile, raw)

        profile.onboarding.step = "sources"
        return WizardResult(True, self._prompt_for_step(profile), True)

    def _is_profile_ready(self, profile: UserProfile) -> bool:
        s = profile.settings
        return bool(s.sources and s.interests_profile and s.digest_time and s.timezone and s.news_limit)

    def _extract_source_inputs(self, text: str) -> list[str]:
        sources = list(dict.fromkeys(extract_urls(text)))
        for match in HANDLE_IN_TEXT_RE.finditer(text):
            candidate = f"@{match.group(1)}"
            if candidate not in sources:
                sources.append(candidate)
        return sources

    def _is_skip(self, text: str) -> bool:
        normalized = " ".join(text.lower().split())
        return normalized in SKIP_WORDS

    async def _handle_sources(self, profile: UserProfile, text: str) -> WizardResult:
        candidates = self._extract_source_inputs(text)
        if not candidates:
            if self._is_skip(text) and profile.settings.sources:
                profile.onboarding.step = "interests"
                return WizardResult(True, self._prompt_for_step(profile), True)
            return WizardResult(
                handled=True,
                reply=(
                    "Пришлите ссылку на источник (например `https://t.me/channel`, `t.me/channel`, RSS) "
                    "или `@channel`."
                ),
                changed=False,
            )

        replies: list[str] = []
        changed = False
        any_success = False
        for candidate in candidates:
            result = await self._toolbox.execute(profile, "add_source", {"url": candidate})
            replies.append(result.message)
            any_success = any_success or result.success
            changed = changed or result.changed_settings

        if not any_success:
            replies.append("")
            replies.append(self._prompt_for_step(profile))
            return WizardResult(True, "\n".join(replies).strip(), changed)

        profile.onboarding.step = "sources_more"
        replies.append("")
        replies.append(self._prompt_for_step(profile))
        return WizardResult(True, "\n".join(replies).strip(), True)

    async def _handle_sources_more(self, profile: UserProfile, text: str) -> WizardResult:
        lowered = " ".join(text.lower().split())
        if lowered in {"далее", "дальше", "готово", "хватит"} or self._is_skip(text):
            if not profile.settings.sources:
                profile.onboarding.step = "sources"
                return WizardResult(True, "Нужен хотя бы один источник.\n\n" + self._prompt_for_step(profile), True)
            profile.onboarding.step = "interests"
            return WizardResult(True, self._prompt_for_step(profile), True)

        return await self._handle_sources(profile, text)

    async def _handle_interests(self, profile: UserProfile, text: str) -> WizardResult:
        value = text.strip()
        if self._is_skip(text):
            value = "Общий дайджест по выбранным источникам без жесткого тематического фильтра."
        result = await self._toolbox.execute(profile, "set_interests_profile", {"profile_text": value})
        if not result.success:
            return WizardResult(True, result.message, False)
        profile.onboarding.step = "temporary_focus"
        reply = result.message + "\n\n" + self._prompt_for_step(profile)
        return WizardResult(True, reply, True)

    async def _handle_temporary_focus(self, profile: UserProfile, text: str) -> WizardResult:
        lowered = " ".join(text.lower().split())
        if lowered in {"нет", "не нужно", "пропустить", "без фокуса", "пока нет"} or self._is_skip(text):
            result = await self._toolbox.execute(profile, "clear_temporary_focus", {})
            profile.onboarding.step = "digest_time"
            return WizardResult(True, result.message + "\n\n" + self._prompt_for_step(profile), True)

        if DURATION_LIKE_RE.match(text.strip()):
            return WizardResult(
                True,
                "Это похоже на срок, а здесь нужна тема фокуса.\n"
                "Например: `регулирование AI в ЕС`, `инвестиции в AI-стартапы` или `нет`.",
                False,
            )

        result = await self._toolbox.execute(profile, "set_temporary_focus", {"focus_text": text.strip()})
        if not result.success:
            return WizardResult(True, result.message, False)
        profile.onboarding.step = "digest_time"
        return WizardResult(True, result.message + "\n\n" + self._prompt_for_step(profile), True)

    async def _handle_digest_time(self, profile: UserProfile, text: str) -> WizardResult:
        if self._is_skip(text):
            profile.onboarding.step = "timezone"
            return WizardResult(
                True,
                f"Оставляю время по умолчанию: {profile.settings.digest_time}\n\n" + self._prompt_for_step(profile),
                True,
            )

        parsed = extract_time(text)
        if not parsed:
            return WizardResult(True, "Укажите время в формате `HH:MM`, например `19:30`.", False)

        result = await self._toolbox.execute(profile, "set_digest_time", {"time": parsed})
        if not result.success:
            return WizardResult(True, result.message, False)
        profile.onboarding.step = "timezone"
        return WizardResult(True, result.message + "\n\n" + self._prompt_for_step(profile), True)

    async def _handle_timezone(self, profile: UserProfile, text: str) -> WizardResult:
        tz = self._normalize_timezone_input(text)
        if tz is None and self._is_skip(text):
            profile.onboarding.step = "news_limit"
            return WizardResult(
                True,
                f"Оставляю часовой пояс по умолчанию: {profile.settings.timezone}\n\n" + self._prompt_for_step(profile),
                True,
            )
        if tz is None:
            return WizardResult(
                True,
                "Укажите часовой пояс в формате IANA, например `Europe/Moscow` или `Europe/Berlin`.",
                False,
            )

        result = await self._toolbox.execute(profile, "set_timezone", {"timezone": tz})
        if not result.success:
            return WizardResult(True, result.message, False)
        profile.onboarding.step = "news_limit"
        return WizardResult(True, result.message + "\n\n" + self._prompt_for_step(profile), True)

    async def _handle_news_limit(self, profile: UserProfile, text: str) -> WizardResult:
        if self._is_skip(text):
            profile.onboarding.step = "auto_send"
            return WizardResult(
                True,
                f"Оставляю лимит по умолчанию: {profile.settings.news_limit}\n\n" + self._prompt_for_step(profile),
                True,
            )

        limit = extract_news_limit(text)
        if limit is None:
            match = re.search(r"\b(\d{1,2})\b", text)
            if match:
                limit = int(match.group(1))
        if limit is None:
            return WizardResult(True, "Сколько новостей показывать? Напишите число, например `7` или `10`.", False)

        result = await self._toolbox.execute(profile, "set_news_limit", {"limit": int(limit)})
        if not result.success:
            return WizardResult(True, result.message, False)
        profile.onboarding.step = "auto_send"
        return WizardResult(True, result.message + "\n\n" + self._prompt_for_step(profile), True)

    async def _handle_auto_send(self, profile: UserProfile, text: str) -> WizardResult:
        normalized = " ".join(text.lower().split())
        enabled = None
        if normalized in YES_WORDS or normalized.startswith("да"):
            enabled = True
        elif normalized in NO_WORDS or normalized.startswith("нет"):
            enabled = False
        elif self._is_skip(text):
            enabled = profile.settings.auto_send_enabled

        if enabled is None:
            return WizardResult(True, "Включить автоотправку? Ответьте `да` или `нет`.", False)

        result = await self._toolbox.execute(profile, "set_auto_send", {"enabled": enabled})
        next_run_note = ""
        if enabled and result.success:
            note = self._suppress_immediate_auto_send_if_needed(profile)
            if note:
                next_run_note = f"\n{note}"
        profile.onboarding.active = False
        profile.onboarding.step = "done"

        settings_result = await self._toolbox.execute(profile, "show_settings", {})
        summary = settings_result.message if isinstance(settings_result, ToolExecutionResult) else ""
        reply = (
            f"{result.message}{next_run_note}\n\n"
            "Готово, базовая настройка заполнена.\n"
            "Теперь можете написать `сделай дайджест сейчас`.\n\n"
            f"{summary}"
        )
        return WizardResult(True, reply, True)

    def _prompt_for_step(self, profile: UserProfile) -> str:
        step = profile.onboarding.step or "sources"
        s = profile.settings
        if step == "sources":
            return (
                "Шаг 1. Добавьте источник.\n"
                "Пришлите ссылку на канал/ленту (`https://t.me/...`, `t.me/...`, RSS) или `@channel`."
            )
        if step == "sources_more":
            return (
                "Шаг 1. Добавить еще источники?\n"
                "Пришлите еще ссылку/`@channel` или напишите `далее`."
            )
        if step == "interests":
            return (
                "Шаг 2. Какие темы отслеживать постоянно?\n"
                "Напишите свободно, например: `AI-стартапы в Европе, регулирование AI, M&A в SaaS`."
            )
        if step == "temporary_focus":
            return (
                "Шаг 3. Нужен временный фокус (на сегодня/неделю)?\n"
                "Напишите тему или `нет`."
            )
        if step == "digest_time":
            return (
                f"Шаг 4. Во сколько присылать дайджест каждый день?\n"
                f"Формат `HH:MM`, сейчас стоит `{s.digest_time}`."
            )
        if step == "timezone":
            return (
                f"Шаг 5. Часовой пояс?\n"
                f"Например `Europe/Moscow` или `Europe/Berlin`. Сейчас `{s.timezone}`. "
                "Можно написать `по умолчанию`."
            )
        if step == "news_limit":
            return (
                f"Шаг 6. Сколько новостей показывать в дайджесте?\n"
                f"Напишите число (например `5`, `7`, `10`). Сейчас `{s.news_limit}`."
            )
        if step == "auto_send":
            return (
                "Шаг 7. Включить автоотправку по расписанию?\n"
                "Ответьте `да` или `нет`."
            )
        return "Настройка завершена. Напишите `сделай дайджест сейчас`."

    def _normalize_timezone_input(self, text: str) -> str | None:
        value = text.strip()
        if not value:
            return None
        aliases = {
            "москва": "Europe/Moscow",
            "мск": "Europe/Moscow",
            "moscow": "Europe/Moscow",
            "берлин": "Europe/Berlin",
            "berlin": "Europe/Berlin",
            "киев": "Europe/Kyiv",
            "kyiv": "Europe/Kyiv",
            "минск": "Europe/Minsk",
            "лондон": "Europe/London",
            "london": "Europe/London",
            "utc": "UTC",
        }
        normalized = value.strip()
        key = normalized.lower()
        if key in aliases:
            return aliases[key]
        if "/" in normalized and " " not in normalized:
            return normalized
        return None

    def _suppress_immediate_auto_send_if_needed(self, profile: UserProfile) -> str | None:
        try:
            local_tz = ZoneInfo(profile.settings.timezone)
        except Exception:  # noqa: BLE001
            return None

        now_local = datetime.now(timezone.utc).astimezone(local_tz)
        now_hhmm = now_local.strftime("%H:%M")
        scheduled_hhmm = profile.settings.digest_time

        # If the scheduled minute is already reached, prevent an immediate auto-send surprise.
        if now_hhmm >= scheduled_hhmm:
            profile.last_auto_digest_local_date = now_local.date().isoformat()
            return "Первый авто-дайджест будет завтра в выбранное время (чтобы не отправлять сразу после настройки)."
        return None
