from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .gemini import GeminiClient, GeminiError
from .models import DigestGenerationResult, UserProfile
from .tools import SettingsToolbox, ToolExecutionResult
from .utils import extract_news_limit, extract_time, extract_urls, looks_like_url_only


@dataclass(slots=True)
class ToolAction:
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Interpretation:
    mode: str
    actions: list[ToolAction] = field(default_factory=list)
    reply: str | None = None
    clarification_question: str | None = None


@dataclass(slots=True)
class AssistantHandleResult:
    text: str = ""
    digest: DigestGenerationResult | None = None


class FreeTextInterpreter:
    def __init__(self, gemini: GeminiClient, toolbox: SettingsToolbox) -> None:
        self._gemini = gemini
        self._toolbox = toolbox

    async def interpret(self, text: str, profile: UserProfile) -> Interpretation:
        text = text.strip()
        if not text:
            return Interpretation(mode="reply", reply="Напишите, что изменить или попросите сделать дайджест")

        heuristic = self._heuristic(text)
        if heuristic is not None:
            return heuristic

        try:
            payload = await self._gemini.generate_json(self._build_prompt(text, profile))
            return self._parse_llm_payload(payload)
        except GeminiError:
            return self._fallback_from_text(text)

    def _heuristic(self, text: str) -> Interpretation | None:
        if looks_like_url_only(text):
            urls = extract_urls(text)
            actions = [ToolAction("add_source", {"url": url}) for url in urls]
            return Interpretation(mode="tool_calls", actions=actions)

        lowered = text.lower()
        if text.strip().startswith("@") and " " not in text.strip():
            return Interpretation(mode="tool_calls", actions=[ToolAction("add_source", {"url": text.strip()})])

        if any(
            token in lowered
            for token in (
                "сделай дайджест сейчас",
                "дайджест сейчас",
                "сформируй дайджест сейчас",
                "сформировать дайджест",
                "сделай дайджест",
            )
        ):
            return Interpretation(mode="tool_calls", actions=[ToolAction("generate_digest_now", {})])

        if lowered in {"покажи список источников", "список источников", "источники"}:
            return Interpretation(mode="tool_calls", actions=[ToolAction("list_sources", {})])

        if "источник" in lowered and any(token in lowered for token in ("измени", "изменить", "настро")):
            return Interpretation(
                mode="clarify",
                clarification_question="Что сделать с источниками: добавить ссылку, удалить источник или показать текущий список?",
            )

        only_time = extract_time(text)
        if only_time and len(text) <= 20 and ("в" in lowered or ":" in text):
            return Interpretation(mode="tool_calls", actions=[ToolAction("set_digest_time", {"time": only_time})])

        news_limit = extract_news_limit(text)
        if news_limit is not None and any(token in lowered for token in ("новост", "максимум", "лимит")):
            return Interpretation(mode="tool_calls", actions=[ToolAction("set_news_limit", {"limit": news_limit})])

        return None

    def _fallback_from_text(self, text: str) -> Interpretation:
        lowered = text.lower()
        if "настрой" in lowered or "покажи настройки" in lowered:
            return Interpretation(mode="tool_calls", actions=[ToolAction("show_settings", {})])
        if "автоотправ" in lowered and "выкл" in lowered:
            return Interpretation(mode="tool_calls", actions=[ToolAction("set_auto_send", {"enabled": False})])
        if "автоотправ" in lowered and any(token in lowered for token in ("вкл", "включ", "включи")):
            return Interpretation(mode="tool_calls", actions=[ToolAction("set_auto_send", {"enabled": True})])
        return Interpretation(
            mode="clarify",
            clarification_question="Уточните, что именно сделать: изменить источники/время/лимит, показать настройки или сформировать дайджест?",
        )

    def _build_prompt(self, text: str, profile: UserProfile) -> str:
        settings = profile.settings
        tool_specs = json.dumps(self._toolbox.tool_specs(), ensure_ascii=False)
        current_sources = [src.url for src in settings.sources]
        prompt = f"""
Ты — AI-интерпретатор команд для Telegram-бота персонального дайджеста.
Понимай свободный русский текст и возвращай только JSON.

Текущие настройки пользователя:
- sources: {json.dumps(current_sources, ensure_ascii=False)}
- digest_time: {settings.digest_time}
- timezone: {settings.timezone}
- auto_send_enabled: {settings.auto_send_enabled}
- interests_profile: {settings.interests_profile or ""}
- temporary_focus: {settings.temporary_focus or ""}
- news_limit: {settings.news_limit}

Доступные инструменты:
{tool_specs}

Правила:
1. Если сообщение содержит только ссылку/ссылки, это add_source.
2. Если пользователь просит время типа "в 20:00" — set_digest_time.
3. Если пользователь указывает "5 новостей", "максимум 10 новостей" — set_news_limit.
4. Любые изменения настроек делай только через actions (tool_calls).
5. Если пользователь просит изменить интересы и неясно, это постоянно или временно, задай 1 уточняющий вопрос (mode=clarify).
6. Временным считать только при явных словах: "сегодня", "на этой неделе", "временно", "на этот раз".
7. Если пользователь просит "сделай дайджест сейчас" — action generate_digest_now.
8. Не выдумывай данные источников.
9. Если запрос неоднозначный — mode=clarify и один вопрос.

Формат ответа строго JSON:
{{
  "mode": "tool_calls" | "clarify" | "reply",
  "reply": "короткий ответ пользователю или null",
  "clarification_question": "вопрос или null",
  "actions": [{{"tool": "name", "arguments": {{...}}}}]
}}

Сообщение пользователя:
{text}
""".strip()
        return prompt

    def _parse_llm_payload(self, payload: dict[str, Any]) -> Interpretation:
        mode = str(payload.get("mode", "clarify"))
        if mode not in {"tool_calls", "clarify", "reply"}:
            mode = "clarify"
        actions: list[ToolAction] = []
        for item in payload.get("actions") or []:
            if not isinstance(item, dict):
                continue
            tool = str(item.get("tool", "")).strip()
            if not tool:
                continue
            arguments = item.get("arguments") or {}
            if not isinstance(arguments, dict):
                arguments = {}
            actions.append(ToolAction(tool=tool, arguments=arguments))
        reply = payload.get("reply")
        question = payload.get("clarification_question")
        return Interpretation(
            mode=mode,
            actions=actions,
            reply=str(reply) if isinstance(reply, str) else None,
            clarification_question=str(question) if isinstance(question, str) else None,
        )


class AssistantService:
    def __init__(
        self,
        interpreter: FreeTextInterpreter,
        toolbox: SettingsToolbox,
        storage,
        digest_service,
    ) -> None:
        self._interpreter = interpreter
        self._toolbox = toolbox
        self._storage = storage
        self._digest_service = digest_service

    async def handle_text(self, profile: UserProfile, text: str) -> AssistantHandleResult:
        decision = await self._interpreter.interpret(text, profile)

        if decision.mode == "clarify":
            return AssistantHandleResult(text=decision.clarification_question or "Уточните запрос")
        if decision.mode == "reply" and not decision.actions:
            return AssistantHandleResult(text=decision.reply or "Не понял запрос. Уточните, что именно изменить.")

        messages: list[str] = []
        settings_changed = False
        generated_digest: DigestGenerationResult | None = None

        for action in decision.actions:
            result = await self._toolbox.execute(profile, action.tool, action.arguments)
            messages.append(result.message)
            settings_changed = settings_changed or result.changed_settings

            if result.success and action.tool == "generate_digest_now":
                generated_digest = await self._digest_service.generate_digest(profile, hours=24)

        if not decision.actions and decision.reply:
            messages.append(decision.reply)

        if settings_changed:
            await self._storage.save_user(profile)
        elif decision.actions:
            # chat_id may have changed previously; save only if digest metadata changed elsewhere
            await self._storage.save_user(profile)

        return AssistantHandleResult(
            text="\n\n".join(msg for msg in messages if msg).strip(),
            digest=generated_digest,
        )
