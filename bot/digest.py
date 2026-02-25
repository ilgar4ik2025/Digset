from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Any
from zoneinfo import ZoneInfo

from .gemini import GeminiClient, GeminiError
from .models import DigestGenerationResult, DigestItemView, DigestLink, DigestView, Publication, UserProfile
from .semantic import SemanticRanker, SemanticScore
from .source_fetchers import SourceCollector
from .utils import shorten_text

logger = logging.getLogger(__name__)

DURATION_LIKE_RE = re.compile(
    r"^\s*(?:на\s+)?\d+\s*(?:д(?:н(?:я|ей)?|ень)?|нед(?:ел[юьи])?|час(?:а|ов)?)\s*$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class _RankedItem:
    title: str
    summary: str
    why_important: str
    source_ids: list[int]


class DigestService:
    def __init__(
        self,
        collector: SourceCollector,
        gemini: GeminiClient,
        semantic_ranker: SemanticRanker | None = None,
    ) -> None:
        self._collector = collector
        self._gemini = gemini
        self._semantic_ranker = semantic_ranker

    async def generate_digest(self, profile: UserProfile, hours: int = 24) -> DigestGenerationResult:
        settings = profile.settings
        if not settings.sources:
            return DigestGenerationResult(
                ok=True,
                markdown="Список источников пуст. Добавьте ссылку на канал/ленту, и затем попросите сделать дайджест.",
            )

        since_utc = datetime.now(timezone.utc) - timedelta(hours=hours)
        collection = await self._collector.collect_recent(settings.sources, since_utc)

        if not collection.publications:
            no_data = "За последние 24 часа значимых публикаций по теме не найдено"
            if collection.errors:
                error_lines = "\n".join(f"- {err.source_url}: {err.error}" for err in collection.errors[:5])
                no_data += f"\n\nНе удалось получить часть источников:\n{error_lines}"
            return DigestGenerationResult(
                ok=True,
                markdown=no_data,
                fetched_publications=0,
                relevant_publications=0,
                errors=collection.errors,
            )

        semantic_scores: dict[str, SemanticScore] = {}
        if self._semantic_ranker is not None:
            try:
                semantic_scores = await self._semantic_ranker.score_publications(profile, collection.publications)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Semantic ranking failed: %s", exc)

        ranked_payload = await self._rank_and_dedupe_with_gemini(profile, collection.publications, semantic_scores)
        if ranked_payload is None:
            ranked_payload = self._fallback_rank_and_dedupe(profile, collection.publications, semantic_scores)

        markdown, relevant_count, view = self._format_markdown(
            profile,
            collection.publications,
            ranked_payload,
            hours=hours,
        )
        if collection.errors:
            error_lines = "\n".join(f"- {err.source_url}: {err.error}" for err in collection.errors[:5])
            markdown = f"{markdown}\n\nНе удалось получить часть источников:\n{error_lines}"
            if view is not None:
                view.notes.append("Не удалось получить часть источников. См. список ошибок внизу.")
        return DigestGenerationResult(
            ok=True,
            markdown=markdown,
            fetched_publications=len(collection.publications),
            relevant_publications=relevant_count,
            errors=collection.errors,
            view=view,
        )

    async def _rank_and_dedupe_with_gemini(
        self,
        profile: UserProfile,
        publications: list[Publication],
        semantic_scores: dict[str, SemanticScore],
    ) -> dict[str, Any] | None:
        limited = publications[:120]
        posts = []
        for idx, pub in enumerate(limited, start=1):
            sem = semantic_scores.get(pub.post_url, SemanticScore())
            posts.append(
                {
                    "id": idx,
                    "title": shorten_text(pub.title, 180),
                    "text": shorten_text(pub.text, 700),
                    "published_at": pub.published_at,
                    "post_url": pub.post_url,
                    "source_url": pub.source_url,
                    "source_title": pub.source_title or "",
                    "semantic_score": round(sem.total, 4),
                    "semantic_query_score": round(sem.query, 4),
                    "semantic_feedback_score": round(sem.feedback, 4),
                }
            )

        s = profile.settings
        effective_focus = self._sanitize_temporary_focus(s.temporary_focus)
        prompt = f"""
Ты готовишь персональный дайджест на русском языке по публикациям пользователя.
Используй ТОЛЬКО данные из списка публикаций. Не добавляй факты извне.
Нужно:
- отобрать релевантные публикации по профилю интересов и временному фокусу;
- если задан профиль интересов, не включай нерелевантные новости только ради заполнения лимита;
- объединить семантические дубликаты (одно событие из разных источников = один пункт);
- выбрать не более {s.news_limit} пунктов;
- учитывать релевантность, новизну, значимость и разнообразие тем.
- если релевантных публикаций нет, верни items пустым.
- в source_ids для каждого пункта перечисли ВСЕ id публикаций, относящихся к событию.
- если можешь определить оригинал vs репост, поставь оригинал первым в source_ids.
- summary делай содержательным: 2-4 предложения, не одно короткое.
- why_important объясняй через интересы пользователя (если профиль задан).
- Используй semantic_score как дополнительную подсказку релевантности, но не как единственный критерий.

Профиль интересов: {s.interests_profile or "(не задан)"}
Временный фокус: {effective_focus or "(нет)"}
Лимит новостей: {s.news_limit}

Публикации JSON:
{json.dumps(posts, ensure_ascii=False)}

Верни строго JSON:
{{
  "short_summary": ["3-7 коротких пунктов"],
  "items": [
    {{
      "title": "краткий заголовок/суть",
      "summary": "1-3 предложения по сути события",
      "why_important": "1 предложение почему это важно",
      "source_ids": [1,2,3],
      "trend_tags": ["тег1","тег2"]
    }}
  ],
  "trends": ["повторяющаяся тема 1", "повторяющаяся тема 2"],
  "watch_more_source_ids": [4,9,12]
}}
""".strip()

        try:
            payload = await self._gemini.generate_json(prompt, temperature=0.1)
            return payload if isinstance(payload, dict) else None
        except GeminiError as exc:
            logger.warning("Gemini digest ranking failed: %s", exc)
            return None

    def _fallback_rank_and_dedupe(
        self,
        profile: UserProfile,
        publications: list[Publication],
        semantic_scores: dict[str, SemanticScore],
    ) -> dict[str, Any]:
        settings = profile.settings
        interest_keywords = self._extract_keywords(settings.interests_profile or "")
        focus_keywords = self._extract_keywords(self._sanitize_temporary_focus(settings.temporary_focus) or "")
        keywords = interest_keywords | focus_keywords
        has_learning = any(
            bucket.count > 0
            for bucket in (profile.learning.interesting, profile.learning.skip, profile.learning.less_like)
        )

        scored: list[tuple[float, Publication]] = []
        for pub in publications:
            text = f"{pub.title} {pub.text}".lower()
            score = 0.0
            if not keywords:
                score = 1.0
            else:
                for kw in interest_keywords:
                    if kw in text:
                        score += 2.0
                for kw in focus_keywords:
                    if kw in text:
                        score += 1.5
                # Light bonus for title hits.
                title_text = (pub.title or "").lower()
                for kw in interest_keywords | focus_keywords:
                    if kw in title_text:
                        score += 0.5
            sem = semantic_scores.get(pub.post_url)
            if sem is not None:
                score += sem.total * 3.0
                # If user has explicit interests/focus and this post is semantically far, suppress it.
                if keywords and sem.query < 0.06 and score < 1.0:
                    continue
                # Strong "less like this" feedback should suppress weak matches.
                if sem.feedback < -0.35 and score < 2.0:
                    continue
            if score > 0:
                scored.append((score, pub))

        scored.sort(key=lambda item: (item[0], item[1].published_at), reverse=True)
        if keywords or has_learning:
            candidate_pubs = [pub for _, pub in scored]
        else:
            candidate_pubs = [pub for _, pub in scored] or publications[: settings.news_limit * 3]

        groups: list[list[Publication]] = []
        for pub in candidate_pubs:
            placed = False
            for group in groups:
                if self._is_similar_event(pub, group[0]):
                    group.append(pub)
                    placed = True
                    break
            if not placed:
                groups.append([pub])
            if len(groups) >= settings.news_limit * 2:
                break

        items = []
        for group in groups[: settings.news_limit]:
            head = sorted(group, key=lambda p: p.published_at)[-1]
            merged_text = self._merge_group_text(group)
            items.append(
                {
                    "title": shorten_text(head.title, 140),
                    "summary": self._build_fallback_summary(merged_text or head.text or head.title),
                    "why_important": self._fallback_why_important(profile, group),
                    "source_ids": [publications.index(pub) + 1 for pub in group if pub in publications],
                    "trend_tags": [],
                }
            )

        short_summary = [item["title"] for item in items[: min(5, len(items))]]
        return {
            "short_summary": short_summary,
            "items": items,
            "trends": [],
            "watch_more_source_ids": [],
        }

    def _format_markdown(
        self,
        profile: UserProfile,
        publications: list[Publication],
        payload: dict[str, Any],
        *,
        hours: int,
    ) -> tuple[str, int, DigestView]:
        indexed_publications = {idx: pub for idx, pub in enumerate(publications, start=1)}

        raw_items = payload.get("items") if isinstance(payload, dict) else []
        items: list[_RankedItem] = []
        used_pub_ids: set[int] = set()
        for raw in raw_items or []:
            if not isinstance(raw, dict):
                continue
            source_ids = []
            for item in raw.get("source_ids") or []:
                try:
                    pid = int(item)
                except (TypeError, ValueError):
                    continue
                if pid in indexed_publications:
                    source_ids.append(pid)
            source_ids = list(dict.fromkeys(source_ids))
            if not source_ids:
                continue
            used_pub_ids.update(source_ids)
            items.append(
                _RankedItem(
                    title=str(raw.get("title") or "Новость"),
                    summary=str(raw.get("summary") or ""),
                    why_important=str(raw.get("why_important") or ""),
                    source_ids=source_ids,
                )
            )

        items = items[: profile.settings.news_limit]

        if not items:
            return "За последние 24 часа значимых публикаций по теме не найдено", 0, DigestView()

        tz_name = profile.settings.timezone
        try:
            local_tz = ZoneInfo(tz_name)
        except Exception:  # noqa: BLE001
            local_tz = timezone.utc

        lines: list[str] = []
        view = DigestView()
        lines.append("1. Короткий итог дня")
        short_summary = payload.get("short_summary") if isinstance(payload, dict) else []
        summary_items = [str(x).strip() for x in (short_summary or []) if str(x).strip()]
        if not summary_items:
            summary_items = [item.title for item in items[: min(5, len(items))]]
        for point in summary_items[:7]:
            lines.append(f"- {point}")
            view.short_summary.append(point)

        lines.append("")
        lines.append(f"2. Основные новости (до {profile.settings.news_limit})")

        for item in items:
            pubs = [indexed_publications[pid] for pid in item.source_ids if pid in indexed_publications]
            if not pubs:
                continue
            latest_dt = max(self._safe_dt(pub.published_at) for pub in pubs)
            time_str = latest_dt.astimezone(local_tz).strftime("%Y-%m-%d %H:%M")
            view_item_sources: list[DigestLink] = []

            lines.append(f"- {item.title}")
            if item.summary:
                lines.append(f"  {item.summary}")
            if item.why_important:
                lines.append(f"  Почему это важно: {item.why_important}")
            lines.append(f"  Время: {time_str} ({tz_name})")
            lines.append("  Оригинальные источники:")
            for pub in pubs:
                source_label = pub.source_title or pub.source_url
                lines.append(f"  - {source_label}: {pub.post_url}")
                view_item_sources.append(DigestLink(title=source_label, url=pub.post_url))
            view.items.append(
                DigestItemView(
                    title=item.title,
                    summary=item.summary,
                    why_important=item.why_important,
                    time_label=f"{time_str} ({tz_name})",
                    sources=view_item_sources,
                )
            )

        trends = payload.get("trends") if isinstance(payload, dict) else []
        trend_list = [str(x).strip() for x in (trends or []) if str(x).strip()]
        lines.append("")
        lines.append("3. Повторяющиеся темы / тренды")
        if trend_list:
            for trend in trend_list[:5]:
                lines.append(f"- {trend}")
                view.trends.append(trend)
        else:
            lines.append("- Явно выраженных повторяющихся тем не выделено")

        lines.append("")
        lines.append("4. Что посмотреть отдельно")
        watch_ids = payload.get("watch_more_source_ids") if isinstance(payload, dict) else []
        watch_added = 0
        seen_watch: set[int] = set()
        for raw_id in watch_ids or []:
            try:
                pid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if pid in used_pub_ids or pid in seen_watch:
                continue
            pub = indexed_publications.get(pid)
            if pub is None:
                continue
            seen_watch.add(pid)
            lines.append(f"- {pub.title}: {pub.post_url}")
            view.watch_more.append(DigestLink(title=pub.title, url=pub.post_url))
            watch_added += 1
            if watch_added >= 3:
                break
        if watch_added == 0:
            for pid, pub in indexed_publications.items():
                if pid in used_pub_ids:
                    continue
                lines.append(f"- {pub.title}: {pub.post_url}")
                view.watch_more.append(DigestLink(title=pub.title, url=pub.post_url))
                watch_added += 1
                if watch_added >= 3:
                    break
        if watch_added == 0:
            lines.append("- Нет дополнительных ссылок")

        if len(items) < profile.settings.news_limit:
            lines.append("")
            lines.append(
                f"Найдено релевантных новостей меньше лимита: {len(items)} из {profile.settings.news_limit}."
            )

        if hours != 24:
            lines.append(f"(Период: последние {hours} часов)")

        return "\n".join(lines).strip(), len(items), view

    def _safe_dt(self, iso_value: str) -> datetime:
        try:
            return datetime.fromisoformat(iso_value.replace("Z", "+00:00"))
        except ValueError:
            return datetime.now(timezone.utc)

    def _extract_keywords(self, text: str) -> set[str]:
        words = re.findall(r"[a-zA-Zа-яА-Я0-9][a-zA-Zа-яА-Я0-9+-]{1,}", text.lower())
        stop = {
            "про",
            "для",
            "это",
            "как",
            "что",
            "все",
            "всё",
            "или",
            "сегодня",
            "неделе",
            "неделя",
            "недель",
            "день",
            "дня",
            "дней",
            "час",
            "часа",
            "часов",
            "временный",
            "фокус",
            "сейчас",
            "раз",
            "этот",
            "раза",
            "на",
            "по",
        }
        result: set[str] = set()
        for word in words:
            if word in stop:
                continue
            if word.isdigit():
                continue
            # Allow short, meaningful tokens like "ai", but filter generic 1-2 char noise.
            if len(word) < 3 and word not in {"ai", "ml", "vc"}:
                continue
            result.add(word)
        return result

    def _sanitize_temporary_focus(self, focus: str | None) -> str | None:
        if not focus:
            return None
        text = focus.strip()
        if not text:
            return None
        if DURATION_LIKE_RE.match(text):
            return None
        return text

    def _merge_group_text(self, group: list[Publication]) -> str:
        chunks: list[str] = []
        seen: set[str] = set()
        for pub in group:
            chunk = " ".join((pub.text or "").split())
            if not chunk:
                continue
            key = shorten_text(chunk.lower(), 250)
            if key in seen:
                continue
            seen.add(key)
            chunks.append(chunk)
            if len(chunks) >= 2:
                break
        return "\n".join(chunks)

    def _build_fallback_summary(self, text: str) -> str:
        clean = " ".join((text or "").split())
        if not clean:
            return ""
        parts = re.split(r"(?<=[.!?])\s+", clean)
        selected: list[str] = []
        total = 0
        for part in parts:
            part = part.strip()
            if not part:
                continue
            selected.append(part)
            total += len(part)
            if total >= 420 or len(selected) >= 4:
                break
        if selected:
            return shorten_text(" ".join(selected), 650)
        return shorten_text(clean, 650)

    def _fallback_why_important(self, profile: UserProfile, group: list[Publication]) -> str:
        keywords = self._extract_keywords(profile.settings.interests_profile or "")
        if not keywords:
            return "Попало в дайджест по новизне и значимости среди выбранных источников."
        text = " ".join(f"{p.title} {p.text}" for p in group).lower()
        matched = [kw for kw in sorted(keywords) if kw in text][:3]
        if matched:
            return f"Связано с вашим профилем интересов: {', '.join(matched)}."
        return "Отобрано как потенциально релевантное по содержанию и новизне."

    def _is_similar_event(self, a: Publication, b: Publication) -> bool:
        if a.post_url == b.post_url:
            return True
        title_a = (a.title or "").lower()
        title_b = (b.title or "").lower()
        if not title_a or not title_b:
            return False
        ratio = SequenceMatcher(a=title_a, b=title_b).ratio()
        if ratio >= 0.82:
            return True
        combined_a = shorten_text(f"{a.title} {a.text}".lower(), 300)
        combined_b = shorten_text(f"{b.title} {b.text}".lower(), 300)
        return SequenceMatcher(a=combined_a, b=combined_b).ratio() >= 0.86
