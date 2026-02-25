from __future__ import annotations

import asyncio
import calendar
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from html import unescape
from urllib.parse import urlparse

import aiohttp
import feedparser
from bs4 import BeautifulSoup

from .models import FetchError, Publication, Source
from .utils import shorten_text

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CollectionResult:
    publications: list[Publication]
    errors: list[FetchError]


class SourceCollector:
    def __init__(self, session: aiohttp.ClientSession) -> None:
        self._session = session

    async def collect_recent(self, sources: list[Source], since_utc: datetime) -> CollectionResult:
        tasks = [self._collect_one(source, since_utc) for source in sources if source.enabled]
        if not tasks:
            return CollectionResult(publications=[], errors=[])

        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        publications: list[Publication] = []
        errors: list[FetchError] = []

        for result in gathered:
            if isinstance(result, Exception):
                logger.error("Unexpected source collector failure", exc_info=result)
                continue
            publications.extend(result.publications)
            errors.extend(result.errors)

        unique: dict[str, Publication] = {}
        for pub in publications:
            unique[pub.post_url] = pub

        pubs_sorted = sorted(unique.values(), key=lambda p: p.published_at, reverse=True)
        return CollectionResult(publications=pubs_sorted, errors=errors)

    async def _collect_one(self, source: Source, since_utc: datetime) -> CollectionResult:
        try:
            kind = source.kind
            if kind == "telegram_public" or self._is_telegram_url(source.url):
                pubs = await self._fetch_telegram_public(source, since_utc)
            else:
                pubs = await self._fetch_rss_or_atom(source, since_utc)
            return CollectionResult(publications=pubs, errors=[])
        except Exception as exc:  # noqa: BLE001
            return CollectionResult(publications=[], errors=[FetchError(source_url=source.url, error=str(exc))])

    async def _fetch_rss_or_atom(self, source: Source, since_utc: datetime) -> list[Publication]:
        async with self._session.get(
            source.url,
            headers={"User-Agent": "DigestBot/1.0"},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status}")
            content = await resp.read()

        parsed = feedparser.parse(content)
        if getattr(parsed, "bozo", False) and not getattr(parsed, "entries", None):
            raise RuntimeError("Некорректная RSS/Atom лента")

        feed_title = None
        if getattr(parsed, "feed", None):
            feed_title = parsed.feed.get("title")

        items: list[Publication] = []
        for entry in getattr(parsed, "entries", []):
            published = self._entry_datetime(entry)
            if published is None:
                continue
            if published < since_utc:
                continue

            raw_summary = entry.get("summary") or entry.get("description") or self._entry_content_value(entry)
            text = BeautifulSoup(unescape(raw_summary), "html.parser").get_text(" ", strip=True)
            title = (entry.get("title") or "").strip() or shorten_text(text, 120)
            post_url = (entry.get("link") or source.url).strip()
            if not post_url:
                post_url = source.url

            items.append(
                Publication(
                    source_url=source.url,
                    source_title=source.title or feed_title,
                    post_url=post_url,
                    title=title or "Публикация",
                    text=text or title or "",
                    published_at=published.astimezone(timezone.utc).isoformat(),
                    raw_id=entry.get("id"),
                )
            )

        return items

    async def _fetch_telegram_public(self, source: Source, since_utc: datetime) -> list[Publication]:
        page_url = self._telegram_public_view_url(source.url)
        async with self._session.get(
            page_url,
            headers={"User-Agent": "Mozilla/5.0 DigestBot/1.0"},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status}")
            html = await resp.text()

        soup = BeautifulSoup(html, "html.parser")
        message_nodes = soup.select(".tgme_widget_message_wrap")
        if not message_nodes:
            # Some pages render without wrapper.
            message_nodes = soup.select(".tgme_widget_message")
        if not message_nodes:
            raise RuntimeError("Не удалось найти публикации (канал приватный или формат страницы изменился)")

        publications: list[Publication] = []
        for node in message_nodes:
            container = node if "tgme_widget_message" in (node.get("class") or []) else node.select_one(".tgme_widget_message")
            if container is None:
                continue

            date_link = container.select_one(".tgme_widget_message_date")
            if date_link is None:
                date_link = node.select_one(".tgme_widget_message_date")
            if date_link is None:
                continue

            href = (date_link.get("href") or "").strip()
            if not href:
                continue

            time_el = date_link.select_one("time")
            dt = self._parse_datetime(time_el.get("datetime") if time_el else None)
            if dt is None:
                continue
            if dt < since_utc:
                continue

            text_el = container.select_one(".tgme_widget_message_text")
            if text_el is None:
                text_el = container.select_one(".tgme_widget_message_caption")
            text = text_el.get_text("\n", strip=True) if text_el else ""

            title = shorten_text(text.splitlines()[0] if text else "Публикация Telegram", 120)
            source_title = source.title or self._telegram_channel_name(source.url)

            publications.append(
                Publication(
                    source_url=source.url,
                    source_title=source_title,
                    post_url=href,
                    title=title,
                    text=shorten_text(text, 1200),
                    published_at=dt.astimezone(timezone.utc).isoformat(),
                    raw_id=href.rsplit("/", 1)[-1],
                )
            )

        return publications

    def _entry_datetime(self, entry) -> datetime | None:
        for field in ("published_parsed", "updated_parsed"):
            parsed = entry.get(field)
            if parsed:
                ts = calendar.timegm(parsed)
                return datetime.fromtimestamp(ts, tz=timezone.utc)
        return None

    def _entry_content_value(self, entry) -> str:
        content = entry.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict):
                return str(first.get("value", ""))
        return ""

    def _parse_datetime(self, value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            return None

    def _is_telegram_url(self, url: str) -> bool:
        host = urlparse(url).netloc.lower()
        return host.endswith("t.me") or host.endswith("telegram.me")

    def _telegram_public_view_url(self, url: str) -> str:
        parsed = urlparse(url)
        path = parsed.path.strip("/")
        if not path:
            raise RuntimeError("Некорректная ссылка Telegram-канала")
        if path.startswith("s/"):
            channel_path = path
        else:
            channel_path = f"s/{path}"
        return f"https://t.me/{channel_path}"

    def _telegram_channel_name(self, url: str) -> str:
        parsed = urlparse(url)
        return parsed.path.strip("/").replace("s/", "") or "Telegram"
