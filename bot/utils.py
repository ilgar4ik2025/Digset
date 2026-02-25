from __future__ import annotations

import re
from datetime import datetime
from urllib.parse import urlparse


URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)
BARE_TG_LINK_RE = re.compile(r"\b(?:t\.me|telegram\.me)/[A-Za-z0-9_][A-Za-z0-9_/]*\b", re.IGNORECASE)
TG_HANDLE_RE = re.compile(r"^@([A-Za-z0-9_]{4,})$")
TIME_RE = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
NEWS_LIMIT_RE = re.compile(
    r"(?:максимум\s*)?(\d{1,2})\s*(?:новост(?:ей|и|ь)|пункт(?:ов|а)?)",
    re.IGNORECASE,
)


def extract_urls(text: str) -> list[str]:
    urls = [match.group(0).rstrip(".,)") for match in URL_RE.finditer(text)]
    for match in BARE_TG_LINK_RE.finditer(text):
        candidate = match.group(0).rstrip(".,)")
        normalized = f"https://{candidate}"
        if normalized not in urls:
            urls.append(normalized)
    return urls


def looks_like_url_only(text: str) -> bool:
    text = text.strip()
    if not text:
        return False
    urls = extract_urls(text)
    if not urls:
        return False
    stripped = URL_RE.sub("", text).strip()
    stripped = BARE_TG_LINK_RE.sub("", stripped).strip()
    stripped = stripped.strip(",:-")
    return not stripped


def extract_time(text: str) -> str | None:
    match = TIME_RE.search(text)
    if not match:
        return None
    return f"{int(match.group(1)):02d}:{match.group(2)}"


def extract_news_limit(text: str) -> int | None:
    match = NEWS_LIMIT_RE.search(text)
    if not match:
        return None
    try:
        value = int(match.group(1))
    except ValueError:
        return None
    return value


def normalize_source_url(url: str) -> str:
    value = url.strip()
    handle_match = TG_HANDLE_RE.fullmatch(value)
    if handle_match:
        value = f"https://t.me/{handle_match.group(1)}"
    parsed = urlparse(value)
    if not parsed.scheme:
        value = f"https://{value}"
        parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Поддерживаются только http/https ссылки")
    normalized = parsed._replace(fragment="").geturl().rstrip("/")
    return normalized


def infer_source_kind(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.netloc or "").lower()
    path = (parsed.path or "").lower()
    if host.endswith("t.me") or host.endswith("telegram.me"):
        return "telegram_public"
    if any(token in path for token in (".xml", ".rss", "feed", "atom")):
        return "rss"
    return "auto"


def iso_now_utc() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def shorten_text(text: str, max_len: int = 280) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"
