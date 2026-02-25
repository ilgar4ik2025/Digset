from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from aiogram import Bot

from .digest_accordion import digest_accordion_store, send_digest_to_chat
from .models import UserProfile
from .storage import UserStorage

logger = logging.getLogger(__name__)


class DigestScheduler:
    def __init__(self, bot: Bot, storage: UserStorage, digest_service, poll_interval_sec: int = 30) -> None:
        self._bot = bot
        self._storage = storage
        self._digest_service = digest_service
        self._poll_interval_sec = poll_interval_sec
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run(), name="digest_scheduler")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    async def _run(self) -> None:
        logger.info("Digest scheduler started")
        try:
            while not self._stop_event.is_set():
                await self._tick()
                await asyncio.sleep(self._poll_interval_sec)
        except asyncio.CancelledError:
            logger.info("Digest scheduler cancelled")
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Digest scheduler crashed")
        finally:
            logger.info("Digest scheduler stopped")

    async def _tick(self) -> None:
        users = await self._storage.list_users()
        now_utc = datetime.now(timezone.utc)
        for user in users:
            if not self._should_send_now(user, now_utc):
                continue
            await self._send_scheduled_digest(user, now_utc)

    def _should_send_now(self, user: UserProfile, now_utc: datetime) -> bool:
        s = user.settings
        if not s.auto_send_enabled:
            return False
        if not s.sources:
            return False
        try:
            local_tz = ZoneInfo(s.timezone)
        except Exception:  # noqa: BLE001
            return False
        now_local = now_utc.astimezone(local_tz)
        hhmm = now_local.strftime("%H:%M")
        if hhmm != s.digest_time:
            return False
        local_date = now_local.date().isoformat()
        return user.last_auto_digest_local_date != local_date

    async def _send_scheduled_digest(self, user: UserProfile, now_utc: datetime) -> None:
        try:
            digest = await self._digest_service.generate_digest(user, hours=24)
            await send_digest_to_chat(self._bot, user.chat_id, digest, digest_accordion_store)
            local_date = now_utc.astimezone(ZoneInfo(user.settings.timezone)).date().isoformat()
            user.last_auto_digest_local_date = local_date
            await self._storage.save_user(user)
            logger.info("Scheduled digest sent to user=%s", user.user_id)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to send scheduled digest to user=%s", user.user_id)
