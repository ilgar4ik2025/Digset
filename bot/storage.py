from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .models import UserProfile, UserSettings


class UserStorage:
    def __init__(self, data_dir: Path, default_timezone: str, default_digest_time: str) -> None:
        self._base_dir = data_dir
        self._users_dir = data_dir / "users"
        self._default_timezone = default_timezone
        self._default_digest_time = default_digest_time
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._users_dir.mkdir(parents=True, exist_ok=True)

    def _user_path(self, user_id: int) -> Path:
        return self._users_dir / f"{user_id}.json"

    async def get_or_create_user(self, user_id: int, chat_id: int) -> UserProfile:
        lock = self._locks[user_id]
        async with lock:
            path = self._user_path(user_id)
            if path.exists():
                profile = UserProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
                if profile.chat_id != chat_id:
                    profile.chat_id = chat_id
                    await self._save_locked(profile)
                return profile

            now = datetime.now(timezone.utc).isoformat()
            profile = UserProfile(
                user_id=user_id,
                chat_id=chat_id,
                settings=UserSettings(
                    digest_time=self._default_digest_time,
                    timezone=self._default_timezone,
                ),
                created_at=now,
                updated_at=now,
            )
            await self._save_locked(profile)
            return profile

    async def get_user(self, user_id: int) -> UserProfile | None:
        path = self._user_path(user_id)
        if not path.exists():
            return None
        lock = self._locks[user_id]
        async with lock:
            return UserProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))

    async def save_user(self, profile: UserProfile) -> None:
        lock = self._locks[profile.user_id]
        async with lock:
            await self._save_locked(profile)

    async def _save_locked(self, profile: UserProfile) -> None:
        profile.updated_at = datetime.now(timezone.utc).isoformat()
        path = self._user_path(profile.user_id)
        path.write_text(
            json.dumps(profile.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    async def list_user_ids(self) -> list[int]:
        result: list[int] = []
        for path in self._users_dir.glob("*.json"):
            try:
                result.append(int(path.stem))
            except ValueError:
                continue
        return sorted(result)

    async def list_users(self) -> list[UserProfile]:
        users: list[UserProfile] = []
        for user_id in await self.list_user_ids():
            user = await self.get_user(user_id)
            if user is not None:
                users.append(user)
        return users
