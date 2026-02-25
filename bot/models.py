from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Source:
    url: str
    title: str | None = None
    kind: str = "auto"
    enabled: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Source":
        return cls(
            url=str(data["url"]),
            title=data.get("title"),
            kind=str(data.get("kind", "auto")),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass(slots=True)
class UserSettings:
    sources: list[Source] = field(default_factory=list)
    digest_time: str = "19:30"
    timezone: str = "Europe/Moscow"
    auto_send_enabled: bool = True
    interests_profile: str = ""
    temporary_focus: str | None = None
    news_limit: int = 10

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UserSettings":
        sources_raw = data.get("sources") or []
        return cls(
            sources=[Source.from_dict(item) for item in sources_raw if isinstance(item, dict)],
            digest_time=str(data.get("digest_time", "19:30")),
            timezone=str(data.get("timezone", "Europe/Moscow")),
            auto_send_enabled=bool(data.get("auto_send_enabled", True)),
            interests_profile=str(data.get("interests_profile", "")),
            temporary_focus=data.get("temporary_focus"),
            news_limit=int(data.get("news_limit", 10)),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass(slots=True)
class OnboardingState:
    active: bool = True
    step: str = "sources"

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "OnboardingState":
        if not isinstance(data, dict):
            return cls()
        return cls(
            active=bool(data.get("active", True)),
            step=str(data.get("step", "sources")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VectorBucket:
    sum_vector: list[float] = field(default_factory=list)
    count: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "VectorBucket":
        if not isinstance(data, dict):
            return cls()
        raw_sum = data.get("sum_vector") or []
        vector: list[float] = []
        if isinstance(raw_sum, list):
            for value in raw_sum:
                try:
                    vector.append(float(value))
                except (TypeError, ValueError):
                    continue
        try:
            count = int(data.get("count", 0))
        except (TypeError, ValueError):
            count = 0
        return cls(sum_vector=vector, count=max(0, count))

    def to_dict(self) -> dict[str, Any]:
        return {"sum_vector": self.sum_vector, "count": self.count}

    def add(self, vector: list[float], weight: float = 1.0) -> None:
        if not vector:
            return
        if not self.sum_vector:
            self.sum_vector = [0.0 for _ in vector]
        if len(self.sum_vector) != len(vector):
            # Dimension mismatch (e.g. embedding model changed). Reset bucket to avoid broken math.
            self.sum_vector = [0.0 for _ in vector]
            self.count = 0
        for idx, value in enumerate(vector):
            self.sum_vector[idx] += float(value) * float(weight)
        self.count += 1

    def mean_vector(self) -> list[float] | None:
        if self.count <= 0 or not self.sum_vector:
            return None
        return [value / self.count for value in self.sum_vector]


@dataclass(slots=True)
class FeedbackEvent:
    ts: str
    kind: str
    title: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeedbackEvent":
        return cls(
            ts=str(data.get("ts", "")),
            kind=str(data.get("kind", "")),
            title=str(data.get("title", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LearningProfile:
    interesting: VectorBucket = field(default_factory=VectorBucket)
    skip: VectorBucket = field(default_factory=VectorBucket)
    less_like: VectorBucket = field(default_factory=VectorBucket)
    recent_feedback: list[FeedbackEvent] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "LearningProfile":
        if not isinstance(data, dict):
            return cls()
        recent: list[FeedbackEvent] = []
        for item in data.get("recent_feedback") or []:
            if isinstance(item, dict):
                recent.append(FeedbackEvent.from_dict(item))
        return cls(
            interesting=VectorBucket.from_dict(data.get("interesting")),
            skip=VectorBucket.from_dict(data.get("skip")),
            less_like=VectorBucket.from_dict(data.get("less_like")),
            recent_feedback=recent[:50],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "interesting": self.interesting.to_dict(),
            "skip": self.skip.to_dict(),
            "less_like": self.less_like.to_dict(),
            "recent_feedback": [item.to_dict() for item in self.recent_feedback[:50]],
        }

    def add_event(self, event: FeedbackEvent) -> None:
        self.recent_feedback.insert(0, event)
        del self.recent_feedback[50:]


@dataclass(slots=True)
class UserProfile:
    user_id: int
    chat_id: int
    settings: UserSettings
    onboarding: OnboardingState = field(default_factory=OnboardingState)
    learning: LearningProfile = field(default_factory=LearningProfile)
    last_auto_digest_local_date: str | None = None
    created_at: str | None = None
    updated_at: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UserProfile":
        settings = UserSettings.from_dict(data.get("settings") or {})
        onboarding_data = data.get("onboarding")
        onboarding = OnboardingState.from_dict(onboarding_data)
        if onboarding_data is None:
            baseline_ready = bool(
                settings.sources
                and settings.interests_profile
                and settings.digest_time
                and settings.timezone
                and settings.news_limit
            )
            if baseline_ready:
                onboarding.active = False
                onboarding.step = "done"
        return cls(
            user_id=int(data["user_id"]),
            chat_id=int(data.get("chat_id", data["user_id"])),
            settings=settings,
            onboarding=onboarding,
            learning=LearningProfile.from_dict(data.get("learning")),
            last_auto_digest_local_date=data.get("last_auto_digest_local_date"),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "chat_id": self.chat_id,
            "settings": self.settings.to_dict(),
            "onboarding": self.onboarding.to_dict(),
            "learning": self.learning.to_dict(),
            "last_auto_digest_local_date": self.last_auto_digest_local_date,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class Publication:
    source_url: str
    source_title: str | None
    post_url: str
    title: str
    text: str
    published_at: str
    raw_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FetchError:
    source_url: str
    error: str


@dataclass(slots=True)
class DigestLink:
    title: str
    url: str


@dataclass(slots=True)
class DigestItemView:
    title: str
    summary: str
    why_important: str
    time_label: str
    sources: list[DigestLink] = field(default_factory=list)


@dataclass(slots=True)
class DigestView:
    short_summary: list[str] = field(default_factory=list)
    items: list[DigestItemView] = field(default_factory=list)
    trends: list[str] = field(default_factory=list)
    watch_more: list[DigestLink] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DigestGenerationResult:
    ok: bool
    markdown: str
    fetched_publications: int = 0
    relevant_publications: int = 0
    errors: list[FetchError] = field(default_factory=list)
    note: str | None = None
    view: DigestView | None = None
