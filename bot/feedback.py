from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .models import FeedbackEvent, UserProfile
from .semantic import SemanticRanker


@dataclass(slots=True)
class FeedbackPayload:
    title: str
    text: str


class FeedbackService:
    def __init__(self, semantic_ranker: SemanticRanker) -> None:
        self._semantic_ranker = semantic_ranker

    async def record_feedback(
        self,
        profile: UserProfile,
        payload: FeedbackPayload,
        kind: str,
    ) -> str:
        if kind not in {"up", "down", "less"}:
            return "Неизвестный тип реакции"

        vector, backend = await self._semantic_ranker.embed_for_feedback(
            f"{payload.title}\n{payload.text}".strip()
        )
        if not vector:
            return "Не смог обработать реакцию, попробуйте еще раз"

        learning = profile.learning
        if kind == "up":
            learning.interesting.add(vector, weight=1.0)
            msg = "Учту: буду поднимать похожие новости"
        elif kind == "down":
            learning.skip.add(vector, weight=1.0)
            msg = "Учту: такие новости буду опускать ниже"
        else:
            learning.less_like.add(vector, weight=1.5)
            msg = "Учту: такого буду показывать заметно меньше"

        learning.add_event(
            FeedbackEvent(
                ts=datetime.now(timezone.utc).isoformat(),
                kind=kind,
                title=payload.title[:160],
            )
        )
        if backend == "local":
            msg += " (локальный fallback)"
        return msg
