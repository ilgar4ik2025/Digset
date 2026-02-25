from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass

from .gemini import GeminiClient, GeminiError
from .models import Publication, UserProfile

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SemanticScore:
    total: float = 0.0
    query: float = 0.0
    feedback: float = 0.0
    backend: str = "none"


class SemanticRanker:
    def __init__(self, gemini: GeminiClient) -> None:
        self._gemini = gemini

    async def score_publications(
        self,
        profile: UserProfile,
        publications: list[Publication],
    ) -> dict[str, SemanticScore]:
        if not publications:
            return {}

        query_text = self._build_query_text(profile)
        learning = profile.learning
        has_feedback = any(
            bucket.count > 0
            for bucket in (learning.interesting, learning.skip, learning.less_like)
        )
        if not query_text and not has_feedback:
            return {}

        texts = [self._publication_text(pub) for pub in publications]
        query_texts: list[str] = []
        query_index = -1
        if query_text:
            query_index = len(query_texts)
            query_texts.append(query_text)

        try:
            doc_vectors = await self._gemini.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
            query_vec = None
            if query_texts:
                query_vec = (await self._gemini.embed_texts(query_texts, task_type="RETRIEVAL_QUERY"))[query_index]
            backend = "gemini"
        except GeminiError as exc:
            logger.warning("Semantic embeddings unavailable, falling back to local hashed vectors: %s", exc)
            doc_vectors = [self._local_hash_embedding(text) for text in texts]
            query_vec = self._local_hash_embedding(query_text) if query_text else None
            backend = "local"

        positive_vec = learning.interesting.mean_vector()
        negative_vec = learning.skip.mean_vector()
        less_vec = learning.less_like.mean_vector()

        # If stored vectors have dimensions from another embedding model, ignore them safely.
        vector_dim = len(doc_vectors[0]) if doc_vectors else 0
        if positive_vec and len(positive_vec) != vector_dim:
            positive_vec = None
        if negative_vec and len(negative_vec) != vector_dim:
            negative_vec = None
        if less_vec and len(less_vec) != vector_dim:
            less_vec = None

        scores: dict[str, SemanticScore] = {}
        for pub, vec in zip(publications, doc_vectors, strict=False):
            q = self._cosine(query_vec, vec) if query_vec else 0.0
            p = self._cosine(positive_vec, vec) if positive_vec else 0.0
            n = self._cosine(negative_vec, vec) if negative_vec else 0.0
            m = self._cosine(less_vec, vec) if less_vec else 0.0
            feedback = (0.9 * p) - (0.8 * n) - (1.3 * m)
            total = (1.8 * q) + feedback
            scores[pub.post_url] = SemanticScore(total=total, query=q, feedback=feedback, backend=backend)
        return scores

    async def embed_for_feedback(self, text: str) -> tuple[list[float], str]:
        clean = " ".join((text or "").split())
        if not clean:
            return [], "none"
        try:
            vec = (await self._gemini.embed_texts([clean], task_type="RETRIEVAL_DOCUMENT"))[0]
            return vec, "gemini"
        except GeminiError as exc:
            logger.warning("Feedback embedding fallback to local hashed vector: %s", exc)
            return self._local_hash_embedding(clean), "local"

    def _build_query_text(self, profile: UserProfile) -> str:
        parts: list[str] = []
        interests = (profile.settings.interests_profile or "").strip()
        if interests:
            parts.append(f"Постоянные интересы: {interests}")
        focus = (profile.settings.temporary_focus or "").strip()
        if focus and not self._looks_like_duration(focus):
            parts.append(f"Временный фокус: {focus}")
        return "\n".join(parts).strip()

    def _publication_text(self, pub: Publication) -> str:
        title = (pub.title or "").strip()
        text = (pub.text or "").strip()
        return f"{title}\n{text}"[:4000]

    def _cosine(self, a: list[float] | None, b: list[float] | None) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = 0.0
        na = 0.0
        nb = 0.0
        for x, y in zip(a, b, strict=False):
            dot += x * y
            na += x * x
            nb += y * y
        if na <= 0 or nb <= 0:
            return 0.0
        return dot / (math.sqrt(na) * math.sqrt(nb))

    def _local_hash_embedding(self, text: str, dim: int = 256) -> list[float]:
        vec = [0.0] * dim
        tokens = re.findall(r"[a-zA-Zа-яА-Я0-9_+-]{2,}", (text or "").lower())
        if not tokens:
            return vec
        for token in tokens:
            h = hashlib.sha1(token.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "big") % dim
            sign = 1.0 if (h[4] % 2 == 0) else -1.0
            vec[idx] += sign
        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def _looks_like_duration(self, text: str) -> bool:
        return bool(
            re.match(
                r"^\s*(?:на\s+)?\d+\s*(?:д(?:н(?:я|ей)?|ень)?|нед(?:ел[юьи])?|час(?:а|ов)?)\s*$",
                text,
                flags=re.IGNORECASE,
            )
        )
