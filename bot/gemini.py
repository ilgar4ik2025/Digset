from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)


class GeminiError(RuntimeError):
    pass


@dataclass(slots=True)
class GeminiClient:
    api_key: str
    model: str
    session: aiohttp.ClientSession | None = None
    fallback_models: tuple[str, ...] = ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash")
    embedding_model: str = "gemini-embedding-001"
    fallback_embedding_models: tuple[str, ...] = ("gemini-embedding-001", "text-embedding-004", "embedding-001")
    _embedding_cache: dict[str, list[float]] = field(default_factory=dict, init=False, repr=False)

    async def generate_text(self, prompt: str, temperature: float = 0.2) -> str:
        data = await self._generate(prompt, response_mime_type="text/plain", temperature=temperature)
        return self._extract_text(data)

    async def generate_json(self, prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        data = await self._generate(
            prompt,
            response_mime_type="application/json",
            temperature=temperature,
        )
        text = self._extract_text(data).strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise GeminiError(f"Gemini returned invalid JSON: {exc}") from exc

    async def _generate(
        self,
        prompt: str,
        *,
        response_mime_type: str,
        temperature: float,
    ) -> dict[str, Any]:
        tried_models: list[str] = []
        candidate_models = [self.model] + [m for m in self.fallback_models if m != self.model]
        last_error: GeminiError | None = None

        for model_name in candidate_models:
            tried_models.append(model_name)
            try:
                data = await self._generate_once(
                    model_name=model_name,
                    prompt=prompt,
                    response_mime_type=response_mime_type,
                    temperature=temperature,
                )
                if model_name != self.model:
                    logger.warning(
                        "Gemini model fallback activated: configured=%s, using=%s",
                        self.model,
                        model_name,
                    )
                    self.model = model_name
                return data
            except GeminiError as exc:
                last_error = exc
                message = str(exc).lower()
                # Retry only for "model not found / not supported" type errors.
                if "http 404" in message and ("not found" in message or "not supported" in message):
                    continue
                raise

        if last_error is not None:
            raise last_error
        raise GeminiError(f"Failed to call Gemini, tried models: {tried_models}")

    async def _generate_once(
        self,
        *,
        model_name: str,
        prompt: str,
        response_mime_type: str,
        temperature: float,
    ) -> dict[str, Any]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": response_mime_type,
            },
        }

        created_session = False
        session = self.session
        if session is None:
            session = aiohttp.ClientSession()
            created_session = True
        try:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                raw = await resp.text()
                if resp.status >= 400:
                    raise GeminiError(f"Gemini HTTP {resp.status} ({model_name}): {raw}")
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise GeminiError(f"Gemini response is not JSON: {exc}") from exc
        finally:
            if created_session:
                await session.close()

    def _extract_text(self, payload: dict[str, Any]) -> str:
        candidates = payload.get("candidates") or []
        if not candidates:
            raise GeminiError("Gemini returned no candidates")
        content = (candidates[0] or {}).get("content") or {}
        parts = content.get("parts") or []
        texts = [part.get("text", "") for part in parts if isinstance(part, dict)]
        combined = "".join(texts).strip()
        if not combined:
            raise GeminiError("Gemini returned empty text")
        return combined

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for idx, text in enumerate(texts):
            cache_key = self._embed_cache_key(self.embedding_model, task_type, text)
            cached = self._embedding_cache.get(cache_key)
            if cached is not None:
                results[idx] = cached
            else:
                uncached_indices.append(idx)
                uncached_texts.append(text)

        if uncached_texts:
            embeddings = await self._embed_texts_with_fallback(uncached_texts, task_type=task_type)
            for idx, text, vector in zip(uncached_indices, uncached_texts, embeddings, strict=False):
                cache_key = self._embed_cache_key(self.embedding_model, task_type, text)
                self._embedding_cache[cache_key] = vector
                results[idx] = vector

        output: list[list[float]] = []
        for item in results:
            if item is None:
                raise GeminiError("Embedding generation failed for one or more texts")
            output.append(item)
        return output

    async def _embed_texts_with_fallback(
        self,
        texts: list[str],
        *,
        task_type: str | None,
    ) -> list[list[float]]:
        candidate_models = [self.embedding_model] + [
            m for m in self.fallback_embedding_models if m != self.embedding_model
        ]
        last_error: GeminiError | None = None

        for model_name in candidate_models:
            try:
                vectors = await self._embed_texts_once(model_name, texts, task_type=task_type)
                if model_name != self.embedding_model:
                    logger.warning(
                        "Gemini embedding model fallback activated: configured=%s, using=%s",
                        self.embedding_model,
                        model_name,
                    )
                    self.embedding_model = model_name
                return vectors
            except GeminiError as exc:
                last_error = exc
                message = str(exc).lower()
                if "http 404" in message and ("not found" in message or "not supported" in message):
                    continue
                raise

        if last_error is not None:
            raise last_error
        raise GeminiError("Failed to embed texts with any embedding model")

    async def _embed_texts_once(
        self,
        model_name: str,
        texts: list[str],
        *,
        task_type: str | None,
    ) -> list[list[float]]:
        semaphore = asyncio.Semaphore(8)

        async def run_one(text: str) -> list[float]:
            async with semaphore:
                return await self._embed_one(model_name, text, task_type=task_type)

        return await asyncio.gather(*(run_one(text) for text in texts))

    async def _embed_one(
        self,
        model_name: str,
        text: str,
        *,
        task_type: str | None,
    ) -> list[float]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:embedContent?key={self.api_key}"
        )
        payload: dict[str, Any] = {
            "content": {"parts": [{"text": text}]},
        }
        if task_type:
            payload["taskType"] = task_type

        created_session = False
        session = self.session
        if session is None:
            session = aiohttp.ClientSession()
            created_session = True
        try:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                raw = await resp.text()
                if resp.status >= 400:
                    raise GeminiError(f"Gemini HTTP {resp.status} ({model_name} embed): {raw}")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise GeminiError(f"Gemini embed response is not JSON: {exc}") from exc
        finally:
            if created_session:
                await session.close()

        embedding = data.get("embedding") or {}
        values = embedding.get("values")
        if not isinstance(values, list) or not values:
            raise GeminiError("Gemini embed returned no vector")
        try:
            return [float(v) for v in values]
        except (TypeError, ValueError) as exc:
            raise GeminiError("Gemini embed returned invalid vector values") from exc

    def _embed_cache_key(self, model_name: str, task_type: str | None, text: str) -> str:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        return f"{model_name}|{task_type or ''}|{digest}"
