from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol


class SummarizerBackend(Protocol):
    def summarize(self, texts: list[str], max_words: int) -> str: ...

    def keywords(self, texts: list[str], top_k: int) -> list[str]: ...


@dataclass(slots=True)
class OpenAISummarizer:
    model: str

    def summarize(self, texts: list[str], max_words: int) -> str:
        combined = "\n\n".join(texts)
        prompt = (
            "Summarize this content for a knowledge tree node in plain English. "
            f"Limit to {max_words} words.\n\n{combined[:12000]}"
        )
        try:
            from openai import OpenAI

            client = OpenAI()
            resp = client.responses.create(
                model=self.model,
                input=prompt,
                max_output_tokens=max_words * 2,
            )
            text = (resp.output_text or "").strip()
            return text or _extractive_summary(texts, max_words)
        except Exception:
            return _extractive_summary(texts, max_words)

    def keywords(self, texts: list[str], top_k: int) -> list[str]:
        combined = "\n\n".join(texts)
        prompt = f"Return {top_k} concise keywords for this content as a comma-separated list.\n\n{combined[:12000]}"
        try:
            from openai import OpenAI

            client = OpenAI()
            resp = client.responses.create(model=self.model, input=prompt, max_output_tokens=128)
            raw = (resp.output_text or "").strip()
            candidates = [p.strip().lower() for p in raw.split(",") if p.strip()]
            if candidates:
                return candidates[:top_k]
        except Exception:
            pass
        return _extractive_keywords(texts, top_k)


@dataclass(slots=True)
class HuggingFaceSummarizer:
    model: str

    def _client(self):
        from huggingface_hub import InferenceClient

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        return InferenceClient(model=self.model, token=token)

    def summarize(self, texts: list[str], max_words: int) -> str:
        combined = "\n\n".join(texts)
        prompt = (
            "Summarize this content for a knowledge tree node in plain English. "
            f"Limit to {max_words} words.\n\n{combined[:12000]}"
        )
        try:
            client = self._client()
            raw = client.text_generation(
                prompt,
                max_new_tokens=max_words * 3,
                temperature=0.2,
                do_sample=False,
            )
            text = (raw or "").strip()
            return text or _extractive_summary(texts, max_words)
        except Exception:
            return _extractive_summary(texts, max_words)

    def keywords(self, texts: list[str], top_k: int) -> list[str]:
        combined = "\n\n".join(texts)
        prompt = f"Return {top_k} concise keywords for this content as a comma-separated list.\n\n{combined[:12000]}"
        try:
            client = self._client()
            raw = client.text_generation(
                prompt,
                max_new_tokens=128,
                temperature=0.1,
                do_sample=False,
            )
            candidates = [p.strip().lower() for p in (raw or "").split(",") if p.strip()]
            if candidates:
                return candidates[:top_k]
        except Exception:
            pass
        return _extractive_keywords(texts, top_k)


def _extractive_summary(texts: list[str], max_words: int) -> str:
    content = " ".join(texts).strip()
    if not content:
        return ""
    words = content.split()
    return " ".join(words[:max_words])


def _extractive_keywords(texts: list[str], top_k: int) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", " ".join(texts).lower())
    stop = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "into",
        "about",
        "your",
        "their",
    }
    counts = Counter(t for t in tokens if t not in stop)
    return [w for w, _ in counts.most_common(top_k)]
