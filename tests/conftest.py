from __future__ import annotations

import pytest

from kb_tree_profiler import summarizer as summarizer_module


@pytest.fixture(autouse=True)
def use_local_summarizer_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        summarizer_module.HuggingFaceSummarizer,
        "summarize",
        lambda self, texts, max_words: summarizer_module._extractive_summary(texts, max_words),
    )
    monkeypatch.setattr(
        summarizer_module.HuggingFaceSummarizer,
        "keywords",
        lambda self, texts, top_k: summarizer_module._extractive_keywords(texts, top_k),
    )
    monkeypatch.setattr(
        summarizer_module.OpenAISummarizer,
        "summarize",
        lambda self, texts, max_words: summarizer_module._extractive_summary(texts, max_words),
    )
    monkeypatch.setattr(
        summarizer_module.OpenAISummarizer,
        "keywords",
        lambda self, texts, top_k: summarizer_module._extractive_keywords(texts, top_k),
    )
