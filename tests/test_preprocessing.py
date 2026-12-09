"""Unit tests for Section 3.2 tweet preprocessing."""

from __future__ import annotations

import unittest

from src.preprocessing.text_preprocessing import (
    PreprocessingConfig,
    clean_tweet,
    preprocess_corpus,
)


class TestTextPreprocessing(unittest.TestCase):
    def test_clean_tweet_removes_noise_and_keeps_hashtag_words(self) -> None:
        raw = "RT @someone: Check THIS out!! https://t.co/abc123 #StopHate 2025 &amp; more!!!"
        cleaned = clean_tweet(raw)
        self.assertEqual(cleaned, "check this out stophate more")

    def test_non_string_returns_empty(self) -> None:
        self.assertEqual(clean_tweet(None), "")  # type: ignore[arg-type]

    def test_preprocess_corpus_batch(self) -> None:
        tweets = ["RT @a: Hello #World!", "Visit www.example.org 123"]
        out = preprocess_corpus(tweets, PreprocessingConfig())
        self.assertEqual(out, ["hello world", "visit"])


if __name__ == "__main__":
    unittest.main()
