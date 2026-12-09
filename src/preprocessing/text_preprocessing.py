"""Tweet text preprocessing following Section 3.2 of the paper.

Steps specified in the paper:
1. Lowercasing
2. Removing retweet markers (RT)
3. Removing URLs
4. Removing user mentions (@user)
5. Retaining hashtags as words by removing only the '#' symbol
6. Removing non-alphabetic characters
7. Removing extra whitespace
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Iterable


_URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"@[A-Za-z0-9_]+")
_RT_PATTERN = re.compile(r"\brt\b", flags=re.IGNORECASE)
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration flags for tweet normalization."""

    lowercase: bool = True
    remove_rt: bool = True
    remove_urls: bool = True
    remove_mentions: bool = True
    keep_hashtag_words: bool = True
    remove_non_alpha: bool = True
    normalize_whitespace: bool = True
    unescape_html: bool = True


def clean_tweet(text: str, cfg: PreprocessingConfig | None = None) -> str:
    """Clean a single tweet string according to the paper's preprocessing rules."""
    if not isinstance(text, str):
        return ""

    cfg = cfg or PreprocessingConfig()
    cleaned = html.unescape(text) if cfg.unescape_html else text

    if cfg.lowercase:
        cleaned = cleaned.lower()

    if cfg.remove_urls:
        cleaned = _URL_PATTERN.sub(" ", cleaned)

    if cfg.remove_mentions:
        cleaned = _MENTION_PATTERN.sub(" ", cleaned)

    if cfg.remove_rt:
        cleaned = _RT_PATTERN.sub(" ", cleaned)

    if cfg.keep_hashtag_words:
        cleaned = cleaned.replace("#", "")

    if cfg.remove_non_alpha:
        if not cfg.lowercase:
            cleaned = re.sub(r"[^A-Za-z\s]", " ", cleaned)
        else:
            cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)

    if cfg.normalize_whitespace:
        cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    return cleaned


def preprocess_corpus(
    texts: Iterable[str],
    cfg: PreprocessingConfig | None = None,
) -> list[str]:
    """Preprocess an iterable of raw tweet strings."""
    resolved_cfg = cfg or PreprocessingConfig()
    return [clean_tweet(t, resolved_cfg) for t in texts]


def config_from_dict(raw_cfg: dict) -> PreprocessingConfig:
    """Construct a PreprocessingConfig from a YAML config dictionary."""
    section = raw_cfg.get("preprocessing", {})
    return PreprocessingConfig(
        lowercase=bool(section.get("lowercase", True)),
        remove_rt=bool(section.get("remove_rt", True)),
        remove_urls=bool(section.get("remove_urls", True)),
        remove_mentions=bool(section.get("remove_mentions", True)),
        keep_hashtag_words=bool(section.get("keep_hashtag_words", True)),
        remove_non_alpha=bool(section.get("remove_non_alpha", True)),
        normalize_whitespace=bool(section.get("normalize_whitespace", True)),
        unescape_html=bool(section.get("unescape_html", True)),
    )
