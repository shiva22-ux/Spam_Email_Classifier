"""Text preprocessing and tokenization utilities for email classification."""

import re

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "her", "his", "i", "in", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "she", "so", "that", "the", "their",
    "them", "there", "they", "this", "to", "us", "was", "we", "were",
    "will", "with", "you", "your",
})


def clean_text(text: str) -> str:
    """Normalize email text by lowercasing and stripping URLs/punctuation."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url_token ", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\b", " num_token ", text)
    text = re.sub(r"[^a-z_\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Convert raw email text into a list of normalized tokens."""
    cleaned = clean_text(text)
    tokens = cleaned.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens
