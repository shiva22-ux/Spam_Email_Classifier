"""Dataset loading and deterministic train/test splitting helpers."""

import csv
from pathlib import Path
import random


def load_csv_dataset(csv_path: Path) -> list[tuple[str, str]]:
    """Load (label, text) pairs from a CSV file with 'label' and 'text' columns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    records: list[tuple[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = (row.get("label") or "").strip().lower()
            text = (row.get("text") or "").strip()
            if label in {"spam", "ham"} and text:
                records.append((label, text))

    if not records:
        raise ValueError(f"No valid spam/ham rows found in {csv_path}")
    return records


def train_test_split(
    records: list[tuple[str, str]],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Stratified-style deterministic split into training and testing sets."""
    spam = [r for r in records if r[0] == "spam"]
    ham = [r for r in records if r[0] == "ham"]

    rng = random.Random(seed)
    rng.shuffle(spam)
    rng.shuffle(ham)

    spam_cut = max(1, int(len(spam) * (1 - test_ratio)))
    ham_cut = max(1, int(len(ham) * (1 - test_ratio)))

    train = spam[:spam_cut] + ham[:ham_cut]
    test = spam[spam_cut:] + ham[ham_cut:]

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test
