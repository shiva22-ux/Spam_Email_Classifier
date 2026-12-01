"""Multinomial Naive Bayes spam classifier with TF-IDF weighting."""

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

from src.preprocessing import tokenize


class SpamClassifier:
    """Pure-Python TF-IDF + Multinomial Naive Bayes email classifier."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.class_log_priors: dict[str, float] = {}
        self.feature_log_probs: dict[str, dict[str, float]] = {}
        self.default_log_probs: dict[str, float] = {}
        self.is_trained = False

    def fit(self, records: list[tuple[str, str]]) -> None:
        """Train the classifier on (label, text) pairs."""
        if not records:
            raise ValueError("Training dataset cannot be empty.")

        tokenized = [(label, tokenize(text)) for label, text in records]
        total_docs = len(tokenized)

        doc_freq: Counter[str] = Counter()
        for _, tokens in tokenized:
            doc_freq.update(set(tokens))

        self.vocab = {word: idx for idx, word in enumerate(sorted(doc_freq))}
        vocab_size = len(self.vocab)
        self.idf = {
            word: math.log((1 + total_docs) / (1 + freq)) + 1.0
            for word, freq in doc_freq.items()
        }

        class_docs: Counter[str] = Counter(label for label, _ in tokenized)
        tfidf_sums: dict[str, Counter[str]] = {"spam": Counter(), "ham": Counter()}
        total_tfidf: dict[str, float] = {"spam": 0.0, "ham": 0.0}

        for label, tokens in tokenized:
            if not tokens:
                continue
            tf = Counter(tokens)
            for word, count in tf.items():
                weight = (1.0 + math.log(count)) * self.idf[word]
                tfidf_sums[label][word] += weight
                total_tfidf[label] += weight

        self.class_log_priors = {}
        self.feature_log_probs = {}
        self.default_log_probs = {}

        for label in ("spam", "ham"):
            count = class_docs.get(label, 0)
            if count == 0:
                raise ValueError(f"Training data must include '{label}' examples.")
            self.class_log_priors[label] = math.log(count / total_docs)
            denom = total_tfidf[label] + self.alpha * vocab_size
            self.default_log_probs[label] = math.log(self.alpha / denom)
            self.feature_log_probs[label] = {
                word: math.log((tfidf_sums[label][word] + self.alpha) / denom)
                for word in self.vocab
            }

        self.is_trained = True

    def predict_proba(self, text: str) -> dict[str, Any]:
        """Return predicted label, spam/ham probabilities, and top trigger words."""
        if not self.is_trained:
            raise RuntimeError("Classifier must be trained before calling predict_proba.")

        tokens = tokenize(text)
        tf = Counter(tokens)

        scores: dict[str, float] = {}
        token_contributions: dict[str, float] = {}

        for label in ("spam", "ham"):
            score = self.class_log_priors[label]
            for word, count in tf.items():
                if word in self.vocab:
                    tfidf = (1.0 + math.log(count)) * self.idf[word]
                    score += tfidf * self.feature_log_probs[label][word]
            scores[label] = score

        for word in tf:
            if word in self.vocab:
                token_contributions[word] = (
                    self.feature_log_probs["spam"][word]
                    - self.feature_log_probs["ham"][word]
                )

        max_score = max(scores.values())
        exp_spam = math.exp(scores["spam"] - max_score)
        exp_ham = math.exp(scores["ham"] - max_score)
        total = exp_spam + exp_ham

        spam_prob = exp_spam / total
        ham_prob = exp_ham / total
        predicted = "spam" if spam_prob >= 0.5 else "ham"

        sorted_words = sorted(
            token_contributions.items(),
            key=lambda item: item[1],
            reverse=(predicted == "spam"),
        )
        top_indicators = [w for w, _ in sorted_words[:5]]

        return {
            "label": predicted,
            "spam_probability": round(spam_prob * 100, 2),
            "ham_probability": round(ham_prob * 100, 2),
            "top_indicators": top_indicators,
        }

    def predict(self, text: str) -> str:
        """Return 'spam' or 'ham' for the given email text."""
        return self.predict_proba(text)["label"]

    def evaluate(self, records: list[tuple[str, str]]) -> dict[str, Any]:
        """Compute accuracy, precision, recall, F1 score, and confusion matrix."""
        tp = fp = tn = fn = 0
        for actual, text in records:
            pred = self.predict(text)
            if actual == "spam" and pred == "spam":
                tp += 1
            elif actual == "ham" and pred == "spam":
                fp += 1
            elif actual == "ham" and pred == "ham":
                tn += 1
            elif actual == "spam" and pred == "ham":
                fn += 1

        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        return {
            "total": total,
            "accuracy": round(accuracy * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        }

    def save(self, model_path: Path) -> None:
        """Persist the trained model parameters to JSON."""
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model.")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha": self.alpha,
            "vocab": self.vocab,
            "idf": self.idf,
            "class_log_priors": self.class_log_priors,
            "feature_log_probs": self.feature_log_probs,
            "default_log_probs": self.default_log_probs,
        }
        model_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_path: Path) -> "SpamClassifier":
        """Load a previously saved model from JSON."""
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        instance = cls(alpha=payload["alpha"])
        instance.vocab = payload["vocab"]
        instance.idf = payload["idf"]
        instance.class_log_priors = payload["class_log_priors"]
        instance.feature_log_probs = payload["feature_log_probs"]
        instance.default_log_probs = payload["default_log_probs"]
        instance.is_trained = True
        return instance
