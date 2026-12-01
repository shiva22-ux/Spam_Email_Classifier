"""Unit tests for the Spam Email Classifier."""

from pathlib import Path
import tempfile
import unittest

from src.classifier import SpamClassifier
from src.dataset import load_csv_dataset, train_test_split
from src.preprocessing import tokenize


class SpamClassifierTests(unittest.TestCase):
    def test_tokenize_normalizes_urls_numbers_and_stopwords(self) -> None:
        tokens = tokenize("WIN $500 now! Visit https://spam-site.com for your prize.")
        self.assertIn("win", tokens)
        self.assertIn("num_token", tokens)
        self.assertIn("url_token", tokens)
        self.assertNotIn("for", tokens)
        self.assertNotIn("your", tokens)

    def test_train_evaluate_and_predict(self) -> None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "sample_emails.csv"
        records = load_csv_dataset(data_path)
        train_data, test_data = train_test_split(records, test_ratio=0.2, seed=42)

        clf = SpamClassifier()
        clf.fit(train_data)
        metrics = clf.evaluate(test_data)

        self.assertGreaterEqual(metrics["accuracy"], 80.0)
        spam_res = clf.predict_proba("Congratulations! Claim your free cash prize at http://win.com")
        ham_res = clf.predict_proba("Hi team, please review the pull request before our meeting.")
        self.assertEqual(spam_res["label"], "spam")
        self.assertEqual(ham_res["label"], "ham")

    def test_save_and_load_model(self) -> None:
        records = [
            ("spam", "Free money prize click link now"),
            ("spam", "Urgent account suspended verify password"),
            ("ham", "Team meeting scheduled for tomorrow morning"),
            ("ham", "Please review the attached project report"),
        ]
        clf = SpamClassifier()
        clf.fit(records)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.json"
            clf.save(model_path)
            loaded = SpamClassifier.load(model_path)
            self.assertEqual(loaded.predict("Free prize click now"), "spam")
            self.assertEqual(loaded.predict("Project report meeting tomorrow"), "ham")


if __name__ == "__main__":
    unittest.main()
