"""CLI application for the Spam Email Classifier."""

import argparse
from pathlib import Path

from src.classifier import SpamClassifier
from src.dataset import load_csv_dataset, train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_emails.csv"
MODEL_PATH = BASE_DIR / "models" / "spam_model.json"

DEMO_EMAILS = [
    "Congratulations! You won a free $1000 gift card. Click http://claim-now.com to claim!",
    "Hi team, please review my GitHub pull request before tomorrow's 10 AM standup.",
    "URGENT: Your bank account is suspended. Verify your PIN immediately at www.bank-alert.net.",
    "Hey, are we still meeting for lunch after the Python lab session?",
]


def print_evaluation(metrics: dict, train_count: int, test_count: int) -> None:
    """Pretty-print evaluation metrics and confusion matrix."""
    cm = metrics["confusion_matrix"]
    print("\n" + "=" * 56)
    print("  SPAM CLASSIFIER EVALUATION REPORT")
    print("=" * 56)
    print(f"  Train Samples : {train_count}")
    print(f"  Test Samples  : {test_count}")
    print("-" * 56)
    print(f"  Accuracy      : {metrics['accuracy']:.2f}%")
    print(f"  Precision     : {metrics['precision']:.2f}%")
    print(f"  Recall        : {metrics['recall']:.2f}%")
    print(f"  F1 Score      : {metrics['f1_score']:.2f}%")
    print("-" * 56)
    print("  Confusion Matrix (Test Set):")
    print(f"    Predicted SPAM | Predicted HAM")
    print(f"    Actual SPAM :   {cm['tp']:>3} (TP)     |   {cm['fn']:>3} (FN)")
    print(f"    Actual HAM  :   {cm['fp']:>3} (FP)     |   {cm['tn']:>3} (TN)")
    print("=" * 56 + "\n")


def print_prediction(text: str, result: dict) -> None:
    """Pretty-print classification result for a single email."""
    badge = "SPAM" if result["label"] == "spam" else "HAM (Legitimate)"
    preview = text if len(text) <= 68 else text[:65] + "..."
    indicators = ", ".join(result["top_indicators"]) or "N/A"

    print("\n" + "=" * 56)
    print(f"  Message     : {preview}")
    print("-" * 56)
    print(f"  Prediction  : {badge}")
    print(f"  Spam Prob.  : {result['spam_probability']:.2f}%")
    print(f"  Ham Prob.   : {result['ham_probability']:.2f}%")
    print(f"  Top Tokens  : {indicators}")
    print("=" * 56 + "\n")


def train_and_evaluate(save_model: bool = True) -> SpamClassifier:
    """Load dataset, split train/test, train model, and display metrics."""
    records = load_csv_dataset(DATA_PATH)
    train_data, test_data = train_test_split(records, test_ratio=0.2, seed=42)

    clf = SpamClassifier(alpha=1.0)
    clf.fit(train_data)
    metrics = clf.evaluate(test_data)
    print_evaluation(metrics, len(train_data), len(test_data))

    if save_model:
        # Refit on full dataset before saving for best live predictions
        clf.fit(records)
        clf.save(MODEL_PATH)
        print(f"Saved trained model to {MODEL_PATH}\n")
    return clf


def get_or_train_model() -> SpamClassifier:
    """Load saved model if present; otherwise train from dataset."""
    if MODEL_PATH.exists():
        return SpamClassifier.load(MODEL_PATH)
    return train_and_evaluate(save_model=True)


def run_demo() -> None:
    """Classify built-in sample emails for quick demonstration."""
    clf = get_or_train_model()
    for email_text in DEMO_EMAILS:
        print_prediction(email_text, clf.predict_proba(email_text))


def interactive_menu() -> None:
    """Run an interactive terminal menu."""
    while True:
        print("Spam Email Classifier (TF-IDF + Naive Bayes)")
        print("1. Classify an Email / Message")
        print("2. Train & Evaluate Model")
        print("3. Run Sample Demo Predictions")
        print("4. Exit")
        choice = input("Choose an option (1-4): ").strip()

        if choice == "1":
            text = input("Paste email or message text: ").strip()
            if text:
                clf = get_or_train_model()
                print_prediction(text, clf.predict_proba(text))
        elif choice == "2":
            train_and_evaluate(save_model=True)
        elif choice == "3":
            run_demo()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Spam Email Classifier CLI")
    parser.add_argument("--train", action="store_true", help="Train and evaluate the classifier")
    parser.add_argument("--predict", type=str, help="Classify a single email/message string")
    parser.add_argument("--demo", action="store_true", help="Run predictions on sample emails")
    args = parser.parse_args()

    if args.train:
        train_and_evaluate(save_model=True)
    elif args.predict:
        clf = get_or_train_model()
        print_prediction(args.predict, clf.predict_proba(args.predict))
    elif args.demo:
        run_demo()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
