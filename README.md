# Spam_Email_Classifier

A modular Python NLP & Machine Learning project that classifies emails and messages as **SPAM** or **HAM (Legitimate)** using **TF-IDF feature weighting** and a **Multinomial Naive Bayes** classifier—implemented with zero third-party dependencies.

## Features
- **Text Preprocessing (`src/preprocessing.py`):** Lowercasing, URL/number normalization (`url_token`, `num_token`), punctuation stripping, and stopword removal.
- **TF-IDF + Multinomial Naive Bayes (`src/classifier.py`):** Computes TF-IDF weights, Laplace-smoothed log-probabilities, confidence scores, top trigger tokens, and JSON model persistence.
- **Evaluation & Confusion Matrix (`src/dataset.py`, `main.py`):** Stratified train/test split with Accuracy, Precision, Recall, F1 Score, and a formatted terminal confusion matrix.
- **Unit Tests (`tests/test_classifier.py`):** Offline `unittest` suite covering tokenization, training/evaluation, and model save/load.

## Project Structure
```text
Spam_Email_Classifier/
├── main.py                  # Interactive CLI & command-line flags
├── requirements.txt         # Zero external dependencies (Python 3 stdlib)
├── data/
│   └── sample_emails.csv    # Labeled spam/ham email dataset
├── models/                  # Saved trained model (auto-created)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py     # Text cleaning & tokenization
│   ├── dataset.py           # CSV loader & train/test split
│   └── classifier.py        # TF-IDF + Multinomial Naive Bayes
└── tests/
    └── test_classifier.py   # Unit tests
```

## Quick Start
```bash
# Train & evaluate the model (prints accuracy & confusion matrix)
python main.py --train

# Run built-in sample predictions
python main.py --demo

# Classify a custom message
python main.py --predict "Congratulations! Claim your free $1000 gift card now!"

# Launch the interactive menu
python main.py
```

## Run Tests
```bash
python -m unittest discover -s tests -v
```
