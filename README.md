
"""
SMS Spam Detection System using NLP
-----------------------------------
Dataset : SMS Spam Collection (UCI / Kaggle) -> spam.csv
          Columns: v1 (label: ham/spam), v2 (message text), encoding latin-1
          Download: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
 
Install : pip install pandas numpy scikit-learn nltk matplotlib seaborn joblib
 
Usage   : python sms_spam_detection.py train --data spam.csv
          python sms_spam_detection.py predict "Congratulations! You won a free prize, call now"
          python sms_spam_detection.py interactive
"""
 
import argparse
import re
import string
 
import joblib
import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
 
MODEL_PATH = "spam_model.joblib"
 
# ---------------------------------------------------------------------------
# 1. Text preprocessing
# ---------------------------------------------------------------------------
for pkg in ("stopwords",):
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)
 
STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()
 
 
def clean_text(text: str) -> str:
    """Lowercase, normalise URLs/numbers, strip punctuation, remove stopwords, stem."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)          # URLs
    text = re.sub(r"\b\d{5,}\b", " phonenumtoken ", text)           # long numbers
    text = re.sub(r"[£$€]\s?\d+", " moneytoken ", text)             # money
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [STEMMER.stem(w) for w in text.split() if w not in STOP_WORDS]
    return " ".join(tokens)
 
 
# ---------------------------------------------------------------------------
# 2. Data loading
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "message"]
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    df["target"] = (df["label"] == "spam").astype(int)
    df["clean"] = df["message"].apply(clean_text)
    return df
 
 
# ---------------------------------------------------------------------------
# 3. Training & evaluation
# ---------------------------------------------------------------------------
def build_models():
    tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return {
        "Naive Bayes": Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.1))]),
        "Logistic Regression": Pipeline([("tfidf", tfidf()),
                                         ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "Linear SVM": Pipeline([("tfidf", tfidf()),
                                ("clf", LinearSVC(class_weight="balanced"))]),
        "Random Forest": Pipeline([("tfidf", tfidf()),
                                   ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42))]),
    }
 
 
def train(data_path: str):
    df = load_data(data_path)
    print(f"Loaded {len(df)} messages | spam: {df.target.sum()} | ham: {(df.target == 0).sum()}\n")
 
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["target"], test_size=0.2, stratify=df["target"], random_state=42)
 
    results, best_name, best_model, best_f1 = [], None, None, -1
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
        }
        results.append(row)
        if row["F1"] > best_f1:
            best_name, best_model, best_f1 = name, model, row["F1"]
 
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print(f"\nBest model: {best_name} (F1 = {best_f1:.4f})\n")
 
    pred = best_model.predict(X_test)
    print(classification_report(y_test, pred, target_names=["ham", "spam"]))
 
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")
 
    # Refit best model on all data before saving
    best_model.fit(df["clean"], df["target"])
    joblib.dump(best_model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
 
 
# ---------------------------------------------------------------------------
# 4. Prediction
# ---------------------------------------------------------------------------
def predict(message: str, model=None):
    model = model or joblib.load(MODEL_PATH)
    cleaned = clean_text(message)
    label = int(model.predict([cleaned])[0])
 
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba([cleaned])[0][label])
    elif hasattr(model, "decision_function"):
        confidence = float(abs(model.decision_function([cleaned])[0]))
    return ("SPAM" if label else "HAM"), confidence
 
 
def show(message, model=None):
    label, conf = predict(message, model)
    extra = f" (confidence/score: {conf:.2f})" if conf is not None else ""
    print(f"[{label}]{extra} -> {message}")
 
 
# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SMS Spam Detection (NLP)")
    sub = parser.add_subparsers(dest="cmd", required=True)
 
    t = sub.add_parser("train", help="train and evaluate models")
    t.add_argument("--data", default="spam.csv")
 
    p = sub.add_parser("predict", help="classify a single message")
    p.add_argument("message")
 
    sub.add_parser("interactive", help="type messages to classify")
 
    args = parser.parse_args()
 
    if args.cmd == "train":
        train(args.data)
    elif args.cmd == "predict":
        show(args.message)
    else:
        model = joblib.load(MODEL_PATH)
        print("Type an SMS to classify (empty line to quit).")
        while True:
            msg = input("> ").strip()
            if not msg:
                break
            show(msg, model)
 
 
if __name__ == "__main__":
    main()

