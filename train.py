"""Train and evaluate sentiment classifiers on financial sentences."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from preprocess import clean_text

BASE = Path(__file__).parent
OUT = BASE / "outputs"
SEED = 42


def load_data():
    df = pd.read_csv(BASE / "data" / "data.csv").dropna()
    stats = {"raw_rows": len(df)}
    df["Sentence"] = df["Sentence"].str.strip()
    # Some sentences appear twice, tagged both "negative" and "neutral". Manual
    # checks show most report bad news (falling profit, layoffs), so keep "negative".
    labels = df.groupby("Sentence")["Sentiment"].agg(set)
    both = labels[labels == {"negative", "neutral"}].index
    stats["conflicting_sentences_relabelled_negative"] = len(both)
    df.loc[df["Sentence"].isin(both), "Sentiment"] = "negative"
    before = len(df)
    # Remove repeats so a sentence can't appear in both train and test.
    df = df.drop_duplicates(subset="Sentence")
    stats["duplicate_rows_removed"] = before - len(df)
    stats["final_rows"] = len(df)
    stats["class_counts"] = df["Sentiment"].value_counts().to_dict()
    return df, stats


def make_pipeline(model):
    features = FeatureUnion([
        ("words", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True,
                                  token_pattern=r"(?u)\b\w+\b|[<>$%+-]+")),
        ("chars", TfidfVectorizer(preprocessor=clean_text, analyzer="char_wb",
                                  ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    return Pipeline([("features", features), ("model", model)])


def main():
    OUT.mkdir(exist_ok=True)
    df, stats = load_data()
    print("Data:", stats)

    X_train, X_test, y_train, y_test = train_test_split(
        df["Sentence"], df["Sentiment"], test_size=0.2,
        stratify=df["Sentiment"], random_state=SEED)

    models = {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Naive Bayes": ComplementNB(),
        "Logistic Regression": LogisticRegression(max_iter=2000, C=4, class_weight="balanced"),
        "Linear SVM": LinearSVC(C=0.5, class_weight="balanced"),
    }

    # Model choice uses cross-validation on the training set only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        s = cross_validate(make_pipeline(model), X_train, y_train, cv=cv,
                           scoring=["accuracy", "f1_macro"])
        rows.append({"model": name,
                     "cv_accuracy": s["test_accuracy"].mean(),
                     "cv_macro_f1": s["test_f1_macro"].mean()})
    results = pd.DataFrame(rows)
    print(results.round(3).to_string(index=False))
    results.round(4).to_csv(OUT / "model_comparison.csv", index=False)

    best = results.loc[results["cv_macro_f1"].idxmax(), "model"]
    # Logistic Regression gives probabilities, which the web app displays.
    chosen = "Logistic Regression"
    pipeline = make_pipeline(models[chosen]).fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    report = classification_report(y_test, pred, digits=3)
    metrics = {**stats, "best_cv_model": best, "saved_model": chosen,
               "test_rows": len(y_test),
               "test_accuracy": accuracy_score(y_test, pred),
               "test_macro_f1": f1_score(y_test, pred, average="macro")}
    print(f"\nBest in CV: {best} | Saved: {chosen}\n{report}")
    (OUT / "classification_report.txt").write_text(report)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
    plt.title(f"Confusion matrix: {chosen} (test set)")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close()

    ax = df["Sentiment"].value_counts().plot.bar(color=["#8a8f98", "#2e9d64", "#d1495b"], rot=0)
    ax.set_title("Class distribution after cleaning")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(OUT / "class_distribution.png", dpi=150)
    plt.close()

    joblib.dump(pipeline, BASE / "model.joblib")


if __name__ == "__main__":
    main()
