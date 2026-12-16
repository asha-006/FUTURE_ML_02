from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import clean_text, tokenize_text


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "customer_support_tickets_custom.csv"
    models_dir = project_root / "models"
    visuals_dir = project_root / "visuals"

    models_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df["clean_text"] = df["ticket_text"].apply(clean_text)
    df["tokens"] = df["clean_text"].apply(tokenize_text)
    df["strat_key"] = df["category"] + "_" + df["priority"]

    # Single consistent split so X and both labels stay aligned
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["strat_key"],
    )

    X_train, X_test = train_df["clean_text"], test_df["clean_text"]
    y_cat_train, y_cat_test = train_df["category"], test_df["category"]
    y_pri_train, y_pri_test = train_df["priority"], test_df["priority"]

    # 1. Category Classification Pipeline
    category_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=3000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    category_pipeline.fit(X_train, y_cat_train)
    cat_preds = category_pipeline.predict(X_test)

    print("=== TICKET CATEGORY CLASSIFICATION ===")
    print(f"Accuracy: {accuracy_score(y_cat_test, cat_preds):.4f}")
    print(classification_report(y_cat_test, cat_preds))

    # 2. Priority Classification Pipeline (High / Medium / Low)
    priority_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=3000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    priority_pipeline.fit(X_train, y_pri_train)
    pri_preds = priority_pipeline.predict(X_test)

    print("=== TICKET PRIORITY CLASSIFICATION ===")
    print(f"Accuracy: {accuracy_score(y_pri_test, pri_preds):.4f}")
    print(classification_report(y_pri_test, pri_preds))

    # Save Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_cat_test, cat_preds, ax=axes[0], cmap="Blues", xticks_rotation=30
    )
    axes[0].set_title("Category Confusion Matrix")

    ConfusionMatrixDisplay.from_predictions(
        y_pri_test, pri_preds, ax=axes[1], cmap="Greens", labels=["High", "Medium", "Low"]
    )
    axes[1].set_title("Priority Confusion Matrix")

    plt.tight_layout()
    plt.savefig(visuals_dir / "confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Save Trained Pipelines
    joblib.dump(category_pipeline, models_dir / "category_pipeline.pkl")
    joblib.dump(priority_pipeline, models_dir / "priority_pipeline.pkl")
    print(f"\nModels saved to {models_dir}")
    print(f"Confusion matrix saved to {visuals_dir / 'confusion_matrices.png'}")


if __name__ == "__main__":
    main()