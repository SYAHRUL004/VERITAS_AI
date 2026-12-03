import argparse
from pathlib import Path
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def normalize_label(value):
    value = str(value).strip().lower()
    if value in {"human", "manusia", "0"}:
        return 0
    if value in {"ai", "machine", "1"}:
        return 1
    raise ValueError(f"Label tidak dikenal: {value}. Gunakan human/ai atau 0/1.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/train.csv")
    parser.add_argument("--model-dir", default="artifacts")
    args = parser.parse_args()

    data_path = Path(args.input)
    if not data_path.exists():
        raise SystemExit(f"Dataset tidak ditemukan: {data_path}")

    df = pd.read_csv(data_path)
    if not {"text", "label"}.issubset(df.columns):
        raise SystemExit("CSV harus memiliki kolom: text,label")

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.split().str.len() >= 30]
    df["target"] = df["label"].map(normalize_label)

    if df["target"].nunique() != 2 or len(df) < 20:
        raise SystemExit("Butuh minimal 20 dokumen dan kedua kelas (human serta ai).")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )

    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2,
            max_features=120000, sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=2,
            max_features=160000, sublinear_tf=True
        ))
    ])

    pipeline = Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            max_iter=1500, class_weight="balanced", C=2.0
        ))
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, list(pipeline.classes_).index(1)]

    print("\n=== HOLDOUT EVALUATION (random split; use grouped split for research) ===")
    print(classification_report(y_test, predictions, target_names=["Human", "AI"], zero_division=0))
    print("Confusion matrix [rows=true, cols=predicted]:")
    print(confusion_matrix(y_test, predictions))
    try:
        print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
    except ValueError:
        print("ROC-AUC: unavailable")

    out = Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "metadata": {
            "name": "VERITAS-ID TF-IDF Logistic Regression",
            "version": "0.1.0",
            "training_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "classes": ["human", "ai"]
        }
    }, out / "veritas_model.joblib")
    print(f"\nModel tersimpan di: {out / 'veritas_model.joblib'}")

if __name__ == "__main__":
    main()
