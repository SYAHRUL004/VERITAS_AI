import argparse
from pathlib import Path
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

def label_to_int(value):
    value = str(value).strip().lower()
    if value in {"human", "manusia", "0"}: return 0
    if value in {"ai", "machine", "1"}: return 1
    raise ValueError(f"Label tidak dikenal: {value}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-dir", default="artifacts")
    args = parser.parse_args()

    model_file = Path(args.model_dir) / "veritas_model.joblib"
    if not model_file.exists():
        raise SystemExit("Model belum tersedia. Jalankan train.py terlebih dahulu.")
    model = joblib.load(model_file)["pipeline"]

    df = pd.read_csv(args.input).dropna(subset=["text", "label"])
    X = df["text"].astype(str)
    y = df["label"].map(label_to_int)
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, list(model.classes_).index(1)]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    print("Accuracy:", round(accuracy_score(y, pred), 4))
    print("Precision:", round(precision_score(y, pred, zero_division=0), 4))
    print("Recall:", round(recall_score(y, pred, zero_division=0), 4))
    print("F1:", round(f1_score(y, pred, zero_division=0), 4))
    print("False Positive Rate:", round(fp / (fp + tn), 4) if fp + tn else "n/a")
    try:
        print("ROC-AUC:", round(roc_auc_score(y, prob), 4))
    except ValueError:
        print("ROC-AUC: unavailable")
    print("Confusion matrix [rows=true, cols=predicted]:")
    print(confusion_matrix(y, pred, labels=[0, 1]))

if __name__ == "__main__":
    main()
