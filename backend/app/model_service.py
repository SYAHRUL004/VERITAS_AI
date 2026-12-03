from pathlib import Path
import joblib
import re

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "veritas_model.joblib"
DISCLAIMER = (
    "Hasil ini merupakan estimasi berdasarkan pola linguistik yang dipelajari model, "
    "bukan bukti definitif mengenai siapa yang menulis teks. Tulisan manusia dapat "
    "terdeteksi seperti AI dan sebaliknya."
)

class ModelNotReady(Exception):
    pass

class Detector:
    def __init__(self):
        self.pipeline = None
        self.metadata = {"name": "VERITAS-ID Baseline", "version": "0.1.0"}

    def load(self):
        if not MODEL_PATH.exists():
            self.pipeline = None
            return False
        payload = joblib.load(MODEL_PATH)
        self.pipeline = payload["pipeline"]
        self.metadata = payload.get("metadata", self.metadata)
        return True

    def predict(self, text: str):
        if self.pipeline is None:
            raise ModelNotReady("Model belum dilatih. Jalankan backend/train.py terlebih dahulu.")
        probabilities = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        ai_idx = classes.index(1)
        ai_probability = float(probabilities[ai_idx])
        human_probability = 1.0 - ai_probability
        return ai_probability, human_probability

def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]
