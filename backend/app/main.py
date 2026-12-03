from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .schemas import DetectRequest, DetectResponse, SentenceResult
from .model_service import Detector, ModelNotReady, split_sentences, DISCLAIMER

app = FastAPI(
    title="VERITAS AI API",
    description="Indonesian AI-vs-human text classification research MVP.",
    version="0.1.0"
)

origins = ["http://localhost:5173"]
import os
if os.getenv("CORS_ORIGINS"):
    origins = [x.strip() for x in os.getenv("CORS_ORIGINS").split(",") if x.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

detector = Detector()
detector.load()

@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "model_ready": detector.pipeline is not None,
        "model": detector.metadata
    }

@app.get("/api/v1/model/info")
def model_info():
    return {
        **detector.metadata,
        "supported_language": "Indonesian (training-data dependent)",
        "ready": detector.pipeline is not None
    }

@app.post("/api/v1/detect", response_model=DetectResponse)
def detect(payload: DetectRequest):
    text = payload.text.strip()
    words = text.split()
    if len(words) < 80:
        raise HTTPException(
            status_code=422,
            detail="Teks terlalu pendek. Untuk MVP ini, masukkan minimal 80 kata agar estimasi lebih layak dievaluasi."
        )
    try:
        ai_prob, human_prob = detector.predict(text)
    except ModelNotReady as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if ai_prob >= 0.65:
        classification = "AI"
    elif ai_prob <= 0.35:
        classification = "HUMAN"
    else:
        classification = "UNCERTAIN"

    # Exploratory sentence-level estimates: the document classifier is applied
    # independently to each sentence. These are not validated sentence attribution.
    sentences = split_sentences(text)
    sentence_results = []
    for sentence in sentences[:100]:
        if len(sentence.split()) < 8:
            continue
        s_ai, s_human = detector.predict(sentence)
        if s_ai >= 0.65:
            label = "AI-like"
        elif s_ai <= 0.35:
            label = "Human-like"
        else:
            label = "Uncertain"
        sentence_results.append(SentenceResult(
            sentence=sentence,
            ai_probability=round(s_ai, 4),
            human_probability=round(s_human, 4),
            label=label
        ))

    return DetectResponse(
        classification=classification,
        ai_probability=round(ai_prob, 4),
        human_probability=round(human_prob, 4),
        word_count=len(words),
        sentence_count=len(sentences),
        model_name=detector.metadata.get("name", "VERITAS-ID Baseline"),
        model_version=detector.metadata.get("version", "0.1.0"),
        sentence_analysis=sentence_results,
        disclaimer=DISCLAIMER
    )
