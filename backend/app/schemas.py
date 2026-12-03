from pydantic import BaseModel, Field

class DetectRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)

class SentenceResult(BaseModel):
    sentence: str
    ai_probability: float
    human_probability: float
    label: str

class DetectResponse(BaseModel):
    classification: str
    ai_probability: float
    human_probability: float
    word_count: int
    sentence_count: int
    model_name: str
    model_version: str
    sentence_analysis: list[SentenceResult]
    disclaimer: str
