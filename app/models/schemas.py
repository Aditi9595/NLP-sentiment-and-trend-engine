from datetime import datetime
from typing import List
from pydantic import BaseModel, Field

SentimentLabel = str


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class PredictBatchRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=256)


class PredictResponse(BaseModel):
    text: str
    label: SentimentLabel
    confidence: float
    scores: dict[str, float]


class PredictBatchResponse(BaseModel):
    results: List[PredictResponse]


class TrendItem(BaseModel):
    keyword: str
    mention_count: int
    growth_rate: float
    dominant_sentiment: SentimentLabel
    detected_at: datetime


class TrendsResponse(BaseModel):
    trends: List[TrendItem]
    window_minutes: int
