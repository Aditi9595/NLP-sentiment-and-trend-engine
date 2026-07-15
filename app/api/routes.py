from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    PredictRequest, PredictResponse,
    PredictBatchRequest, PredictBatchResponse,
    TrendsResponse,
)
from app.services.sentiment import get_sentiment_service
from app.services.trend_detector import detect_trends, ingest_post
from app.core.config import settings

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    service = get_sentiment_service()
    result = service.predict([req.text])[0]
    await ingest_post(text=req.text, sentiment_label=result["label"])
    return result


@router.post("/predict/batch", response_model=PredictBatchResponse)
async def predict_batch(req: PredictBatchRequest):
    if not req.texts:
        raise HTTPException(status_code=400, detail="texts cannot be empty")
    service = get_sentiment_service()
    results = service.predict(req.texts)
    for r in results:
        await ingest_post(text=r["text"], sentiment_label=r["label"])
    return {"results": results}


@router.get("/trends", response_model=TrendsResponse)
async def trends():
    result = await detect_trends()
    return {"trends": result, "window_minutes": settings.trend_window_minutes}
