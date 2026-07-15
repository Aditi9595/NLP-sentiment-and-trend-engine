import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.api.routes import router
from app.core.db import ensure_indexes

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the model and DB indexes once at startup rather than per-request
    from app.services.sentiment import get_sentiment_service
    get_sentiment_service()
    await ensure_indexes()
    yield


app = FastAPI(
    title="NLP Sentiment & Trend Engine",
    description="Real-time multi-class sentiment analysis and trend detection for social media",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)
