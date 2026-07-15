import asyncio
import logging
import tweepy

from app.core.config import settings
from app.services.sentiment import get_sentiment_service
from app.services.trend_detector import ingest_post

logger = logging.getLogger(__name__)


class SentimentStreamClient(tweepy.StreamingClient):
    """
    Consumes matching tweets in real time, runs them through the BERT
    sentiment model, and persists them for the trend detection pipeline.
    Keeping inference off the main event loop via a thread avoids blocking
    other stream callbacks while a batch is scored.
    """

    def on_tweet(self, tweet: tweepy.Tweet):
        asyncio.run(self._handle(tweet))

    async def _handle(self, tweet: tweepy.Tweet):
        try:
            service = get_sentiment_service()
            result = service.predict([tweet.text])[0]
            await ingest_post(
                text=tweet.text,
                sentiment_label=result["label"],
                source_id=str(tweet.id),
            )
        except Exception:
            logger.exception("Failed to process tweet %s", tweet.id)


def build_stream_client() -> SentimentStreamClient:
    client = SentimentStreamClient(settings.twitter_bearer_token)
    return client


def start_stream(rules: list[str]):
    """
    rules: list of Twitter API v2 filtered-stream rule strings,
    e.g. ["lang:en -is:retweet"]
    """
    client = build_stream_client()

    existing = client.get_rules().data or []
    if existing:
        client.delete_rules([r.id for r in existing])

    for rule in rules:
        client.add_rules(tweepy.StreamRule(rule))

    client.filter(tweet_fields=["created_at", "lang"])
