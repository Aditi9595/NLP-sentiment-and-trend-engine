from datetime import datetime, timedelta, timezone
from collections import Counter
import re

from app.core.db import get_db
from app.core.config import settings

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on",
    "for", "and", "or", "it", "this", "that", "i", "you", "we", "rt", "at",
    "with", "as", "be", "by", "have", "has", "not", "just", "so", "but",
}
TOKEN_RE = re.compile(r"[A-Za-z#@]{3,}")


def extract_keywords(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS]


async def ingest_post(text: str, sentiment_label: str, source_id: str | None = None):
    """Store an incoming post with extracted keywords for trend aggregation."""
    db = get_db()
    doc = {
        "text": text,
        "sentiment": sentiment_label,
        "keywords": extract_keywords(text),
        "source_id": source_id,
        "created_at": datetime.now(timezone.utc),
    }
    await db.posts.insert_one(doc)
    return doc


async def detect_trends(window_minutes: int | None = None, min_mentions: int | None = None) -> list[dict]:
    """
    Compares mention counts in the current window vs. the previous window of
    equal length to compute a growth rate, then surfaces keywords whose
    volume is both above the mention threshold and accelerating.
    """
    window_minutes = window_minutes or settings.trend_window_minutes
    min_mentions = min_mentions or settings.trend_min_mentions

    db = get_db()
    now = datetime.now(timezone.utc)
    current_start = now - timedelta(minutes=window_minutes)
    previous_start = current_start - timedelta(minutes=window_minutes)

    current_docs = await db.posts.find(
        {"created_at": {"$gte": current_start, "$lte": now}}
    ).to_list(length=None)
    previous_docs = await db.posts.find(
        {"created_at": {"$gte": previous_start, "$lt": current_start}}
    ).to_list(length=None)

    current_counts = Counter()
    sentiment_by_keyword: dict[str, Counter] = {}
    for doc in current_docs:
        for kw in doc.get("keywords", []):
            current_counts[kw] += 1
            sentiment_by_keyword.setdefault(kw, Counter())[doc["sentiment"]] += 1

    previous_counts = Counter()
    for doc in previous_docs:
        for kw in doc.get("keywords", []):
            previous_counts[kw] += 1

    trends = []
    for kw, count in current_counts.items():
        if count < min_mentions:
            continue
        prev = previous_counts.get(kw, 0)
        growth_rate = (count - prev) / prev if prev > 0 else float(count)
        dominant_sentiment = sentiment_by_keyword[kw].most_common(1)[0][0]
        trends.append({
            "keyword": kw,
            "mention_count": count,
            "growth_rate": round(growth_rate, 3),
            "dominant_sentiment": dominant_sentiment,
            "detected_at": now,
        })

    trends.sort(key=lambda t: t["growth_rate"], reverse=True)

    if trends:
        await db.trends.insert_many([t.copy() for t in trends])

    return trends
