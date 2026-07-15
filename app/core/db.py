from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings

client: AsyncIOMotorClient | None = None


def get_client() -> AsyncIOMotorClient:
    global client
    if client is None:
        client = AsyncIOMotorClient(settings.mongo_uri)
    return client


def get_db():
    return get_client()[settings.mongo_db_name]


async def ensure_indexes():
    db = get_db()
    # For fast trend aggregation over time windows
    await db.posts.create_index([("created_at", -1)])
    await db.posts.create_index([("keywords", 1), ("created_at", -1)])
    await db.trends.create_index([("detected_at", -1)])
