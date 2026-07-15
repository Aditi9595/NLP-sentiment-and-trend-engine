from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db_name: str = "sentiment_engine"

    twitter_bearer_token: str = ""

    model_path: str = "./model_artifacts"
    max_seq_length: int = 128

    trend_window_minutes: int = 10
    trend_min_mentions: int = 25

    class Config:
        env_file = ".env"


settings = Settings()
