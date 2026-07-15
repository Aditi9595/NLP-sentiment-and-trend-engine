"""
Load test for the /predict endpoint using Locust.

Run:
    locust -f tests/test_api.py --host http://localhost:8000

Then open http://localhost:8089, set Users=500, Spawn rate=50, and start.
This mirrors the "handled 500+ concurrent requests" load test target.
"""
from locust import HttpUser, task, between

SAMPLE_TEXTS = [
    "This is the best product I've ever used!",
    "Absolutely terrible experience, never again.",
    "It's fine, nothing special.",
    "Oh great, ANOTHER outage. Love that for us.",
    "I am so furious right now I could scream.",
]


class SentimentUser(HttpUser):
    wait_time = between(0.1, 1)

    @task(3)
    def predict_single(self):
        import random
        self.client.post("/predict", json={"text": random.choice(SAMPLE_TEXTS)})

    @task(1)
    def predict_batch(self):
        self.client.post("/predict/batch", json={"texts": SAMPLE_TEXTS})

    @task(1)
    def get_trends(self):
        self.client.get("/trends")

    @task(1)
    def health(self):
        self.client.get("/health")
