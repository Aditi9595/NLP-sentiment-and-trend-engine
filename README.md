# NLP Sentiment & Trend Engine for Social Media

BERT-based multi-class sentiment analysis (positive/negative/neutral/rage/irony) +
real-time trend detection over social media data, served via FastAPI, backed by MongoDB,
containerized with Docker.

## Project Structure

```
sentiment-trend-engine/
├── app/
│   ├── main.py                 # FastAPI entrypoint
│   ├── core/
│   │   ├── config.py           # Settings (env vars)
│   │   └── db.py                # MongoDB connection (Motor async client)
│   ├── models/
│   │   └── schemas.py           # Pydantic request/response models
│   ├── services/
│   │   ├── sentiment.py         # BERT inference service
│   │   ├── trend_detector.py    # Trend detection pipeline
│   │   └── twitter_stream.py    # Twitter API v2 ingestion
│   └── api/
│       └── routes.py            # API routes
├── training/
│   └── train_bert.py            # Fine-tuning script (100k+ tweets)
├── tests/
│   └── test_api.py              # Load/unit tests
├── data/                        # (gitignored) raw + processed datasets
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── .dockerignore
```

## 1. Open in VS Code

```bash
git clone <your-repo-url> sentiment-trend-engine
cd sentiment-trend-engine
code .
```

Install these VS Code extensions (recommended):
- **Python** (ms-python.python)
- **Pylance**
- **Docker** (ms-azuretools.vscode-docker)
- **MongoDB for VS Code** (mongodb.mongodb-vscode) — lets you browse your DB inside the editor

## 2. Local environment (without Docker, for dev/debugging)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # fill in Twitter Bearer Token, Mongo URI, etc.
```

In VS Code: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose `.venv`.

Run the API directly:
```bash
uvicorn app.main:app --reload --port 8000
```
Visit `http://localhost:8000/docs` for interactive Swagger UI.

## 3. Fine-tune the BERT model

```bash
python training/train_bert.py \
  --data data/tweets_labeled.csv \
  --output_dir ./model_artifacts \
  --epochs 3 \
  --batch_size 16
```
This produces a `model_artifacts/` folder that `app/services/sentiment.py` loads at startup.
See `training/train_bert.py` for the full HuggingFace `Trainer` setup, class weighting for
the 5-way label imbalance, and F1 evaluation.

## 4. Run everything with Docker (API + MongoDB)

```bash
docker compose up --build
```
This starts:
- `api` — FastAPI app on `:8000`
- `mongo` — MongoDB on `:27017`

Set breakpoints and debug inside the container using VS Code's **Docker: Attach to Node/Python**
launch config, or just run the app locally against the Dockerized Mongo instance during dev.

## 5. Debugging in VS Code

Add this to `.vscode/launch.json`:
```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "FastAPI: Uvicorn",
      "type": "debugpy",
      "request": "launch",
      "module": "uvicorn",
      "args": ["app.main:app", "--reload", "--port", "8000"],
      "jinja": true,
      "justMyCode": true
    }
  ]
}
```
Then hit `F5` to run with breakpoints.

## 6. Load testing (500+ concurrent requests)

```bash
pip install locust
locust -f tests/test_api.py --host http://localhost:8000
```
Open `http://localhost:8089`, set users=500, spawn rate=50, and start the swarm.

## Key endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/predict` | Classify sentiment of a single text |
| POST | `/predict/batch` | Batch classification |
| GET | `/trends` | Current top emerging trends |
| GET | `/health` | Health check |
