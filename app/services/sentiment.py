import torch
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from app.core.config import settings


class SentimentService:
    """
    Loads a sequence classification model either from a local fine-tuned
    checkpoint (e.g. ./model_artifacts after running training/train_bert.py)
    or directly from the Hugging Face Hub by model id (e.g.
    "cardiffnlp/twitter-roberta-base-sentiment-latest" as a placeholder
    while you don't have your own labeled data yet).

    Labels are read from the model's own config (id2label) rather than
    hardcoded, so this works for either a custom 5-class model or a public
    pretrained one with a different label set.
    """

    def __init__(self, model_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        # e.g. {0: "negative", 1: "neutral", 2: "positive"}
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[dict]:
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=settings.max_seq_length,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

        results = []
        for text, prob in zip(texts, probs):
            scores = {self.labels[i]: float(prob[i]) for i in range(len(self.labels))}
            top_idx = int(prob.argmax())
            results.append({
                "text": text,
                "label": self.labels[top_idx],
                "confidence": float(prob[top_idx]),
                "scores": scores,
            })
        return results


@lru_cache
def get_sentiment_service() -> SentimentService:
    # cached so the model loads once per process, not per-request
    return SentimentService(settings.model_path)
