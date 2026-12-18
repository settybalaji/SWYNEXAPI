"""Core logic: wraps two pre-trained Hugging Face models.

1. Spam detection : mrm8488/bert-tiny-finetuned-sms-spam-detection
2. Sentiment      : distilbert-base-uncased-finetuned-sst-2-english

Models are downloaded automatically on first run (public, no API key).
"""
import torch
from transformers import pipeline

SPAM_MODEL = "mrm8488/bert-tiny-finetuned-sms-spam-detection"
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def get_device() -> str:
    """Use the Apple Silicon GPU (MPS) on M1 Macs, otherwise CPU."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


class MessageAnalyzer:
    def __init__(self):
        device = get_device()
        self.device = device
        self.spam = pipeline("text-classification", model=SPAM_MODEL, device=device)
        self.sentiment = pipeline("sentiment-analysis", model=SENTIMENT_MODEL, device=device)

    @staticmethod
    def _spam_label(raw: str) -> str:
        # This model outputs LABEL_0 (ham) / LABEL_1 (spam)
        return "SPAM" if raw.upper() in ("LABEL_1", "SPAM") else "NOT SPAM"

    def analyze(self, text: str) -> dict:
        text = text.strip()
        spam = self.spam(text, truncation=True)[0]
        sent = self.sentiment(text, truncation=True)[0]
        return {
            "input": text,
            "spam_label": self._spam_label(spam["label"]),
            "spam_confidence": round(float(spam["score"]), 4),
            "sentiment": sent["label"],
            "sentiment_confidence": round(float(sent["score"]), 4),
        }
