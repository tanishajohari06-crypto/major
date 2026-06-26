"""
text_model.py
RoBERTa-based text sentiment / emotion recognition.

Primary model  : j-hartmann/emotion-english-distilroberta-base
  → 7 labels   : anger, disgust, fear, joy, neutral, sadness, surprise

Canonical label normalisation maps both models onto:
  angry  |  happy  |  sad  |  neutral  |  fear  |  disgust  |  surprise
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import logging

logging.getLogger("transformers").setLevel(logging.ERROR)

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

# ---------------------------------------------------------------------------
# Map raw model labels → canonical emotion keys used across the whole app
# ---------------------------------------------------------------------------
_LABEL_CANON: dict[str, str] = {
    # hartmann labels
    "anger":    "angry",
    "disgust":  "disgust",
    "fear":     "fear",
    "joy":      "happy",
    "neutral":  "neutral",
    "sadness":  "sad",
    "surprise": "surprise",
    # SUPERB wav2vec2 labels (kept here for reference / fusion alignment)
    "ang":  "angry",
    "hap":  "happy",
    "neu":  "neutral",
    "sad":  "sad",
}


def canonicalise(label: str) -> str:
    """Return the canonical emotion string for a raw model label."""
    return _LABEL_CANON.get(label.lower(), label.lower())


class TextEmotionModel:
    """Wraps distilroberta for sentence-level emotion scoring."""

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.label_map: dict[int, str] = {}
        self.loaded = False

    # ------------------------------------------------------------------
    def load(self, progress_cb=None):
        """Download / cache model. Call from a background thread."""
        if progress_cb:
            progress_cb("Downloading text model (distilroberta, ~330 MB)…")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, force_download=False
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, force_download=False
        )
        self.model.eval()
        self.label_map = self.model.config.id2label
        self.loaded = True

        if progress_cb:
            progress_cb(f"Text model ready  |  classes: {list(self.label_map.values())}")

    # ------------------------------------------------------------------
    def predict(self, text: str) -> dict[str, float]:
        """
        Returns { canonical_label: probability } summing to 1.0.
        """
        if not self.loaded:
            raise RuntimeError("Text model not loaded yet.")

        if not text.strip():
            return {}

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)[0]
        return {
            canonicalise(self.label_map[i]): probs[i].item()
            for i in range(len(probs))
        }
