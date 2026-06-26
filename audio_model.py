"""
audio_model.py
Wav2Vec2-based speech emotion recognition.
Model: superb/wav2vec2-base-superb-er
Labels: neu, hap, ang, sad  (+ disgust / fearful depending on checkpoint)
"""

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import logging

logging.getLogger("transformers").setLevel(logging.ERROR)

MODEL_NAME = "superb/wav2vec2-base-superb-er"
SAMPLE_RATE = 16000


class AudioEmotionModel:
    """Wraps wav2vec2-superb-er for frame-level emotion scoring."""

    def __init__(self):
        self.feature_extractor = None
        self.model = None
        self.label_map: dict[int, str] = {}
        self.loaded = False

    # ------------------------------------------------------------------
    def load(self, progress_cb=None):
        """Download / cache model. Call from a background thread."""
        if progress_cb:
            progress_cb("Downloading audio model (wav2vec2, ~360 MB)…")

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            MODEL_NAME, force_download=False
        )
        self.model = AutoModelForAudioClassification.from_pretrained(
            MODEL_NAME, force_download=False
        )
        self.model.eval()
        self.label_map = self.model.config.id2label

        # Sanity-check weights
        w = self.model.classifier.weight.detach().numpy()
        if np.allclose(w, 0, atol=1e-2):
            raise RuntimeError(
                "Audio model weights are zeroed — likely a truncated download. "
                "Delete the HuggingFace cache and restart."
            )

        self.loaded = True
        if progress_cb:
            progress_cb(f"Audio model ready  |  classes: {list(self.label_map.values())}")

    # ------------------------------------------------------------------
    def predict(self, audio_np: np.ndarray) -> dict[str, float]:
        """
        Returns a dict  { label: probability }  summing to 1.0.
        audio_np  – float32 mono array sampled at SAMPLE_RATE.
        """
        if not self.loaded:
            raise RuntimeError("Audio model not loaded yet.")

        audio_np = audio_np.astype(np.float32)

        inputs = self.feature_extractor(
            audio_np,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=False,
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)[0]
        return {self.label_map[i]: probs[i].item() for i in range(len(probs))}
