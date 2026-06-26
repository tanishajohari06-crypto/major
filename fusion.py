"""
fusion.py
Weighted late-fusion of audio (wav2vec2) and text (distilroberta) emotion scores.

Both models return  { canonical_label: probability }.
Fusion merges them onto the union of labels via a configurable weight α:

    fused[label] = α * audio_prob + (1-α) * text_prob

Missing labels are treated as 0.  The result is re-normalised to sum to 1.

Default α = 0.55  (slightly favour audio, since it carries prosody / tone).
"""

from __future__ import annotations

from text_model import canonicalise   # reuse canonicaliser

# Canonical → display name
DISPLAY: dict[str, str] = {
    "angry":    "😡  Angry",
    "happy":    "😄  Happy",
    "sad":      "😢  Sad",
    "neutral":  "😐  Neutral",
    "fear":     "😨  Fear",
    "disgust":  "🤢  Disgust",
    "surprise": "😲  Surprise",
}

# Canonical → accent colour (hex)
COLORS: dict[str, str] = {
    "angry":    "#ff4444",
    "happy":    "#00c853",
    "sad":      "#78909c",
    "neutral":  "#42a5f5",
    "fear":     "#ab47bc",
    "disgust":  "#8d6e63",
    "surprise": "#ffa726",
}


def fuse(
    audio_probs: dict[str, float],
    text_probs:  dict[str, float],
    alpha: float = 0.55,
) -> dict[str, float]:
    """
    Merge two probability dicts.
    audio_probs  – may use short keys (ang/hap/neu/sad); normalised internally.
    text_probs   – already canonical (from TextEmotionModel).
    Returns a dict of canonical labels → fused probability (sums to 1).
    """
    # Canonicalise audio labels
    audio_canon: dict[str, float] = {}
    for label, p in audio_probs.items():
        c = canonicalise(label)
        audio_canon[c] = audio_canon.get(c, 0.0) + p

    # Re-normalise each side in case they don't already sum to 1
    def _normalise(d: dict[str, float]) -> dict[str, float]:
        total = sum(d.values()) or 1.0
        return {k: v / total for k, v in d.items()}

    audio_canon = _normalise(audio_canon)
    text_probs  = _normalise(text_probs)

    all_labels = set(audio_canon) | set(text_probs)
    fused: dict[str, float] = {}
    for label in all_labels:
        a = audio_canon.get(label, 0.0)
        t = text_probs.get(label,  0.0)

        # If one modality is missing entirely, don't penalise —
        # fall back to the available one unchanged.
        if not audio_canon:
            fused[label] = t
        elif not text_probs:
            fused[label] = a
        else:
            fused[label] = alpha * a + (1.0 - alpha) * t

    return _normalise(fused)


def top_emotion(fused: dict[str, float]) -> tuple[str, float]:
    """Return (canonical_label, confidence) for the highest probability."""
    label = max(fused, key=lambda k: fused[k])
    return label, fused[label]
def generate_insight(fused):

    sorted_emotions = sorted(
        fused.items(),
        key=lambda x: x[1],
        reverse=True
    )

    primary = sorted_emotions[0][0]

    secondary = (
        sorted_emotions[1][0]
        if len(sorted_emotions) > 1
        else None
    )

    insights = {

        "angry":
            "The speaker expresses frustration and dissatisfaction.",

        "happy":
            "The speaker shows positive engagement and satisfaction.",

        "sad":
            "The speaker appears disappointed or emotionally affected.",

        "neutral":
            "The speaker communicates in a calm and balanced manner.",

        "fear":
            "The speaker shows concern or uncertainty.",

        "disgust":
            "The speaker expresses strong disapproval.",

        "surprise":
            "The speaker reacts with unexpected emotion."
    }

    text = insights.get(
        primary,
        "Emotion detected."
    )

    if secondary and fused[secondary] > 0.10:

        text += f" Secondary emotion: {secondary.capitalize()}."

    return text


