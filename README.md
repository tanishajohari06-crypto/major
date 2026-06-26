# Multimodal Emotion Analyzer

Fuses two independent models for richer emotion prediction:

| Stream | Model | Labels |
|--------|-------|--------|
| 🎤 Audio (prosody/tone) | `superb/wav2vec2-base-superb-er` | neu · hap · ang · sad |
| 💬 Text (content) | `j-hartmann/emotion-english-distilroberta-base` | anger · disgust · fear · joy · neutral · sadness · surprise |

Both streams are merged via **weighted late-fusion** — you control the weight with the slider.

---

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python app.py
```

First launch downloads ~700 MB of model weights (cached automatically by HuggingFace).

---

## File layout

```
emotion_fusion/
├── app.py            # CustomTkinter GUI + recording + pipeline orchestration
├── audio_model.py    # wav2vec2 audio emotion module
├── text_model.py     # distilroberta text emotion module
├── fusion.py         # weighted late-fusion + label canonicalisation
├── requirements.txt
└── README.md
```

---

## How it works

1. **Record** — sounddevice captures raw 16 kHz mono PCM.
2. **Audio emotion** — wav2vec2 scores the prosody in 4 classes; canonicalised to shared labels.
3. **Speech-to-text** — SpeechRecognition calls the free Google Web Speech API.
4. **Text emotion** — distilroberta scores the transcript in 7 classes.
5. **Fusion** — `α·audio + (1−α)·text`; missing modalities fall back gracefully.
6. **Display** — top emotion, per-modality chips, and a full probability bar chart.

### Fusion weight slider

`α = 1.0` → pure audio.  `α = 0.0` → pure text.  Default `0.55` slightly favours audio
because prosody often carries emotional cues that words alone miss.

---

## Tips

- Speak for **at least 2 seconds** for reliable audio emotion.
- The **"Analyze Text Only"** button lets you score typed text without recording.
- Internet is required for speech-to-text (Google Web API).  If offline, the pipeline still
  runs audio emotion; text probs will be empty and fusion falls back to audio-only.
- On macOS you may need to grant microphone permission in System Preferences → Privacy.
