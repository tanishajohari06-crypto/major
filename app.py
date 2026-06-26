"""
app.py  –  Multimodal Emotion Analyzer (Premium Manual Selector Edition)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Fuses:
  • wav2vec2  (audio prosody / tone)
  • distilroberta  (transcribed text content)

Speech-to-text: SpeechRecognition + Google Web API (Phonetic English Translation).
Models load in background threads; UI stays fully responsive.
"""

import os
import json
import librosa
import threading
import queue
import numpy as np
import sounddevice as sd
import speech_recognition as sr
import customtkinter as ctk
from tkinter import filedialog
import logging
import re

from audio_model import AudioEmotionModel, SAMPLE_RATE
from text_model  import TextEmotionModel
from fusion      import fuse, top_emotion, generate_insight, DISPLAY, COLORS

logging.getLogger("transformers").setLevel(logging.ERROR)

# ── Human-Designed Editorial Theme Architecture ──────────────────────────────
_THEME = {
    "CTk":         {"fg_color": ["#F8FAFC", "#0F172A"]},  # Slate 50 / Slate 900
    "CTkToplevel": {"fg_color": ["#F8FAFC", "#0F172A"]},
    "CTkFrame": {
        "corner_radius": 12, "border_width": 1,
        "fg_color":     ["#FFFFFF", "#1E293B"],  # Pure White / Slate 800
        "top_fg_color": ["#F1F5F9", "#0F172A"],  # Slate 100 / Slate 900
        "border_color": ["#E2E8F0", "#334155"],  # Slate 200 / Slate 700
    },
    "CTkScrollableFrame": {
        "fg_color": ["#FFFFFF", "#1E293B"],
        "label_fg_color": ["#64748B", "#94A3B8"],  # Muted Text Accent
        "scrollbar_button_color": ["#CBD5E1", "#475569"],
        "scrollbar_button_hover_color": ["#94A3B8", "#64748B"]
    },
    "CTkButton": {
        "corner_radius": 8, "border_width": 0,
        "fg_color":           ["#0F172A", "#F8FAFC"],  # Deep Contrast
        "hover_color":        ["#334155", "#E2E8F0"],
        "border_color":       ["#0F172A", "#F8FAFC"],
        "text_color":         ["#FFFFFF", "#0F172A"],
        "text_color_disabled":["#94A3B8", "#475569"],
    },
    "CTkLabel": {
        "corner_radius": 0,
        "fg_color":   "transparent",
        "text_color": ["#0F172A", "#F8FAFC"],
    },
    "CTkEntry": {
        "corner_radius": 8, "border_width": 1,
        "fg_color":               ["#FFFFFF", "#1E293B"],
        "border_color":           ["#CBD5E1", "#475569"],
        "text_color":             ["#0F172A", "#F8FAFC"],
        "placeholder_text_color": ["#94A3B8", "#64748B"],
    },
    "CTkTextbox": {
        "corner_radius": 8, "border_width": 1,
        "fg_color":     ["#F8FAFC", "#0F172A"],
        "border_color": ["#E2E8F0", "#334155"],
        "text_color":   ["#334155", "#E2E8F0"],
        "scrollbar_button_color":       ["#CBD5E1", "#475569"],
        "scrollbar_button_hover_color": ["#94A3B8", "#64748B"],
    },
    "CTkSlider": {
        "corner_radius": 12, "button_corner_radius": 12,
        "border_width": 4, "button_length": 0,
        "fg_color":           ["#E2E8F0", "#334155"],
        "progress_color":     ["#0F172A", "#F8FAFC"],
        "button_color":       ["#0F172A", "#F8FAFC"],
        "button_hover_color": ["#334155", "#CBD5E1"]},
    "CTkScrollbar": {
        "corner_radius": 12, "border_spacing": 4,
        "fg_color":             "transparent",
        "button_color":         ["#CBD5E1", "#475569"],
        "button_hover_color":   ["#94A3B8", "#64748B"],
    },
    "CTkProgressBar": {
        "corner_radius": 12, "border_width": 0,
        "fg_color":       ["#E2E8F0", "#334155"],
        "progress_color": ["#0F172A", "#F8FAFC"],
        "border_color":   ["#E2E8F0", "#334155"],
    },
    "DropdownMenu": {
        "fg_color":    ["#FFFFFF", "#1E293B"],
        "hover_color": ["#F1F5F9", "#334155"],
        "text_color":  ["#0F172A", "#F8FAFC"],
    },
    "CTkFont": {"family": "Segoe UI", "size": 13, "weight": "normal"},
}

_THEME_PATH = os.path.join(os.path.dirname(__file__), "_ctk_neutral_theme.json")
with open(_THEME_PATH, "w") as _f:
    json.dump(_THEME, _f)

ctk.set_appearance_mode("light")
ctk.set_default_color_theme(_THEME_PATH)

# ── Design Token Colors ──────────────────────────────────────────────────────
BG        = "#F8FAFC"   
PANEL     = "#FFFFFF"   
PANEL_SUB = "#F1F5F9"   

BORDER    = "#E2E8F0"   
BORDER_MD = "#94A3B8"   

PRIMARY     = "#4F46E5"  
PRIMARY_HVR = "#4338CA"  
PRIMARY_SFT = "#EEF2FF"  

T_MAIN = "#0F172A"  
T_SUB  = "#475569"  
T_MUTE = "#94A3B8"  

OK   = "#10B981"  
WARN = "#F59E0B"  
ERR  = "#EF4444"  

EMO_COLOR = {
    "angry":    "#EF4444",
    "happy":    "#10B981",
    "sad":      "#3B82F6",  
    "neutral":  "#64748B",  
    "fear":     "#8B5CF6",  
    "disgust":  "#F59E0B",
    "surprise": "#06B6D4",  
}

F_TITLE  = ("Segoe UI", 12, "bold")
F_LABEL  = ("Segoe UI", 11)
F_MONO   = ("Consolas", 11)
F_HERO   = ("Segoe UI", 38, "bold")

# Expanded bilingual word-root lexicon map for regex lookup verification
EMO_LEXICON = {
    "happy": {
        "happ": "happy", "good": "good", "great": "great", "excel": "excellent", "joy": "joy", 
        "wonder": "wonderful", "amaz": "amazing", "glad": "glad", "awesom": "awesome", 
        "love": "love", "smil": "smile", "best": "best", "nice": "nice", "build": "good",
        "khush": "happy", "achh": "good", "achha": "good", "acha": "good", "badhiy": "great", "badiy": "great", 
        "shandar": "excellent", "pyaar": "love", "khushi": "joy", "muskur": "smile"
    },
    "angry": {
        "angr": "angry", "mad": "mad", "furi": "furious", "hate": "hate", "annoy": "annoyed", 
        "frustrat": "frustrated", "piss": "pissed", "wrong": "wrong", "stupid": "stupid", "bad": "bad", 
        "anger": "anger", "irrit": "irritable", "talk": "angry",
        "gussa": "angry", "nafrat": "hate", "kharab": "bad", "pagal": "mad", "krodh": "anger", "bura": "bad"
    },
    "sad": {
        "sad": "sad", "unhapp": "unhappy", "depress": "depressed", "disappoint": "disappointed", 
        "sorri": "sorry", "sorry": "sorry", "cri": "cry", "cry": "cry", "hurt": "hurt", "gloom": "gloomy", 
        "tear": "tears", "pain": "pain", "alon": "alone", "tale": "sad",
        "udaas": "sad", "udas": "sad", "dukh": "pain", "dukhi": "sad", "rona": "cry", "royat": "cry", 
        "dard": "pain", "akela": "alone"
    },
    "fear": {
        "scar": "scared", "afraid": "afraid", "fear": "fear", "terrif": "terrified", 
        "anxi": "anxious", "nerv": "nervous", "worri": "worried", "panic": "panic", 
        "fright": "frightened",
        "dar": "fear", "darr": "fear", "darna": "scared", "chinta": "worried", "gabhra": "panic", "ghabhra": "panic"
    },
    "disgust": {
        "disgust": "disgust", "gross": "gross", "nasti": "nasty", "eww": "eww", "awful": "awful", 
        "horribl": "horrible", "terribl": "terrible", "sick": "sick", "yuck": "yuck",
        "chee": "gross", "chi": "gross", "ganda": "nasty", "ghinaun": "horrible", "bakwaas": "awful", "bakwas": "awful"
    },
    "surprise": {
        "surpris": "surprise", "shock": "shocked", "wow": "wow", "unexpect": "unexpected", 
        "sudden": "suddenly", "incredibl": "incredible", "unbeliev": "unbelievable", "oh": "oh",
        "achanak": "suddenly", "hairan": "shocked", "ajab": "unexpected", "shauk": "shocked"
    },
    "neutral": {
        "ok": "ok", "fine": "fine", "norm": "normal", "averag": "average", "plain": "plain", 
        "clear": "clear", "calm": "calm", "steadi": "steady", "hello": "hello", "hi": "hi", "yes": "yes", "no": "no",
        "theek": "fine", "thik": "fine", "shant": "calm", "namast": "hello", "haan": "yes", "han": "yes", "nahi": "no", "nahin": "no"
    }
}

def _clamp(x): return max(0.0, min(1.0, x))


# ════════════════════════════════════════════════════════════════════════════
class EmotionFusionApp(ctk.CTk):

    def _upload_audio(self):
        path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3")]
        )
        if not path:
            return
        self._log(f"Staged file inside manual selection stack: {os.path.basename(path)}")
        self._add_job("upload", path, f"Audio File: {os.path.basename(path)}")

    def _chunks(self, audio, secs=6):
        sz, out = int(secs * SAMPLE_RATE), []
        for i in range(0, len(audio), sz):
            c = audio[i:i+sz]
            if len(c) > SAMPLE_RATE:
                out.append(c)
        return out

    def __init__(self):
        super().__init__()
        self.title("Multimodal Emotion Analyzer")
        self.geometry("1180x920")  
        self.resizable(True, True)
        self.configure(fg_color=BG)

        self.is_rec      = False
        self.audio_data  = []
        self.stream      = None
        self.audio_model = AudioEmotionModel()
        self.text_model  = TextEmotionModel()
        self._q: queue.Queue = queue.Queue()
        self._alpha = ctk.DoubleVar(value=0.55)

        self._jobs_storage = {}
        self._current_job_id = None

        self._build_ui()
        threading.Thread(target=self._load_models, daemon=True).start()
        self._poll()

    def _build_ui(self):
        # ── Top Navbar ──────────────────────────────────────────────────────
        bar = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0, border_width=0)
        bar.pack(fill="x", ipady=4)
        ctk.CTkFrame(self, fg_color=BORDER, height=1, corner_radius=0).pack(fill="x")

        ctk.CTkLabel(bar, text="Multimodal Emotion Analyzer",
                     font=("Segoe UI", 15, "bold"), text_color=T_MAIN
                     ).pack(side="left", padx=24, pady=14)

        sf = ctk.CTkFrame(bar, fg_color="transparent")
        sf.pack(side="right", padx=24, pady=14)
        self._sdot = ctk.CTkLabel(sf, text="●", font=("Segoe UI", 12), text_color=WARN)
        self._sdot.pack(side="left", padx=(0, 6))
        self._slbl = ctk.CTkLabel(sf, text="Loading pipeline...", font=F_LABEL, text_color=T_SUB)
        self._slbl.pack(side="left")

        # ── Dashboard Workspace layout ──────────────────────────────────────
        body = ctk.CTkFrame(self, fg_color="transparent", border_width=0)
        body.pack(fill="both", expand=True, padx=24, pady=20)
        body.columnconfigure(0, weight=0, minsize=350)  
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._left_panel(body)
        self._right_panel(body)

        # ── Realtime Log Terminal ───────────────────────────────────────────
        cf = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=12)
        cf.pack(fill="x", padx=24, pady=(0, 24))

        ctk.CTkLabel(cf, text="SYSTEM STATUS LOGS", font=("Segoe UI", 9, "bold"),
                     text_color=T_MUTE).pack(anchor="w", padx=18, pady=(10, 4))

        self._log_box = ctk.CTkTextbox(
            cf, height=80, font=F_MONO,
            fg_color=PANEL_SUB, text_color=T_SUB,
            border_width=0, corner_radius=8,
        )
        self._log_box.pack(fill="x", padx=14, pady=(0, 14))
        self._log_box.configure(state="disabled")

    def _left_panel(self, parent):
        left = ctk.CTkScrollableFrame(parent, fg_color=PANEL, corner_radius=12, border_width=1, border_color=BORDER)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))

        self._sec(left, "CAPTURE INTERACTION")
        self._rec_btn = ctk.CTkButton(
            left, text="Start Recording",
            width=250, height=44,
            font=("Segoe UI", 13, "bold"),
            fg_color=PRIMARY, hover_color=PRIMARY_HVR,
            text_color="#FFFFFF", border_width=0,
            corner_radius=8, state="disabled",
            command=self._toggle_rec,
        )
        self._rec_btn.pack(padx=16, pady=(8, 8))

        ctk.CTkButton(
            left, text="Upload Audio File",
            width=250, height=38,
            font=("Segoe UI", 12),
            fg_color="transparent", hover_color=PANEL_SUB,
            text_color=T_SUB, border_width=1, border_color=BORDER,
            corner_radius=8, command=self._upload_audio,
        ).pack(padx=16, pady=(0, 16))

        self._hr(left)

        self._sec(left, "AUTOMATIC TRANSCRIPT")
        self._tx_box = ctk.CTkTextbox(
            left, height=80, font=("Segoe UI", 12),
            fg_color=PANEL_SUB, text_color=T_SUB,
            border_width=1, border_color=BORDER,
            corner_radius=8, wrap="word",
        )
        self._tx_box.pack(fill="x", padx=16, pady=(6, 16))
        self._tx_box.insert("0.0", "Speech translation appears here...")
        self._tx_box.configure(state="disabled")

        self._hr(left)

        self._sec(left, "MANUAL EVALUATION")
        self._manual = ctk.CTkTextbox(
            left, height=70, font=("Segoe UI", 12),
            fg_color=PANEL_SUB, text_color=T_SUB,
            border_width=1, border_color=BORDER,
            corner_radius=8, wrap="word",
        )
        self._manual.pack(fill="x", padx=16, pady=(6, 10))

        ctk.CTkButton(
            left, text="Analyze Text Only",
            width=130, height=34,
            font=("Segoe UI", 12, "bold"),
            fg_color="transparent", hover_color=PRIMARY_SFT,
            text_color=PRIMARY, border_width=1, border_color=PRIMARY,
            corner_radius=8, command=self._text_only,
        ).pack(anchor="w", padx=16, pady=(0, 16))

        self._hr(left)

        self._sec(left, "FUSION RATIO OVERRIDE")
        sr_ = ctk.CTkFrame(left, fg_color="transparent")
        sr_.pack(fill="x", padx=16, pady=(8, 16))

        ctk.CTkLabel(sr_, text="Audio  ", font=F_LABEL, text_color=T_SUB).pack(side="left")

        ctk.CTkSlider(
            sr_, from_=0.0, to=1.0, variable=self._alpha,
            width=130,
            button_color=PRIMARY, button_hover_color=PRIMARY_HVR,
            progress_color=PRIMARY, fg_color=BORDER,
        ).pack(side="left", padx=2)

        ctk.CTkLabel(sr_, text="   Text  ", font=F_LABEL, text_color=T_SUB).pack(side="left")
        self._albl = ctk.CTkLabel(sr_, text="0.55", font=F_MONO, text_color=PRIMARY)
        self._albl.pack(side="left")
        self._alpha.trace_add("write", lambda *_: self._albl.configure(text=f"{self._alpha.get():.2f}"))

        self._hr(left)

        self._sec(left, "AVAILABLE INPUT SAMPLES")
        self._queue_container = ctk.CTkFrame(left, fg_color=PANEL_SUB, border_width=1, border_color=BORDER, corner_radius=8)
        self._queue_container.pack(fill="x", padx=16, pady=(6, 16))
        self._update_queue_ui()

    def _right_panel(self, parent):
        right = ctk.CTkFrame(parent, fg_color="transparent", border_width=0)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=0)
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        hero = ctk.CTkFrame(right, corner_radius=12, border_width=1, border_color=BORDER)
        hero.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        self._emo_lbl = ctk.CTkLabel(hero, text="—", font=F_HERO, text_color=T_MAIN)
        self._emo_lbl.pack(pady=(32, 2))

        self._conf_lbl = ctk.CTkLabel(hero, text="Confidence Matrix: —", font=F_LABEL, text_color=T_SUB)
        self._conf_lbl.pack()

        chips = ctk.CTkFrame(hero, fg_color="transparent")
        chips.pack(pady=(16, 0))
        self._a_chip = _Chip(chips, "Audio Weight")
        self._a_chip.pack(side="left", padx=(0, 10))
        self._t_chip = _Chip(chips, "Text Weight")
        self._t_chip.pack(side="left")

        self._insight = ctk.CTkLabel(
            hero, text="Interact with audio capture systems to update core metrics.",
            wraplength=550, justify="center",
            font=("Segoe UI", 12), text_color=T_SUB,
        )
        self._insight.pack(pady=(18, 32))

        bk = ctk.CTkFrame(right, corner_radius=12, border_width=1, border_color=BORDER)
        bk.grid(row=1, column=0, sticky="nsew")

        ctk.CTkLabel(bk, text="PROBABILITY BREAKDOWN & KEYWORD MAP", font=("Segoe UI", 10, "bold"), text_color=T_SUB).pack(anchor="w", padx=20, pady=(16, 10))
        ctk.CTkFrame(bk, fg_color=BORDER, height=1, corner_radius=0).pack(fill="x")

        # Clean alignment structure column definitions with equal horizontal sizing constraints
        header_row = ctk.CTkFrame(bk, fg_color="transparent")
        header_row.pack(fill="x", padx=16, pady=(10, 4))
        
        ctk.CTkLabel(header_row, text="Emotion Word", font=("Segoe UI", 10, "bold"), text_color=T_MUTE, width=110, anchor="w").pack(side="left")
        ctk.CTkLabel(header_row, text="Fused Distribution", font=("Segoe UI", 10, "bold"), text_color=T_MUTE, width=150, anchor="w").pack(side="left")
        ctk.CTkLabel(header_row, text="Fusion %", font=("Segoe UI", 10, "bold"), text_color=T_MUTE, width=80, anchor="w").pack(side="left")
        ctk.CTkLabel(header_row, text="Audio %", font=("Segoe UI", 10, "bold"), text_color=T_MUTE, width=80, anchor="w").pack(side="left")
        ctk.CTkLabel(header_row, text="Text %", font=("Segoe UI", 10, "bold"), text_color=T_MUTE, width=80, anchor="w").pack(side="left")
        ctk.CTkLabel(header_row, text="Keywords", font=("Segoe UI", 10, "bold"), text_color=T_MUTE, anchor="w").pack(side="left")

        bf = ctk.CTkScrollableFrame(bk, fg_color="transparent")
        bf.pack(fill="both", expand=True, padx=16, pady=4)

        self._bars: dict[str, _Bar] = {}
        for emo in ["angry", "happy", "sad", "neutral", "fear", "disgust", "surprise"]:
            b = _Bar(bf, emo)
            b.pack(fill="x", pady=6)
            self._bars[emo] = b

    def _sec(self, p, txt):
        ctk.CTkLabel(p, text=txt, font=("Segoe UI", 9, "bold"), text_color=T_MUTE, anchor="w").pack(anchor="w", padx=16, pady=(14, 0))

    def _hr(self, p):
        ctk.CTkFrame(p, fg_color=BORDER, height=1, corner_radius=0).pack(fill="x")

    def _load_models(self):
        try:
            self.audio_model.load(progress_cb=self._log)
            self.text_model.load(progress_cb=self._log)
            self.after(0, self._ready)
        except Exception as e:
            self._log(f"Load failed: {e}")
            self.after(0, lambda: self._set_status("Load failed", "err"))

    def _ready(self):
        self._rec_btn.configure(text="Start Recording", state="normal")
        self._set_status("Active Pipeline", "ok")
        self._log("Deep learning pipeline nodes online.")

    def _toggle_rec(self):
        if not self.is_rec:
            self._start_rec()
        else:
            self._stop_rec()

    def _start_rec(self):
        self.is_rec, self.audio_data = True, []
        self._rec_btn.configure(text="Complete Interaction", fg_color=ERR, hover_color="#DC2626")
        self._set_status("Capturing...", "err")
        try:
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1,
                callback=lambda d, f, t, s: self.audio_data.append(d.copy()),
            )
            self.stream.start()
        except Exception as e:
            self._log(f"Mic error: {e}")
            self._reset_btn()

    def _stop_rec(self):
        self.is_rec = False
        if self.stream:
            self.stream.stop(); self.stream.close(); self.stream = None
        if not self.audio_data:
            self._log("Buffer empty."); self._reset_btn(); return

        captured_chunks = list(self.audio_data)
        self.audio_data = [] 
        self._reset_btn()
        self._add_job("record", captured_chunks, "Live Voice Recording")

    def _text_only(self):
        text = self._manual.get("0.0", "end").strip()
        if not text:       self._log("Buffer empty."); return
        if not self.text_model.loaded: self._log("Node offline."); return
        self._add_job("text", text, f"Text: '{text[:12]}...'")

    def _add_job(self, job_type, data, name):
        job_id = len(self._jobs_storage) + 1
        job_name = f"Sample #{job_id}: {name}"
        self._jobs_storage[job_id] = {
            "id": job_id, "type": job_type, "data": data, "name": job_name, "status": "pending"
        }
        self._update_queue_ui()

    def _run_manual_job(self, job_id):
        if self._current_job_id is not None:
            self._log("Pipeline Busy: Please wait for the current analysis to finish.")
            return
        self._current_job_id = job_id
        self._jobs_storage[job_id]["status"] = "processing"
        self._update_queue_ui()
        threading.Thread(target=lambda: self._execute_job(job_id), daemon=True).start()

    def _execute_job(self, job_id):
        job = self._jobs_storage[job_id]
        job_type, data = job["type"], job["data"]
        self.after(0, lambda: self._set_status("Processing Matrix...", "warn"))
        try:
            # Check if there is manual text entered to use as fallback text metadata
            fallback_text = self._manual.get("0.0", "end").strip()
            if fallback_text == "Speech translation appears here...":
                fallback_text = ""

            if job_type == "upload":
                audio, _ = librosa.load(data, sr=SAMPLE_RATE)
                audio_p = self.audio_model.predict(audio)
                tx      = self._transcribe(audio)
                
                # FALLBACK IMPLEMENTATION: If audio transcription fails, use manual input text
                if not tx and fallback_text:
                    tx = fallback_text
                    self._log("STT empty. Utilizing manual baseline fallback text.")

                text_p  = self.text_model.predict(tx) if tx else {}
                fused   = fuse(audio_p, text_p, alpha=self._alpha.get())
                lbl, cf = top_emotion(fused)
                at, tt  = max(audio_p, key=audio_p.get), max(text_p, key=text_p.get) if text_p else "—"
                self.after(0, lambda: self._show(lbl, cf, fused, tx, at, audio_p[at], tt, text_p.get(tt, 0), audio_p, text_p))
            
            elif job_type == "record":
                audio = np.concatenate(data, axis=0).flatten()
                peak = np.max(np.abs(audio))
                if peak > 1e-4: audio = (audio / peak).astype(np.float32)
                chunk_probs = [self.audio_model.predict(c) for c in self._chunks(audio)]
                audio_p = {k: sum(p[k] for p in chunk_probs) / len(chunk_probs) for k in chunk_probs[0]}
                tx = self._transcribe(audio)
                
                # FALLBACK IMPLEMENTATION: If live voice transcription returns empty, read manual textbox
                if not tx and fallback_text:
                    tx = fallback_text
                    self._log("STT empty. Utilizing manual baseline fallback text.")

                text_p = self.text_model.predict(tx) if tx and self.text_model.loaded else {}
                fused = fuse(audio_p, text_p, alpha=self._alpha.get())
                lbl, cf = top_emotion(fused)
                at, tt  = max(audio_p, key=lambda k: audio_p[k]) if audio_p else "—", max(text_p, key=lambda k: text_p[k]) if text_p else "—"
                self.after(0, lambda: self._show(lbl, cf, fused, tx or "", at, audio_p.get(at, 0), tt, text_p.get(tt, 0), audio_p, text_p))
            
            elif job_type == "text":
                tp = self.text_model.predict(data)
                lbl, cf = top_emotion(tp)
                self.after(0, lambda: self._show(lbl, cf, tp, data, "—", 0.0, lbl, cf, {}, tp))
            self._jobs_storage[job_id]["status"] = "completed"
        except Exception as e:
            self._log(f"Execution Error: {e}")
            self._jobs_storage[job_id]["status"] = "pending"
        self._current_job_id = None
        self.after(0, self._update_queue_ui)

    def _update_queue_ui(self):
        for widget in self._queue_container.winfo_children():
            widget.destroy()
        if not self._jobs_storage:
            lbl = ctk.CTkLabel(self._queue_container, text="✓ Queue empty. Record or upload audio.", font=("Segoe UI", 11, "italic"), text_color=T_MUTE)
            lbl.pack(fill="x", padx=12, pady=12); return
        for job_id, job in self._jobs_storage.items():
            row = ctk.CTkFrame(self._queue_container, fg_color=PANEL, corner_radius=6, border_width=1, border_color=BORDER)
            row.pack(fill="x", padx=6, pady=4)
            disp_name = job["name"] if len(job["name"]) <= 22 else job["name"][:19] + "..."
            ctk.CTkLabel(row, text=disp_name, font=("Segoe UI", 11), text_color=T_MAIN, anchor="w").pack(side="left", padx=8, pady=6, fill="x", expand=True)
            if job["status"] == "pending":
                ctk.CTkButton(row, text="Analyze", width=75, height=26, font=("Segoe UI", 11, "bold"), fg_color=PRIMARY, hover_color=PRIMARY_HVR, text_color="#FFFFFF", command=lambda j_id=job_id: self._run_manual_job(j_id)).pack(side="right", padx=6, pady=4)
            elif job["status"] == "processing":
                ctk.CTkLabel(row, text="▶ Active", font=("Segoe UI", 11, "bold"), text_color=WARN, width=75, anchor="e").pack(side="right", padx=6, pady=4)
            elif job["status"] == "completed":
                ctk.CTkLabel(row, text="✓ Done", font=("Segoe UI", 11), text_color=OK, width=75, anchor="e").pack(side="right", padx=6, pady=4)

    def _transcribe(self, audio: np.ndarray) -> str:
        recognizer = sr.Recognizer()
        pcm = (audio * 32767).astype(np.int16)
        audio_data = sr.AudioData(pcm.tobytes(), SAMPLE_RATE, 2)
        try:
            return recognizer.recognize_google(audio_data, language="en-IN")
        except Exception:
            try: return recognizer.recognize_google(audio_data, language="en-US")
            except Exception: return ""

    def _show(self, lbl, cf, fused, tx, at, ac, tt, tc, audio_p=None, text_p=None):
        if audio_p is None: audio_p = {}
        if text_p is None: text_p = {}

        color   = EMO_COLOR.get(lbl, T_MAIN)
        display = DISPLAY.get(lbl, lbl.capitalize())
        insight = generate_insight(fused)

        self._emo_lbl.configure(text=display, text_color=color)
        self._conf_lbl.configure(text=f"Confidence Profile Evaluation: {cf*100:.1f}%")
        self._insight.configure(text=insight)

        from text_model import canonicalise
        self._a_chip.update(canonicalise(at), ac)
        self._t_chip.update(tt, tc)

        self._tx_box.configure(state="normal")
        self._tx_box.delete("0.0", "end")
        self._tx_box.insert("0.0", tx if tx else "(No linguistic transcript output)")
        self._tx_box.configure(state="disabled")

        audio_canon = {}
        for k, v in audio_p.items():
            ck = canonicalise(k)
            audio_canon[ck] = audio_canon.get(ck, 0.0) + v
        total_a = sum(audio_canon.values()) or 1.0
        audio_canon = {k: v / total_a for k, v in audio_canon.items()}

        text_canon = {}
        for k, v in text_p.items():
            ck = canonicalise(k)
            text_canon[ck] = text_canon.get(ck, 0.0) + v
        total_t = sum(text_canon.values()) or 1.0
        text_canon = {k: v / total_t for k, v in text_canon.items()}

        # REGEX ROOT STEMMING PATTERN ENGINE: Analyzes un-stemmed verbal speech arrays
        cleaned_text = tx.lower().strip()
        
        for emo, bar in self._bars.items():
            matched_keywords = []
            for word_root, english_translation in EMO_LEXICON.get(emo, {}).items():
                # Optimized substring checking engine to reliably pull keywords from continuous sentences
                if re.search(re.escape(word_root), cleaned_text):
                    matched_keywords.append(english_translation)
            keyword_str = ", ".join(sorted(set(matched_keywords))) if matched_keywords else "—"
            bar.set(fused.get(emo, 0.0), emo == lbl, audio_canon.get(emo, 0.0), text_canon.get(emo, 0.0), keyword_str)

        self._reset_btn()
        self._set_status("Active Pipeline", "ok")

    def _reset_btn(self):
        if not self.is_rec:
            self._rec_btn.configure(text="Start Recording", state="normal", fg_color=PRIMARY, hover_color=PRIMARY_HVR)

    def _set_status(self, msg, level):
        c = {"ok": OK, "warn": WARN, "err": ERR}.get(level, T_MUTE)
        self._slbl.configure(text=msg, text_color=T_SUB)
        self._sdot.configure(text_color=c)

    def _log(self, msg):
        self._q.put(msg)

    def _poll(self):
        while not self._q.empty():
            m = self._q.get_nowait()
            print(m)
            self._log_box.configure(state="normal")
            self._log_box.insert("end", m + "\n")
            self._log_box.see("end")
            self._log_box.configure(state="disabled")
        self.after(100, self._poll)


# ════════════════════════════════════════════════════════════════════════════
class _Chip(ctk.CTkFrame):
    def __init__(self, parent, title):
        super().__init__(parent, fg_color=PANEL_SUB, corner_radius=20, border_width=1, border_color=BORDER)
        ctk.CTkLabel(self, text=title, font=("Segoe UI", 10, "bold"), text_color=T_MUTE).pack(side="left", padx=(14, 6), pady=6)
        self._v = ctk.CTkLabel(self, text="—", font=("Segoe UI", 11, "bold"), text_color=T_SUB)
        self._v.pack(side="left", padx=(0, 14), pady=6)

    def update(self, label, conf):
        disp  = DISPLAY.get(label, label.capitalize()) if label not in ("—", "") else "—"
        color = EMO_COLOR.get(label, T_SUB)
        self._v.configure(text=f"{disp}  {conf*100:.0f}%" if label not in ("—", "") else "—", text_color=color)


class _Bar(ctk.CTkFrame):
    W = 140

    def __init__(self, parent, emotion):
        super().__init__(parent, fg_color="transparent")
        self._emo = emotion

        # Normalized widths create uniform vertical alignments matching grid layout headers perfectly
        self._name = ctk.CTkLabel(self, text=DISPLAY.get(emotion, emotion.capitalize()), font=("Segoe UI", 12), text_color=T_SUB, width=110, anchor="w")
        self._name.pack(side="left")

        track = ctk.CTkFrame(self, fg_color=PANEL_SUB, width=self.W, height=8, corner_radius=4, border_width=1, border_color=BORDER)
        track.pack(side="left", padx=(0, 10))
        track.pack_propagate(False)

        self._fill = ctk.CTkFrame(track, fg_color=BORDER_MD, width=0, height=8, corner_radius=4)
        self._fill.place(x=0, y=0, relheight=1.0)

        self._pct = ctk.CTkLabel(self, text="0.0%", font=F_MONO, text_color=T_MUTE, width=80, anchor="w")
        self._pct.pack(side="left")

        self._audio_pct = ctk.CTkLabel(self, text="0.0%", font=F_MONO, text_color=T_MUTE, width=80, anchor="w")
        self._audio_pct.pack(side="left")

        self._text_pct = ctk.CTkLabel(self, text="0.0%", font=F_MONO, text_color=T_MUTE, width=80, anchor="w")
        self._text_pct.pack(side="left")

        self._keywords = ctk.CTkLabel(self, text="—", font=("Segoe UI", 11, "italic"), text_color=T_MUTE, anchor="w")
        self._keywords.pack(side="left", fill="x", expand=True)

    def set(self, p, active, audio_p_val=0.0, text_p_val=0.0, keyword_str="—"):
        p = _clamp(p)
        audio_p_val = _clamp(audio_p_val)
        text_p_val = _clamp(text_p_val)
        
        c = EMO_COLOR.get(self._emo, PRIMARY) if active else BORDER_MD
        self._fill.configure(width=int(p * self.W), fg_color=c)
        self._pct.configure(text=f"{p*100:.1f}%", text_color=T_MAIN if active else T_MUTE)
        self._audio_pct.configure(text=f"{audio_p_val*100:.1f}%", text_color=T_SUB if audio_p_val > 0.05 else T_MUTE)
        self._text_pct.configure(text=f"{text_p_val*100:.1f}%", text_color=T_SUB if text_p_val > 0.05 else T_MUTE)
        
        # Modified to keep keywords explicitly visible in Slate Blue even on background row categories
        if keyword_str != "—":
            self._keywords.configure(text=keyword_str, text_color=EMO_COLOR.get(self._emo, T_SUB))
        else:
            self._keywords.configure(text="—", text_color=T_MUTE)
            
        self._name.configure(text_color=EMO_COLOR.get(self._emo, T_SUB) if active else T_SUB, font=("Segoe UI", 12, "bold") if active else ("Segoe UI", 12))


# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = EmotionFusionApp()
    app.mainloop()