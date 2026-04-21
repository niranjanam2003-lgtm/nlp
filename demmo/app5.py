# app.py
import io
import os
import tempfile
import csv
import time

import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

# Optional libs (ASR/TTS). We'll import lazily and guard usage.
try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except Exception:
    SR_AVAILABLE = False

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except Exception:
    GTTS_AVAILABLE = False

# ---------------------------
# Config
# ---------------------------
st.set_page_config(page_title="NLP MT — Enhanced", layout="wide")

SUPPORTED_LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Kannada": "kn"
}

# Add pair-specific models here if you want higher quality for a pair.
# If a mapping isn't present, we fall back to 't5-small' (smaller & faster).
# You can add models later (e.g. Marian models) as needed.
MODEL_MAPPINGS = {
    ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
    ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
    ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
    # For Kannada we don't assume a pair model is available; use fallback
    # Add ("en","kn"): "<model-name>" if you find a suitable Marian/OPUS model.
}

FALLBACK_MODEL = "t5-small"  # small, reasonably fast on CPU
DEFAULT_MAX_LENGTH = 400

# ---------------------------
# Model caching utilities
# ---------------------------
@st.cache_resource
def _load_model_tokenizer(model_name: str):
    """Return tokenizer and model loaded from Hugging Face."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

@st.cache_resource
def get_pipeline_for_model(model_name: str):
    """Return a transformers pipeline for translation (cached)."""
    tokenizer, model = _load_model_tokenizer(model_name)
    # use device=-1 so it runs on CPU by default; if you have GPU, HF will pick it automatically in some setups
    return pipeline("translation", model=model, tokenizer=tokenizer)

# Keep a session-level map for quick reuse (not strictly necessary because of cache_resource,
# but convenient and explicit.)
if "pipelines" not in st.session_state:
    st.session_state["pipelines"] = {}

def get_translator_for_pair(src: str, tgt: str):
    """Return (translator_pipeline, model_name, info_msg)."""
    model_name = MODEL_MAPPINGS.get((src, tgt), FALLBACK_MODEL)
    if model_name not in st.session_state["pipelines"]:
        try:
            st.session_state["pipelines"][model_name] = get_pipeline_for_model(model_name)
        except Exception as e:
            # if load fails, try fallback and report
            if model_name != FALLBACK_MODEL:
                try:
                    st.session_state["pipelines"][FALLBACK_MODEL] = get_pipeline_for_model(FALLBACK_MODEL)
                    return st.session_state["pipelines"][FALLBACK_MODEL], FALLBACK_MODEL, f"Failed to load {model_name}; using fallback {FALLBACK_MODEL}."
                except Exception as e2:
                    raise RuntimeError(f"Failed to load models: {str(e)}; {str(e2)}")
            else:
                raise
    return st.session_state["pipelines"][model_name], model_name, f"Loaded {model_name}"

# ---------------------------
# Helper functions
# ---------------------------
def detect_language_quick(text: str):
    """Detect language using langdetect (fast)."""
    try:
        return detect(text)
    except Exception:
        return "en"

def translate_text_single(text: str, src: str, tgt: str):
    """Translate a single string using cached pipeline. Adds T5 prefix when using t5 models."""
    translator, model_name, info = get_translator_for_pair(src, tgt)
    if "t5" in model_name.lower():
        prompt = f"translate {src} to {tgt}: {text}"
    else:
        prompt = text
    outputs = translator(prompt, max_length=DEFAULT_MAX_LENGTH)
    if isinstance(outputs, list) and outputs:
        # common key: 'translation_text'
        out = outputs[0].get("translation_text") if isinstance(outputs[0], dict) and "translation_text" in outputs[0] else list(outputs[0].values())[0]
        return out, model_name, info
    return str(outputs), model_name, info

def split_into_chunks(text: str, chunk_words: int = 200):
    words = text.split()
    return [" ".join(words[i:i+chunk_words]) for i in range(0, len(words), chunk_words)]

def batch_translate(text: str, src: str, tgt: str, chunk_words: int = 200):
    """Translate long text by splitting into chunks and joining results. Shows progress bar."""
    chunks = split_into_chunks(text, chunk_words)
    translated_chunks = []
    translator, model_name, info = get_translator_for_pair(src, tgt)
    progress = st.progress(0)
    for i, chunk in enumerate(chunks):
        if "t5" in model_name.lower():
            prompt = f"translate {src} to {tgt}: {chunk}"
        else:
            prompt = chunk
        out = translator(prompt, max_length=DEFAULT_MAX_LENGTH)
        if isinstance(out, list) and out:
            chunk_text = out[0].get("translation_text") if isinstance(out[0], dict) and "translation_text" in out[0] else list(out[0].values())[0]
        else:
            chunk_text = str(out)
        translated_chunks.append(chunk_text)
        progress.progress((i + 1) / len(chunks))
    progress.empty()
    return " ".join(translated_chunks), model_name, info

# ---------------------------
# ASR helper (optional)
# ---------------------------
def transcribe_audio_with_speechrecognition(uploaded_file) -> (str, str):
    """
    Try to transcribe using SpeechRecognition + Google Web Speech API (requires internet).
    Returns (transcript, error_msg). If SR not available, returns ("", error_msg).
    """
    if not SR_AVAILABLE:
        return "", "SpeechRecognition package not installed."
    try:
        recognizer = sr.Recognizer()
        # write uploaded file to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        # pydub may be needed to convert mp3 -> wav; SpeechRecognition's AudioFile supports wav, flac, aiff
        # But recognize_google can accept AudioFile opened by sr.AudioFile
        try:
            with sr.AudioFile(tmp_path) as source:
                audio = recognizer.record(source)
            # Use Google Web Speech API (free but requires internet & limits)
            text = recognizer.recognize_google(audio)
            os.unlink(tmp_path)
            return text, None
        except Exception as e:
            os.unlink(tmp_path)
            return "", f"ASR failed: {str(e)}"
    except Exception as e:
        return "", f"ASR init failed: {str(e)}"

# ---------------------------
# Text-to-speech helper (optional)
# ---------------------------
def tts_generate_bytes(text: str, lang_code: str = "en"):
    """Return mp3 bytes using gTTS if available."""
    if not GTTS_AVAILABLE:
        raise RuntimeError("gTTS not installed")
    tts = gTTS(text=text, lang=lang_code)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tts.save(tmp.name)
        tmp.close()
        with open(tmp.name, "rb") as f:
            b = f.read()
    os.unlink(tmp.name)
    return b

# ---------------------------
# Session state init
# ---------------------------
if "history" not in st.session_state:
    st.session_state.history = []  # each entry: dict {input, translated, src_lang, tgt_lang, model, timestamp}

if "last_input" not in st.session_state:
    st.session_state.last_input = ""

if "realtime_enabled" not in st.session_state:
    st.session_state.realtime_enabled = True

# ---------------------------
# Layout: Sidebar (history + controls)
# ---------------------------
st.sidebar.title("Translation History & Controls")
st.sidebar.markdown("Live history of translations during this session. Download CSV of inputs + outputs below.")

if st.sidebar.button("Clear history"):
    st.session_state.history = []
    st.sidebar.success("History cleared")

# Toggle realtime translation
realtime_toggle = st.sidebar.checkbox("Realtime translation (translate as you type)", value=st.session_state.realtime_enabled)
st.session_state.realtime_enabled = realtime_toggle

# Show history table and download
if st.session_state.history:
    st.sidebar.subheader("Recent translations")
    # show last 10
    last_items = list(reversed(st.session_state.history))[:10]
    for item in last_items:
        st.sidebar.markdown(
            f"**{item['src_lang']} → {item['tgt_lang']}** • {item['timestamp']}\n\n"
            f"**Input:** {item['input'][:80]}{'...' if len(item['input'])>80 else ''}\n\n"
            f"**Output:** {item['translated'][:80]}{'...' if len(item['translated'])>80 else ''}"
        )
    # CSV download
    def history_to_csv_bytes():
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["timestamp", "source_lang", "target_lang", "input_text", "translated_text", "model"])
        for h in st.session_state.history:
            writer.writerow([h["timestamp"], h["src_lang"], h["tgt_lang"], h["input"], h["translated"], h.get("model","")])
        return output.getvalue().encode("utf-8")
    st.sidebar.download_button("Download history CSV", history_to_csv_bytes(), file_name="translation_history.csv", mime="text/csv")
else:
    st.sidebar.info("No translations yet this session.")

st.sidebar.markdown("---")
st.sidebar.markdown("Optional features status:")
st.sidebar.markdown(f"- SpeechRecognition available: **{SR_AVAILABLE}**")
st.sidebar.markdown(f"- gTTS (TTS) available: **{GTTS_AVAILABLE}**")
st.sidebar.markdown("Notes: ASR uses the Google Web Speech API via SpeechRecognition (requires internet).")

# ---------------------------
# Main app UI
# ---------------------------
st.title("🌐 NLP Machine Translation — Enhanced")

col_top = st.columns([3, 1])
with col_top[0]:
    st.markdown("Translate text between languages. Features: realtime, batch chunking, ASR, TTS, history.")
with col_top[1]:
    st.write("")  # spacer

# Input text area (we use key so Streamlit persists changes)
input_changed = False
input_text = st.text_area("Enter text to translate (or use audio upload below):", key="input_text", height=200)

# Audio upload + optional transcription
st.markdown("**Or upload audio** (wav/mp3) to transcribe → translate")
audio_file = st.file_uploader("Upload audio", type=["wav", "mp3", "m4a", "flac"])

col1, col2 = st.columns(2)
with col1:
    src_choice = st.selectbox("Source language (choose Auto-detect for detection)", ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys()), index=0)
with col2:
    tgt_choice = st.selectbox("Target language", list(SUPPORTED_LANGUAGES.keys()), index=1)

# Chunk size for long text
chunk_words = st.number_input("Chunk size (words) for long text", min_value=50, max_value=1000, value=200, step=50)

# Translate controls
col_a, col_b, col_c = st.columns([1,1,1])
with col_a:
    btn_translate = st.button("Translate")
with col_b:
    btn_translate_latest = st.button("Translate last (history)")
with col_c:
    btn_tts = st.button("Play/Download TTS for last translation")

# If audio uploaded, offer transcription
if audio_file is not None:
    st.info("Audio uploaded. Click 'Translate' — the app will try to transcribe and then translate.")
    if not SR_AVAILABLE:
        st.warning("SpeechRecognition not installed. Install `SpeechRecognition` and `pydub` for audio transcription.")
else:
    # nothing
    pass

# Determine source code
def get_source_code(choice, text):
    if choice == "Auto-detect":
        try:
            code = detect_language_quick(text)
            return code
        except:
            return "en"
    else:
        return SUPPORTED_LANGUAGES.get(choice, "en")

# A helper to perform translation workflow for given text
def perform_translation_workflow(text_input: str):
    if not text_input or not text_input.strip():
        st.warning("No input text provided.")
        return

    src_code = get_source_code(src_choice, text_input)
    tgt_code = SUPPORTED_LANGUAGES[tgt_choice]

    if src_code == tgt_code:
        st.warning("Source and target language are the same. Choose different languages.")
        return

    start = time.time()
    # Choose chunking for long texts
    words = text_input.split()
    if len(words) > chunk_words:
        translated, model_name, info = batch_translate(text_input, src_code, tgt_code, chunk_words)
    else:
        translated, model_name, info = translate_text_single(text_input, src_code, tgt_code)
    duration = time.time() - start

    st.success(f"Translated using model `{model_name}` ({duration:.2f}s)")
    st.write("**Translated Text:**")
    st.text_area("Output", translated, height=250)

    # Save to history
    entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "src_lang": src_code,
        "tgt_lang": tgt_code,
        "input": text_input,
        "translated": translated,
        "model": model_name
    }
    st.session_state.history.append(entry)

    # Show download: both input + translated combined as CSV or a two-column text file
    csv_bytes = io.StringIO()
    writer = csv.writer(csv_bytes)
    writer.writerow(["source_lang", "target_lang", "input", "translated", "model", "timestamp"])
    writer.writerow([entry["src_lang"], entry["tgt_lang"], entry["input"], entry["translated"], entry["model"], entry["timestamp"]])
    st.download_button("Download input+translation (CSV)", csv_bytes.getvalue().encode("utf-8"), file_name="input_and_translation.csv", mime="text/csv")

    # Plain text combined download (input then translated)
    combined_text = f"Source ({entry['src_lang']}):\n{entry['input']}\n\nTranslated ({entry['tgt_lang']}):\n{entry['translated']}\n"
    st.download_button("Download input+translation (TXT)", combined_text, file_name="input_and_translation.txt", mime="text/plain")

    return entry

# Real-time translation behavior:
# If realtime enabled and the current input is different from last_input, automatically translate (with some guard).
if st.session_state.realtime_enabled:
    current_input = st.session_state.get("input_text", "")
    # Run translation only when text changed and not empty
    if current_input and current_input != st.session_state.last_input:
        # Add small debounce: only run if length > 2 or enough time passed (simple)
        # We will not auto-run if the user uploaded audio (audio path uses button)
        try:
            perform_translation_workflow(current_input)
            st.session_state.last_input = current_input
        except Exception as e:
            st.error(f"Realtime translation error: {e}")

# Button-driven translation (explicit)
if btn_translate:
    # If audio uploaded, transcribe first
    if audio_file is not None:
        st.info("Transcribing audio...")
        transcript, err = transcribe_audio_with_speechrecognition(audio_file)
        if err:
            st.error(f"Audio transcription failed: {err}")
        else:
            st.success("Transcription done — translating transcript.")
            st.text_area("Transcribed text", transcript, height=150)
            perform_translation_workflow(transcript)
    else:
        perform_translation_workflow(st.session_state.get("input_text", ""))

# Translate last history entry
if btn_translate_latest:
    if st.session_state.history:
        last = st.session_state.history[-1]
        st.info("Translating last input again...")
        perform_translation_workflow(last["input"])
    else:
        st.warning("No history yet.")

# TTS for last translation
if btn_tts:
    if not GTTS_AVAILABLE:
        st.error("gTTS not installed. Install `gTTS` to enable TTS.")
    elif not st.session_state.history:
        st.warning("No translations available for TTS (translate first).")
    else:
        last = st.session_state.history[-1]
        tgt_lang_code = last["tgt_lang"]  # language code like 'en','hi'
        text_to_speak = last["translated"]
        try:
            mp3_bytes = tts_generate_bytes(text_to_speak, lang_code=tgt_lang_code)
            st.audio(mp3_bytes)
            st.download_button("Download TTS MP3", mp3_bytes, file_name="translation_tts.mp3", mime="audio/mpeg")
        except Exception as e:
            st.error(f"TTS failed: {e}")

# Footer
st.markdown("---")
st.markdown("Notes:")
st.markdown(
    """
- Models are downloaded from Hugging Face on first use; later translations are fast because models are cached.
- If you want better performance, run on a machine with GPU or add pair-specific Marian models in MODEL_MAPPINGS.
- ASR (audio transcription) uses SpeechRecognition + Google Web Speech API — requires internet and may be rate-limited.
- TTS uses gTTS which requires internet.
"""
)
