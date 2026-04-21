import io
import os
import tempfile
import time
import itertools
import pandas as pd
import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import gtts
import speech_recognition as sr
import nltk
from nltk.corpus import stopwords
from datetime import datetime
from collections import Counter
from sentence_transformers import SentenceTransformer, util

# ---------------------------
# NLTK Downloads
# ---------------------------
for resource in ["punkt", "averaged_perceptron_tagger", "stopwords"]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource)

from nltk.tokenize import word_tokenize, sent_tokenize

# ---------------------------
# CONFIGURATION
# ---------------------------
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "French": "fr",
    "Spanish": "es",
    "German": "de"
}
LANGUAGE_CODES_TO_NAMES = {v: k for k, v in SUPPORTED_LANGUAGES.items()}

MODEL_MAPPINGS = {
    ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
    ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
    ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
}

# ---------------------------
# Load sentence transformer for semantic similarity
# ---------------------------
st.session_state.setdefault("sbert_model", SentenceTransformer('all-MiniLM-L6-v2'))

# ---------------------------
# MODEL LOADING
# ---------------------------
@st.cache_resource
def load_model_fast(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return pipeline("translation", model=model, tokenizer=tokenizer, device_map="auto", max_length=512)

def get_translator_fast(src, tgt):
    model_name = MODEL_MAPPINGS.get((src, tgt))
    if not model_name:
        return None
    if model_name not in st.session_state.pipelines:
        pipeline_obj = load_model_fast(model_name)
        st.session_state.pipelines[model_name] = pipeline_obj
    return st.session_state.pipelines[model_name]

# ---------------------------
# TRANSLATION FUNCTIONS
# ---------------------------
def translate_text(text, src, tgt):
    hf_translation = None
    used_hf = False

    # Direct HF translation if available
    if (src, tgt) in MODEL_MAPPINGS:
        translator = get_translator_fast(src, tgt)
        try:
            result = translator(text)
            hf_translation = result[0]["translation_text"] if isinstance(result, list) else str(result)
            used_hf = True
        except Exception:
            hf_translation = None

    # Pivot via English
    if hf_translation is None and src != "en" and tgt != "en":
        intermediate, src_used = translate_text(text, src, "en")
        final, tgt_used = translate_text(intermediate, "en", tgt)
        return final, f"Pivot: {src_used} + {tgt_used}"

    # Fallback to Google Translate
    try:
        from googletrans import Translator
        if hf_translation is None:
            translator = Translator()
            google_text = translator.translate(text, src=src, dest=tgt).text
            hf_translation = google_text
    except Exception:
        pass

    final_translation = hf_translation or "❌ Translation failed"
    source = "HuggingFace" if used_hf else "Google Translate"
    return final_translation, source

def multi_translate_permutations(text, src_code, selected_languages):
    languages = [SUPPORTED_LANGUAGES[lang] for lang in selected_languages if SUPPORTED_LANGUAGES[lang] != src_code]
    multi_results = []

    for path in itertools.permutations(languages):
        current_text = text
        current_lang = src_code
        step_results = []
        for tgt in path:
            translated, source = translate_text(current_text, current_lang, tgt)
            step_results.append({
                "from": LANGUAGE_CODES_TO_NAMES[current_lang],
                "to": LANGUAGE_CODES_TO_NAMES[tgt],
                "text": translated,
                "engine": source
            })
            current_text = translated
            current_lang = tgt

        # Back-translate to English
        final_text, _ = translate_text(current_text, current_lang, "en")
        sim_score = semantic_similarity(text, final_text)
        step_results.append({
            "from": LANGUAGE_CODES_TO_NAMES[current_lang],
            "to": "English (back-translate)",
            "text": final_text,
            "engine": f"Meaning Similarity: {sim_score:.2f}"
        })

        multi_results.append(step_results)
    return multi_results

def semantic_similarity(text1, text2):
    model = st.session_state.sbert_model
    embeddings = model.encode([text1, text2])
    similarity = util.cos_sim(embeddings[0], embeddings[1])
    return float(similarity[0][0])

# ---------------------------
# GRAMMAR CHECK FUNCTION
# ---------------------------
@st.cache_resource
def load_grammar_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("textattack/roberta-base-CoLA")
    model = AutoModelForSequenceClassification.from_pretrained("textattack/roberta-base-CoLA")
    return tokenizer, model

grammar_tokenizer, grammar_model = load_grammar_model()
from transformers import pipeline
grammar_checker = pipeline("text-classification", model=grammar_model, tokenizer=grammar_tokenizer, return_all_scores=True)

def check_grammar(text):
    """
    Returns grammar correctness score (0-1) using CoLA dataset model
    """
    try:
        scores = grammar_checker(text)[0]
        correct_score = next((item["score"] for item in scores if item["label"]=="LABEL_1"), 0)
        return correct_score
    except Exception:
        return None

# ---------------------------
# DAY-WISE ANALYSIS
# ---------------------------
def get_most_common_units(df, unit="word", top_n=5):
    stop_words_set = set(stopwords.words("english"))
    result = {}
    for day, group in df.groupby("date"):
        texts = group['text'].dropna().tolist()
        if unit == "word":
            all_words = []
            for t in texts:
                tokens = word_tokenize(t.lower())
                filtered = [w for w in tokens if w.isalpha() and w not in stop_words_set]
                all_words.extend(filtered)
            common = Counter(all_words).most_common(top_n)
        elif unit == "sentence":
            all_sents = []
            for t in texts:
                sents = sent_tokenize(t)
                all_sents.extend(sents)
            common = Counter(all_sents).most_common(top_n)
        else:
            common = []
        result[str(day)] = common
    return result

# ---------------------------
# SESSION STATE
# ---------------------------
if "pipelines" not in st.session_state:
    st.session_state.pipelines = {}
if "history_df" not in st.session_state:
    st.session_state.history_df = pd.DataFrame(columns=["date","text","grammar_score"])

# ---------------------------
# MAIN UI
# ---------------------------
st.set_page_config(page_title="Permutation Translator with Analysis", layout="wide")
st.markdown("<h2 style='text-align:center;'>🌐 Multi-Language Permutation Translator with Grammar & Meaning Analysis</h2>", unsafe_allow_html=True)

col1, col2 = st.columns([3, 1])
with col1:
    text = st.text_area("Enter text:", height=150)
    src_lang = st.selectbox("From Language", list(SUPPORTED_LANGUAGES.keys()))
    tgt_languages = st.multiselect(
        "Select Target Languages (at least 2 for permutations)", 
        [lang for lang in SUPPORTED_LANGUAGES.keys() if lang != src_lang],
        default=[lang for lang in SUPPORTED_LANGUAGES.keys() if lang != src_lang]
    )

with col2:
    st.subheader("🎵 Audio Upload")
    audio_file = st.file_uploader("", type=["wav", "mp3", "m4a"])
    st.subheader("📄 Text File Upload")
    text_file = st.file_uploader("", type=["txt"])

if st.button("🚀 Translate All Permutations"):
    if (text or text_file or audio_file) and src_lang and tgt_languages:
        start_time = time.time()

        # Load text from file or audio
        if text_file:
            text = text_file.getvalue().decode("utf-8", errors="ignore")
        elif audio_file:
            recognizer = sr.Recognizer()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_file.read())
                tmp_path = tmp_file.name
            with sr.AudioFile(tmp_path) as source:
                audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data)
            os.unlink(tmp_path)

        # Check grammar
        grammar_score = check_grammar(text)

        # Add to history
        today = datetime.today().date()
        st.session_state.history_df = pd.concat([
            st.session_state.history_df,
            pd.DataFrame([[today, text, grammar_score]], columns=["date","text","grammar_score"])
        ], ignore_index=True)

        src_code = SUPPORTED_LANGUAGES[src_lang]

        st.info(f"Translating through all {len(tgt_languages)}! = {len(list(itertools.permutations(tgt_languages)))} paths...")
        multi_results = multi_translate_permutations(text, src_code, tgt_languages)

        st.success(f"✅ All permutations translated in {time.time()-start_time:.2f}s")

        # Display translation results
        for i, path in enumerate(multi_results):
            st.markdown(f"### 🔹 Translation Path {i+1}")
            for step in path:
                st.markdown(f"**{step['from']} → {step['to']} ({step['engine']}):** {step['text']}")

        # Display day-wise analysis
        st.write("### 📊 Day-wise Most Common Words")
        df = st.session_state.history_df.copy()
        word_common = get_most_common_units(df, unit="word", top_n=10)
        st.json(word_common)

        st.write("### 📄 Day-wise Most Common Sentences")
        sentence_common = get_most_common_units(df, unit="sentence", top_n=5)
        st.json(sentence_common)

        st.write("### ✅ Grammar Accuracy Score of Last Input")
        st.write({"text": text, "grammar_score": grammar_score})

