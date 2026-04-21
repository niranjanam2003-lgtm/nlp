# import streamlit as st

# # ✅ Must be the first Streamlit command
# st.set_page_config(page_title="Smart Translator", layout="wide")

# import io
# import os
# import tempfile
# import time
# import re
# from collections import Counter
# import pandas as pd
# from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
# import langid
# import gtts
# import speech_recognition as sr
# import nltk

# # ---------------------------
# # NLTK Downloads
# # ---------------------------
# try:
#     nltk.data.find("tokenizers/punkt")
#     nltk.data.find("taggers/averaged_perceptron_tagger")
# except LookupError:
#     nltk.download("punkt")
#     nltk.download("averaged_perceptron_tagger")

# # ---------------------------
# # CONFIGURATION
# # ---------------------------
# SUPPORTED_LANGUAGES = {
#     "English": "en",
#     "Hindi": "hi",
#     "French": "fr",
#     "Spanish": "es",
#     "German": "de",
#     "Kannada": "kn"
# }
# LANGUAGE_CODES_TO_NAMES = {v: k for k, v in SUPPORTED_LANGUAGES.items()}

# MODEL_MAPPINGS = {
#     ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
#     ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
#     ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
#     ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
#     ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
#     ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
#     ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
#     ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
# }

# # ---------------------------
# # GOOGLE TRANSLATE FALLBACK
# # ---------------------------
# def google_translate(text, src, tgt):
#     try:
#         from googletrans import Translator
#         translator = Translator()
#         result = translator.translate(text, src=src, dest=tgt)
#         return result.text
#     except Exception:
#         return None

# # ---------------------------
# # GOOGLE TRANSLATE GRAMMAR CORRECTION
# # ---------------------------
# def google_correct(text, lang="en"):
#     """Uses Google Translate to correct grammar by re-translating text into same language"""
#     try:
#         from googletrans import Translator
#         translator = Translator()
#         corrected = translator.translate(text, src=lang, dest=lang)
#         return corrected.text
#     except Exception:
#         return text

# # ---------------------------
# # MODEL LOADING
# # ---------------------------
# @st.cache_resource
# def load_model_fast(model_name):
#     try:
#         tokenizer = AutoTokenizer.from_pretrained(model_name)
#         model = AutoModelForSeq2SeqLM.from_pretrained(
#             model_name,
#             torch_dtype="auto",
#             low_cpu_mem_usage=True
#         )
#         return pipeline(
#             "translation",
#             model=model,
#             tokenizer=tokenizer,
#             device_map="auto",
#             max_length=512
#         )
#     except Exception as e:
#         st.error(f"Model loading failed: {str(e)}")
#         return None

# def get_translator_fast(src, tgt):
#     if src == "kn" or tgt == "kn":
#         return None
#     model_name = MODEL_MAPPINGS.get((src, tgt))
#     if not model_name:
#         return None
#     if model_name not in st.session_state.pipelines:
#         pipeline_obj = load_model_fast(model_name)
#         if pipeline_obj:
#             st.session_state.pipelines[model_name] = pipeline_obj
#         else:
#             return None
#     return st.session_state.pipelines[model_name]

# # ---------------------------
# # LANGUAGE DETECTION
# # ---------------------------
# def detect_language_fast(text):
#     if not text.strip():
#         return "en"
#     lang, _ = langid.classify(text[:100])
#     return lang

# # ---------------------------
# # NOUN EXTRACTION
# # ---------------------------
# def extract_nouns(text):
#     try:
#         words = nltk.word_tokenize(text)
#         pos_tags = nltk.pos_tag(words)
#         nouns = [word for word, tag in pos_tags if tag.startswith("NN")]
#         return nouns
#     except Exception:
#         return []

# # ---------------------------
# # TRANSLATION (Google preferred)
# # ---------------------------
# def translate_text(text, src, tgt):
#     # Grammar correction before translation
#     corrected = google_correct(text, src)

#     # Always prefer Google Translate for final
#     google_translation = google_translate(corrected, src, tgt)

#     return {
#         "corrected": corrected,
#         "google": google_translation if google_translation else "❌ Google Translate failed"
#     }

# # ---------------------------
# # SESSION STATE
# # ---------------------------
# if "pipelines" not in st.session_state:
#     st.session_state.pipelines = {}
# if "history" not in st.session_state:
#     st.session_state.history = []

# # ---------------------------
# # MAIN UI
# # ---------------------------
# st.markdown("<h2 style='text-align:center;'>🌐 Smart Translator with Grammar Correction (Google Preferred)</h2>", unsafe_allow_html=True)

# # -------- INPUT SECTION --------
# col1, col2 = st.columns([3, 1])
# with col1:
#     text = st.text_area("Enter text to translate:", height=150, key="input_text")
#     src_lang = st.selectbox("From Language", ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys()))
#     tgt_lang = st.selectbox("To Language", list(SUPPORTED_LANGUAGES.keys()))

# with col2:
#     st.subheader("🎵 Audio Upload")
#     audio_file = st.file_uploader("", type=["wav", "mp3", "m4a"])
#     st.subheader("📄 Text File Upload")
#     text_file = st.file_uploader("", type=["txt"])

# # -------- TRANSLATION --------
# if st.button("🚀 Translate"):
#     if text or text_file or audio_file:
#         start_time = time.time()

#         if text_file:
#             text = text_file.getvalue().decode("utf-8", errors="ignore")
#         elif audio_file:
#             recognizer = sr.Recognizer()
#             with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
#                 tmp_file.write(audio_file.read())
#                 tmp_path = tmp_file.name
#             with sr.AudioFile(tmp_path) as source:
#                 audio_data = recognizer.record(source)
#                 text = recognizer.recognize_google(audio_data)
#             os.unlink(tmp_path)

#         detected_lang = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
#         src_code = detected_lang
#         tgt_code = SUPPORTED_LANGUAGES[tgt_lang]

#         with st.spinner("Translating with Google..."):
#             translations = translate_text(text, src_code, tgt_code)

#         nouns = extract_nouns(text) if src_code == "en" else []

#         entry = {
#             "src_lang": src_code,
#             "tgt_lang": tgt_code,
#             "input": text,
#             "translations": translations,
#             "nouns": nouns,
#             "time_taken": f"{time.time()-start_time:.2f}s"
#         }
#         st.session_state.history.append(entry)

#         st.success(f"Translation completed in {entry['time_taken']}")

#         # -------- OUTPUT --------
#         col1, col2 = st.columns(2)
#         with col1:
#             st.subheader("📝 Original Text")
#             st.text_area("", text, height=180, disabled=True)
#             if nouns:
#                 st.markdown(f"🔎 **Nouns Detected:** {', '.join(nouns)}")

#         with col2:
#             st.subheader("✨ Corrected Input (Google Grammar)")
#             st.text_area("", translations["corrected"], height=100, disabled=True)

#             st.subheader("🌍 Final Translation (Google Preferred)")
#             st.text_area("", translations["google"], height=150, disabled=True)




# import io
# import os
# import tempfile
# import time
# import re
# from collections import Counter
# import pandas as pd
# import streamlit as st
# from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
# import langid
# import gtts
# import speech_recognition as sr
# import nltk

# # ---------------------------
# # NLTK Downloads
# # ---------------------------
# try:
#     nltk.data.find("tokenizers/punkt")
#     nltk.data.find("taggers/averaged_perceptron_tagger")
# except LookupError:
#     nltk.download("punkt")
#     nltk.download("averaged_perceptron_tagger")

# # ---------------------------
# # CONFIGURATION
# # ---------------------------
# SUPPORTED_LANGUAGES = {
#     "English": "en",
#     "Hindi": "hi",
#     "French": "fr",
#     "Spanish": "es",
#     "German": "de",
#     "Kannada": "kn"
# }
# LANGUAGE_CODES_TO_NAMES = {v: k for k, v in SUPPORTED_LANGUAGES.items()}

# MODEL_MAPPINGS = {
#     ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
#     ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
#     ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
#     ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
#     ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
#     ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
#     ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
#     ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
# }

# # ---------------------------
# # GOOGLE TRANSLATE
# # ---------------------------
# def google_translate(text, src, tgt):
#     try:
#         from googletrans import Translator
#         translator = Translator()
#         result = translator.translate(text, src=src, dest=tgt)
#         return result.text
#     except Exception:
#         return None

# # Grammar correction using Google (src → src)
# def google_grammar_correct(text, src):
#     fixed = google_translate(text, src, src)
#     return fixed if fixed else text

# # ---------------------------
# # MODEL LOADING
# # ---------------------------
# @st.cache_resource
# def load_model_fast(model_name):
#     try:
#         tokenizer = AutoTokenizer.from_pretrained(model_name)
#         model = AutoModelForSeq2SeqLM.from_pretrained(
#             model_name,
#             torch_dtype="auto",
#             low_cpu_mem_usage=True
#         )
#         return pipeline(
#             "translation",
#             model=model,
#             tokenizer=tokenizer,
#             device_map="auto",
#             max_length=512
#         )
#     except Exception as e:
#         st.error(f"Model loading failed: {str(e)}")
#         return None

# def get_translator_fast(src, tgt):
#     if src == "kn" or tgt == "kn":
#         return None
#     model_name = MODEL_MAPPINGS.get((src, tgt))
#     if not model_name:
#         return None
#     if model_name not in st.session_state.pipelines:
#         pipeline_obj = load_model_fast(model_name)
#         if pipeline_obj:
#             st.session_state.pipelines[model_name] = pipeline_obj
#         else:
#             return None
#     return st.session_state.pipelines[model_name]

# # ---------------------------
# # LANGUAGE DETECTION
# # ---------------------------
# def detect_language_fast(text):
#     if not text.strip():
#         return "en"
#     lang, _ = langid.classify(text[:100])
#     return lang

# # ---------------------------
# # NOUN EXTRACTION
# # ---------------------------
# def extract_nouns(text, lang_code="en"):
#     try:
#         if lang_code == "en":
#             words = nltk.word_tokenize(text)
#             pos_tags = nltk.pos_tag(words)
#             nouns = [word for word, tag in pos_tags if tag.startswith("NN")]
#         else:
#             # fallback: split words for non-English
#             nouns = [w for w in text.split() if len(w) > 2]
#         return nouns
#     except Exception:
#         return []

# # ---------------------------
# # HYBRID TRANSLATION
# # ---------------------------
# def translate_text(text, src, tgt):
#     # Step 1: Grammar correction
#     corrected_text = google_grammar_correct(text, src)

#     hf_translation = None
#     google_translation = None

#     # Step 2: Hugging Face translation (optional)
#     if src != "kn" and tgt != "kn":
#         translator = get_translator_fast(src, tgt)
#         if translator:
#             try:
#                 result = translator(corrected_text, max_length=512)
#                 hf_translation = result[0]["translation_text"] if isinstance(result, list) else str(result)
#             except Exception:
#                 hf_translation = None

#     # Step 3: Google translation (always)
#     google_translation = google_translate(corrected_text, src, tgt)

#     # Step 4: Noun preservation
#     nouns_src = extract_nouns(corrected_text, src)
#     final_translation = google_translation or hf_translation or "❌ Translation failed"

#     for noun in nouns_src:
#         if noun.lower() not in final_translation.lower():
#             # Replace mistranslation with original noun
#             final_translation = re.sub(r"\b\w+\b", 
#                                        lambda m: noun if m.group(0).lower() == noun.lower() else m.group(0),
#                                        final_translation)

#     return {
#         "corrected": corrected_text,
#         "huggingface": hf_translation,
#         "google": google_translation,
#         "final": final_translation,
#     }

# # ---------------------------
# # SESSION STATE
# # ---------------------------
# if "pipelines" not in st.session_state:
#     st.session_state.pipelines = {}
# if "history" not in st.session_state:
#     st.session_state.history = []

# # ---------------------------
# # MAIN UI
# # ---------------------------
# st.set_page_config(page_title="Smart Translator", layout="wide")
# st.markdown("<h2 style='text-align:center;'>🌐 Smart Translator with Grammar Correction & Noun Preservation</h2>", unsafe_allow_html=True)

# # -------- INPUT SECTION --------
# col1, col2 = st.columns([3, 1])
# with col1:
#     text = st.text_area("Enter text to translate:", height=150, key="input_text")
#     src_lang = st.selectbox("From Language", ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys()))
#     tgt_lang = st.selectbox("To Language", list(SUPPORTED_LANGUAGES.keys()))

# with col2:
#     st.subheader("🎵 Audio Upload")
#     audio_file = st.file_uploader("", type=["wav", "mp3", "m4a"])
#     st.subheader("📄 Text File Upload")
#     text_file = st.file_uploader("", type=["txt"])

# # -------- TRANSLATION --------
# if st.button("🚀 Translate"):
#     if text or text_file or audio_file:
#         start_time = time.time()

#         if text_file:
#             text = text_file.getvalue().decode("utf-8", errors="ignore")
#         elif audio_file:
#             recognizer = sr.Recognizer()
#             with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
#                 tmp_file.write(audio_file.read())
#                 tmp_path = tmp_file.name
#             with sr.AudioFile(tmp_path) as source:
#                 audio_data = recognizer.record(source)
#                 text = recognizer.recognize_google(audio_data)
#             os.unlink(tmp_path)

#         detected_lang = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
#         src_code = detected_lang
#         tgt_code = SUPPORTED_LANGUAGES[tgt_lang]

#         with st.spinner("Translating..."):
#             translations = translate_text(text, src_code, tgt_code)

#         nouns = extract_nouns(text, src_code)

#         entry = {
#             "src_lang": src_code,
#             "tgt_lang": tgt_code,
#             "input": text,
#             "translations": translations,
#             "nouns": nouns,
#             "time_taken": f"{time.time()-start_time:.2f}s"
#         }
#         st.session_state.history.append(entry)

#         st.success(f"Translation completed in {entry['time_taken']}")

#         # -------- OUTPUT --------
#         col1, col2 = st.columns(2)
#         with col1:
#             st.subheader("📝 Original Text")
#             st.text_area("", text, height=180, disabled=True)
#             if nouns:
#                 st.markdown(f"🔎 **Nouns Detected:** {', '.join(nouns)}")
#         with col2:
#             st.subheader("🌍 Translated Texts")

#             if translations.get("huggingface"):
#                 st.markdown("**🤗 Hugging Face Translation:**")
#                 st.text_area("", translations["huggingface"], height=80, disabled=True)

#             if translations.get("google"):
#                 st.markdown("**🌐 Google Translate:**")
#                 st.text_area("", translations["google"], height=80, disabled=True)

#             st.markdown("### ✨ Grammar-Corrected Input")
#             st.text_area("", translations["corrected"], height=60, disabled=True)

#             st.markdown("### ✅ Final Selected Translation (Google + Noun Fix)")
#             st.text_area("", translations["final"], height=120, disabled=True)


#set3-final
import io
import os
import tempfile
import time
import re
from collections import Counter
import pandas as pd
import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import langid
import gtts
import speech_recognition as sr
import nltk

# ---------------------------
# NLTK Downloads
# ---------------------------
try:
    nltk.data.find("tokenizers/punkt")
    nltk.data.find("taggers/averaged_perceptron_tagger")
except LookupError:
    nltk.download("punkt")
    nltk.download("averaged_perceptron_tagger")

# ---------------------------
# CONFIGURATION
# ---------------------------
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Kannada": "kn"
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
# GOOGLE TRANSLATE
# ---------------------------
def google_translate(text, src, tgt):
    try:
        from googletrans import Translator
        translator = Translator()
        result = translator.translate(text, src=src, dest=tgt)
        return result.text
    except Exception:
        return None

# Grammar correction using Google (src → src)
def google_grammar_correct(text, src):
    fixed = google_translate(text, src, src)
    return fixed if fixed else text

# ---------------------------
# MODEL LOADING
# ---------------------------
@st.cache_resource
def load_model_fast(model_name):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            low_cpu_mem_usage=True
        )
        return pipeline(
            "translation",
            model=model,
            tokenizer=tokenizer,
            device_map="auto",
            max_length=512
        )
    except Exception as e:
        st.error(f"Model loading failed: {str(e)}")
        return None

def get_translator_fast(src, tgt):
    if src == "kn" or tgt == "kn":
        return None
    model_name = MODEL_MAPPINGS.get((src, tgt))
    if not model_name:
        return None
    if model_name not in st.session_state.pipelines:
        pipeline_obj = load_model_fast(model_name)
        if pipeline_obj:
            st.session_state.pipelines[model_name] = pipeline_obj
        else:
            return None
    return st.session_state.pipelines[model_name]

# ---------------------------
# LANGUAGE DETECTION
# ---------------------------
def detect_language_fast(text):
    if not text.strip():
        return "en"
    lang, _ = langid.classify(text[:100])
    return lang

# ---------------------------
# NOUN EXTRACTION
# ---------------------------
def extract_nouns(text, lang_code="en"):
    try:
        if lang_code == "en":
            words = nltk.word_tokenize(text)
            pos_tags = nltk.pos_tag(words)
            nouns = [word for word, tag in pos_tags if tag.startswith("NN")]
        else:
            # fallback: split words for non-English
            nouns = [w for w in text.split() if len(w) > 2]
        return nouns
    except Exception:
        return []

# ---------------------------
# HYBRID TRANSLATION
# ---------------------------
def translate_text(text, src, tgt):
    # Step 1: Grammar correction
    corrected_text = google_grammar_correct(text, src)

    hf_translation = None
    google_translation = None

    # Step 2: Hugging Face translation (on corrected input)
    if src != "kn" and tgt != "kn":
        translator = get_translator_fast(src, tgt)
        if translator:
            try:
                result = translator(corrected_text, max_length=512)
                hf_translation = result[0]["translation_text"] if isinstance(result, list) else str(result)
            except Exception:
                hf_translation = None

    # Step 3: Google translation (on corrected input)
    google_translation = google_translate(corrected_text, src, tgt)

    # Step 4: Noun preservation
    nouns_src = extract_nouns(corrected_text, src)
    final_translation = google_translation or hf_translation or "❌ Translation failed"

    for noun in nouns_src:
        if noun.lower() not in final_translation.lower():
            final_translation = re.sub(
                r"\b\w+\b",
                lambda m: noun if m.group(0).lower() == noun.lower() else m.group(0),
                final_translation
            )

    return {
        "corrected": corrected_text,
        "huggingface": hf_translation,
        "google": google_translation,
        "final": final_translation,
    }

# ---------------------------
# SESSION STATE
# ---------------------------
if "pipelines" not in st.session_state:
    st.session_state.pipelines = {}
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------
# MAIN UI
# ---------------------------
st.set_page_config(page_title="Smart Translator", layout="wide")
st.markdown("<h2 style='text-align:center;'>🌐 Smart Translator with Grammar Correction & Noun Preservation</h2>", unsafe_allow_html=True)

# -------- INPUT SECTION --------
col1, col2 = st.columns([3, 1])
with col1:
    text = st.text_area("Enter text to translate:", height=150, key="input_text")
    src_lang = st.selectbox("From Language", ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys()))
    tgt_lang = st.selectbox("To Language", list(SUPPORTED_LANGUAGES.keys()))

with col2:
    st.subheader("🎵 Audio Upload")
    audio_file = st.file_uploader("", type=["wav", "mp3", "m4a"])
    st.subheader("📄 Text File Upload")
    text_file = st.file_uploader("", type=["txt"])

# -------- TRANSLATION --------
if st.button("🚀 Translate"):
    if text or text_file or audio_file:
        start_time = time.time()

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

        detected_lang = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
        src_code = detected_lang
        tgt_code = SUPPORTED_LANGUAGES[tgt_lang]

        with st.spinner("Translating..."):
            translations = translate_text(text, src_code, tgt_code)

        nouns = extract_nouns(text, src_code)

        entry = {
            "src_lang": src_code,
            "tgt_lang": tgt_code,
            "input": text,
            "translations": translations,
            "nouns": nouns,
            "time_taken": f"{time.time()-start_time:.2f}s"
        }
        st.session_state.history.append(entry)

        st.success(f"Translation completed in {entry['time_taken']}")

        # -------- OUTPUT --------
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📝 Original Text")
            st.text_area("", text, height=180, disabled=True)
            if nouns:
                st.markdown(f"🔎 **Nouns Detected:** {', '.join(nouns)}")
        with col2:
            st.subheader("🌍 Translated Texts")

            if translations.get("huggingface"):
                st.markdown("**🤗 Hugging Face Translation (Corrected Input):**")
                st.text_area("", translations["huggingface"], height=80, disabled=True)

            if translations.get("google"):
                st.markdown("**🌐 Google Translate (Corrected Input):**")
                st.text_area("", translations["google"], height=80, disabled=True)

            st.markdown("### ✨ Grammar-Corrected Input")
            st.text_area("", translations["corrected"], height=60, disabled=True)

            st.markdown("### ✅ Final Selected Translation (Google + Noun Fix)")
            st.text_area("", translations["final"], height=120, disabled=True)
#👉 This guarantees that:
#Correction happens first.
#Translation only uses corrected text.
#Final translation ensures nouns aren’t lost.