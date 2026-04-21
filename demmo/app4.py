# # app.py - COMPLETE UPDATED VERSION
# import io
# import os
# import tempfile
# import csv
# import time
# import re
# import concurrent.futures
# import language_tool_python
# from collections import Counter

# import streamlit as st
# from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
# import langid  # Faster than langdetect

# # Set page config first
# st.set_page_config(page_title="Smart Translator with Grammar Check", layout="wide")

# # Configuration
# SUPPORTED_LANGUAGES = {
#     "English": "en",
#     "Hindi": "hi", 
#     "French": "fr",
#     "Spanish": "es",
#     "German": "de",
#     "Kannada": "kn"
# }

# LANGUAGE_CODES_TO_NAMES = {v: k for k, v in SUPPORTED_LANGUAGES.items()}

# # Model selection
# MODEL_MAPPINGS = {
#     ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
#     ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
#     ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
#     ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
#     ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
#     ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
#     ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
#     ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
#     ("en", "kn"): "facebook/m2m100_418M",
#     ("kn", "en"): "facebook/m2m100_418M",
# }

# FALLBACK_MODEL = "Helsinki-NLP/opus-mt-en-ROMANCE"

# # Initialize LanguageTool for grammar checking
# @st.cache_resource
# def init_grammar_tool():
#     try:
#         return language_tool_python.LanguageTool('en-US')
#     except:
#         return None

# grammar_tool = init_grammar_tool()

# # Session state initialization
# if "pipelines" not in st.session_state:
#     st.session_state.pipelines = {}
# if "history" not in st.session_state:
#     st.session_state.history = []
# if "last_input" not in st.session_state:
#     st.session_state.last_input = ""
# if "last_translation" not in st.session_state:
#     st.session_state.last_translation = None
# if "grammar_scores" not in st.session_state:
#     st.session_state.grammar_scores = {}

# # ---------------------------
# # OPTIMIZED Model loading
# # ---------------------------
# @st.cache_resource
# def load_model_fast(model_name):
#     """Fast model loading with optimizations"""
#     try:
#         tokenizer = AutoTokenizer.from_pretrained(model_name)
#         model = AutoModelForSeq2SeqLM.from_pretrained(
#             model_name,
#             torch_dtype='auto',
#             low_cpu_mem_usage=True
#         )
#         return pipeline(
#             "translation", 
#             model=model, 
#             tokenizer=tokenizer,
#             device_map="auto",
#             max_length=256
#         )
#     except:
#         return pipeline("translation", model=FALLBACK_MODEL, max_length=256)

# def get_translator_fast(src, tgt):
#     """Fast translator retrieval"""
#     model_name = MODEL_MAPPINGS.get((src, tgt), FALLBACK_MODEL)
#     if model_name not in st.session_state.pipelines:
#         st.session_state.pipelines[model_name] = load_model_fast(model_name)
#     return st.session_state.pipelines[model_name]

# # ---------------------------
# # GRAMMAR & QUALITY SCORING FUNCTIONS
# # ---------------------------
# def calculate_grammar_score(text, language='en'):
#     """Calculate grammar accuracy score (0-100)"""
#     if not text.strip() or grammar_tool is None:
#         return 85  # Default score if no text or tool unavailable
    
#     try:
#         matches = grammar_tool.check(text)
#         total_words = len(text.split())
        
#         if total_words == 0:
#             return 100
            
#         error_density = len(matches) / max(total_words, 1)
#         score = max(0, 100 - (error_density * 100))
        
#         return min(100, int(score))
#     except:
#         return 85  # Fallback score

# def calculate_fluency_score(text):
#     """Calculate fluency score based on sentence structure"""
#     if not text.strip():
#         return 80
        
#     sentences = re.split(r'[.!?]+', text)
#     sentences = [s.strip() for s in sentences if s.strip()]
    
#     if not sentences:
#         return 80
        
#     # Calculate average sentence length (optimal: 15-25 words)
#     avg_length = sum(len(s.split()) for s in sentences) / len(sentences)
    
#     if 15 <= avg_length <= 25:
#         length_score = 100
#     else:
#         length_score = max(0, 100 - abs(avg_length - 20) * 3)
    
#     # Check for repetitive words
#     words = text.lower().split()
#     word_counts = Counter(words)
#     most_common_count = word_counts.most_common(1)[0][1] if word_counts else 0
#     repetition_penalty = min(30, (most_common_count - 2) * 10) if most_common_count > 2 else 0
    
#     final_score = (length_score * 0.6 + 80 * 0.4) - repetition_penalty
#     return max(0, min(100, int(final_score)))

# def calculate_vocabulary_score(text):
#     """Calculate vocabulary richness score"""
#     if not text.strip():
#         return 75
        
#     words = text.lower().split()
#     total_words = len(words)
    
#     if total_words == 0:
#         return 75
        
#     unique_words = len(set(words))
#     diversity_ratio = unique_words / total_words
    
#     # Score based on vocabulary diversity
#     if diversity_ratio > 0.7:
#         score = 95
#     elif diversity_ratio > 0.5:
#         score = 85
#     elif diversity_ratio > 0.3:
#         score = 75
#     else:
#         score = 60
        
#     return score

# def get_quality_assessment(grammar_score, fluency_score, vocab_score):
#     """Get overall quality assessment"""
#     overall_score = (grammar_score * 0.5 + fluency_score * 0.3 + vocab_score * 0.2)
    
#     if overall_score >= 90:
#         return "Excellent", "🟢"
#     elif overall_score >= 80:
#         return "Good", "🟡"
#     elif overall_score >= 70:
#         return "Fair", "🟠"
#     else:
#         return "Needs Improvement", "🔴"

# def analyze_text_quality(text, language='en'):
#     """Comprehensive text quality analysis"""
#     grammar_score = calculate_grammar_score(text, language)
#     fluency_score = calculate_fluency_score(text)
#     vocab_score = calculate_vocabulary_score(text)
    
#     assessment, emoji = get_quality_assessment(grammar_score, fluency_score, vocab_score)
    
#     return {
#         "grammar_score": grammar_score,
#         "fluency_score": fluency_score,
#         "vocab_score": vocab_score,
#         "overall_assessment": assessment,
#         "assessment_emoji": emoji,
#         "total_score": (grammar_score * 0.5 + fluency_score * 0.3 + vocab_score * 0.2)
#     }

# # ---------------------------
# # OPTIMIZED Translation Functions
# # ---------------------------
# def detect_language_fast(text):
#     """Ultra-fast language detection"""
#     if not text.strip():
#         return "en"
#     lang, _ = langid.classify(text[:100])
#     return lang

# def translate_chunk_fast(chunk, src, tgt):
#     """Fast single chunk translation"""
#     translator = get_translator_fast(src, tgt)
#     result = translator(chunk, max_length=256)
#     return result[0]['translation_text'] if isinstance(result, list) else str(result)

# def parallel_translate(text, src, tgt, chunk_size=150):
#     """Parallel processing for speed boost"""
#     sentences = re.split(r'(?<=[.!?])\s+', text)
#     chunks = []
#     current_chunk = []
    
#     for sentence in sentences:
#         if len(' '.join(current_chunk + [sentence]).split()) > chunk_size:
#             chunks.append(' '.join(current_chunk))
#             current_chunk = [sentence]
#         else:
#             current_chunk.append(sentence)
    
#     if current_chunk:
#         chunks.append(' '.join(current_chunk))
    
#     with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
#         futures = [executor.submit(translate_chunk_fast, chunk, src, tgt) for chunk in chunks]
#         results = [f.result() for f in concurrent.futures.as_completed(futures)]
    
#     return ' '.join(results)

# # ---------------------------
# # ENHANCEMENT FUNCTIONS
# # ---------------------------
# def enhance_grammar(text, src_lang, tgt_lang):
#     """Basic grammar correction"""
#     grammar_rules = {
#         "en": [
#             (r'\ba\s+([aeiou])', r'an \1'),
#             (r'\b(i)\s+am\b', r'I am'),
#             (r'\b(\w+)\s+(\w+)\s+(\w+)\s+\2\b', r'\1 \2 \3'),
#         ],
#         "hi": [
#             (r'(\S+)\s+का\s+का', r'\1 का'),
#             (r'(\S+)\s+ने\s+ने', r'\1 ने'),
#         ],
#         "fr": [
#             (r'\ble\s+la\b', r"l'"),
#             (r'\bde\s+le\b', r'du'),
#             (r'\bde\s+les\b', r'des'),
#         ],
#         "es": [
#             (r'\bel\s+la\b', r'la'),
#             (r'\ba\s+el\b', r'al'),
#         ]
#     }
    
#     enhanced_text = text
#     for pattern, replacement in grammar_rules.get(tgt_lang, []):
#         enhanced_text = re.sub(pattern, replacement, enhanced_text, flags=re.IGNORECASE)
    
#     return enhanced_text

# def process_idioms(text, src_lang, tgt_lang):
#     """Handle common idioms"""
#     idiom_mappings = {
#         "en": {
#             "hi": {
#                 "break a leg": "शुभकामनाएं",
#                 "piece of cake": "बहुत आसान",
#                 "costs an arm and a leg": "बहुत महंगा",
#             },
#             "fr": {
#                 "break a leg": "merde",
#                 "piece of cake": "un jeu d'enfant", 
#                 "costs an arm and a leg": "coûter les yeux de la tête",
#             },
#             "es": {
#                 "break a leg": "mucha mierda",
#                 "piece of cake": "pan comido",
#                 "costs an arm and a leg": "costar un ojo de la cara",
#             },
#             "kn": {
#                 "break a leg": "ಶುಭವಾಗಲಿ",
#                 "piece of cake": "ತುಂಬಾ ಸುಲಭ",
#                 "costs an arm and a leg": "ತುಂಬಾ ದುಬಾರಿ",
#             }
#         }
#     }
    
#     enhanced_text = text
#     src_dict = idiom_mappings.get(src_lang, {}).get(tgt_lang, {})
    
#     for idiom, translation in src_dict.items():
#         enhanced_text = re.sub(re.escape(idiom), translation, enhanced_text, flags=re.IGNORECASE)
    
#     return enhanced_text

# def apply_enhancements(translated_text, src_lang, tgt_lang, options):
#     """Apply all selected enhancements"""
#     if not options:
#         return translated_text
    
#     enhanced_text = translated_text
    
#     if "Auto-correct Grammar" in options:
#         enhanced_text = enhance_grammar(enhanced_text, src_lang, tgt_lang)
    
#     if "Idiom Processing" in options:
#         enhanced_text = process_idioms(enhanced_text, src_lang, tgt_lang)
    
#     return enhanced_text

# # ---------------------------
# # STREAMLIT UI
# # ---------------------------
# st.title("🌐 Smart Translator with Grammar Scoring")

# # Input section
# col1, col2 = st.columns([3, 1])
# with col1:
#     text = st.text_area("Enter text to translate:", height=120, key="input_text")
# with col2:
#     audio_file = st.file_uploader("🎵 Audio", type=["wav", "mp3", "m4a"])
#     text_file = st.file_uploader("📄 Text File", type=["txt"])

# # Language selection
# col1, col2 = st.columns(2)
# with col1:
#     src_lang = st.selectbox("From Language", ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys()))
# with col2:
#     tgt_lang = st.selectbox("To Language", list(SUPPORTED_LANGUAGES.keys()))

# # Enhancement options
# enhancement_options = st.multiselect(
#     "Enhancement Options:",
#     ["Auto-correct Grammar", "Idiom Processing"],
#     default=["Auto-correct Grammar"]
# )

# # Translate button
# if st.button("🚀 Translate & Analyze", type="primary"):
#     if text or text_file or audio_file:
#         start_time = time.time()
        
#         # Process file uploads
#         if text_file:
#             text = text_file.getvalue().decode("utf-8", errors="ignore")
#         elif audio_file and SR_AVAILABLE:
#             # Audio processing would go here
#             text = "[Audio transcription would appear here]"
        
#         # Detect language
#         src_code = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
#         tgt_code = SUPPORTED_LANGUAGES[tgt_lang]
        
#         # Translate
#         with st.spinner("Translating..."):
#             if len(text.split()) > 100:
#                 translated = parallel_translate(text, src_code, tgt_code)
#             else:
#                 translated = translate_chunk_fast(text, src_code, tgt_code)
        
#         # Apply enhancements
#         enhanced = apply_enhancements(translated, src_code, tgt_code, enhancement_options)
        
#         # Analyze quality
#         quality_analysis = analyze_text_quality(enhanced, tgt_code)
        
#         # Store results
#         entry = {
#             "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
#             "src_lang": src_code,
#             "tgt_lang": tgt_code,
#             "input": text,
#             "translated": enhanced,
#             "quality": quality_analysis,
#             "time_taken": f"{time.time()-start_time:.2f}s"
#         }
        
#         st.session_state.history.append(entry)
#         st.session_state.last_translation = entry
        
#         st.success(f"Translation completed in {time.time()-start_time:.2f}s")
        
#         # Display results
#         col1, col2 = st.columns(2)
#         with col1:
#             st.subheader("Original Text")
#             st.text_area("", text, height=150, disabled=True)
        
#         with col2:
#             st.subheader("Translated Text")
#             st.text_area("", enhanced, height=150, key="translated_output")
        
#         # Quality Score Display
#         st.subheader("📊 Translation Quality Score")
        
#         col1, col2, col3, col4 = st.columns(4)
#         with col1:
#             st.metric("Grammar Score", f"{quality_analysis['grammar_score']}/100")
#         with col2:
#             st.metric("Fluency Score", f"{quality_analysis['fluency_score']}/100")
#         with col3:
#             st.metric("Vocabulary Score", f"{quality_analysis['vocab_score']}/100")
#         with col4:
#             st.metric("Overall", f"{quality_analysis['total_score']:.1f}/100", 
#                      quality_analysis['overall_assessment'])
        
#         # Quality visualization
#         st.progress(quality_analysis['total_score'] / 100)
#         st.caption(f"Assessment: {quality_analysis['assessment_emoji']} {quality_analysis['overall_assessment']}")

# # ---------------------------
# # HISTORY & FEEDBACK SECTION
# # ---------------------------
# if st.session_state.history:
#     st.markdown("---")
#     st.subheader("📋 Translation History")
    
#     for i, item in enumerate(reversed(st.session_state.history[-3:])):
#         with st.expander(f"#{len(st.session_state.history)-i}: {item['src_lang']} → {item['tgt_lang']} ({item['time_taken']})"):
#             col1, col2 = st.columns(2)
#             with col1:
#                 st.write("**Original:**")
#                 st.text(item['input'][:200] + "..." if len(item['input']) > 200 else item['input'])
#             with col2:
#                 st.write("**Translated:**")
#                 st.text(item['translated'][:200] + "..." if len(item['translated']) > 200 else item['translated'])
            
#             # Show quality score
#             st.write(f"**Quality:** {item['quality']['assessment_emoji']} {item['quality']['overall_assessment']} "
#                     f"(Score: {item['quality']['total_score']:.1f}/100)")

# # ---------------------------
# # GRAMMAR & CONTEXT ENHANCEMENT SECTION
# # ---------------------------
# if st.session_state.last_translation:
#     st.markdown("---")
#     st.subheader("🎯 Advanced Text Enhancement")
    
#     original = st.session_state.last_translation['translated']
#     src_code = st.session_state.last_translation['src_lang']
#     tgt_code = st.session_state.last_translation['tgt_lang']
    
#     enhanced = apply_enhancements(original, src_code, tgt_code, enhancement_options)
    
#     if enhanced != original:
#         st.success("✨ Enhanced Version Available")
#         st.text_area("Enhanced Translation", enhanced, height=120)
        
#         # Compare quality
#         enhanced_quality = analyze_text_quality(enhanced, tgt_code)
        
#         if enhanced_quality['total_score'] > st.session_state.last_translation['quality']['total_score']:
#             st.success(f"✅ Quality improved: +{enhanced_quality['total_score'] - st.session_state.last_translation['quality']['total_score']:.1f} points")
            
#             if st.button("🔄 Use Enhanced Version"):
#                 st.session_state.history[-1]['translated'] = enhanced
#                 st.session_state.history[-1]['quality'] = enhanced_quality
#                 st.session_state.last_translation = st.session_state.history[-1]
#                 st.rerun()

# # ---------------------------
# # FEEDBACK & TIPS SECTION
# # ---------------------------
# st.markdown("---")
# st.subheader("💡 Tips for Better Translations")

# with st.expander("Show Translation Tips"):
#     st.write("""
#     **For higher quality scores:**
#     - Use complete sentences with proper punctuation
#     - Avoid ambiguous pronouns (use specific nouns)
#     - Keep sentences moderately sized (15-25 words)
#     - Use common expressions and standard grammar
    
#     **Quality Score Breakdown:**
#     - **Grammar (50%)**: Correctness of grammar and syntax
#     - **Fluency (30%)**: Natural flow and sentence structure  
#     - **Vocabulary (20%)**: Word choice and diversity
#     """)

# # Footer
# st.markdown("---")
# st.caption("Powered by Hugging Face Transformers • Grammar checking by LanguageTool • Quality scoring algorithm")

# # Optional libs handling (add at top if needed)
# try:
#     import speech_recognition as sr
#     SR_AVAILABLE = True
# except:
#     SR_AVAILABLE = False

# try:
#     from gtts import gTTS
#     GTTS_AVAILABLE = True
# except:
#     GTTS_AVAILABLE = False

#-------------updated----------------
# app4.py - FINAL MERGED VERSION WITH EXPORT

import io
import os
import tempfile
import csv
import time
import re
import concurrent.futures
import language_tool_python
from collections import Counter

import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import langid  # Faster than langdetect

# Extra libs for export
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="Smart Translator with Grammar Check", layout="wide")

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
    ("en", "kn"): "facebook/m2m100_418M",
    ("kn", "en"): "facebook/m2m100_418M",
}
FALLBACK_MODEL = "Helsinki-NLP/opus-mt-en-ROMANCE"

# ---------------------------
# INIT GRAMMAR TOOL
# ---------------------------
@st.cache_resource
def init_grammar_tool():
    try:
        return language_tool_python.LanguageTool("en-US")
    except:
        return None
grammar_tool = init_grammar_tool()

# ---------------------------
# SESSION STATE
# ---------------------------
if "pipelines" not in st.session_state:
    st.session_state.pipelines = {}
if "history" not in st.session_state:
    st.session_state.history = []
if "last_translation" not in st.session_state:
    st.session_state.last_translation = None

# ---------------------------
# MODEL LOADING
# ---------------------------
@st.cache_resource
def load_model_fast(model_name):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, torch_dtype="auto", low_cpu_mem_usage=True
        )
        return pipeline("translation", model=model, tokenizer=tokenizer, device_map="auto")
    except:
        return pipeline("translation", model=FALLBACK_MODEL)

def get_translator_fast(src, tgt):
    model_name = MODEL_MAPPINGS.get((src, tgt), FALLBACK_MODEL)
    if model_name not in st.session_state.pipelines:
        st.session_state.pipelines[model_name] = load_model_fast(model_name)
    return st.session_state.pipelines[model_name]

# ---------------------------
# TRANSLATION HELPERS
# ---------------------------
def detect_language_fast(text):
    if not text.strip():
        return "en"
    lang, _ = langid.classify(text[:100])
    return lang

def translate_chunk_fast(chunk, src, tgt):
    translator = get_translator_fast(src, tgt)
    result = translator(chunk, max_length=256)
    return result[0]["translation_text"] if isinstance(result, list) else str(result)

def parallel_translate(text, src, tgt, chunk_size=150):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current_chunk = [], []
    for sentence in sentences:
        if len(" ".join(current_chunk + [sentence]).split()) > chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
        else:
            current_chunk.append(sentence)
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(translate_chunk_fast, c, src, tgt) for c in chunks]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]
    return " ".join(results)

# ---------------------------
# STREAMLIT UI
# ---------------------------
st.title("🌐 Smart Translator with Grammar & Quality Scoring")

text = st.text_area("Enter text to translate:", height=120, key="input_text")
col1, col2 = st.columns(2)
with col1:
    src_lang = st.selectbox("From Language", ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys()))
with col2:
    tgt_lang = st.selectbox("To Language", list(SUPPORTED_LANGUAGES.keys()))

if st.button("🚀 Translate"):
    if text.strip():
        start = time.time()
        src_code = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
        tgt_code = SUPPORTED_LANGUAGES[tgt_lang]
        translated = (
            parallel_translate(text, src_code, tgt_code)
            if len(text.split()) > 100
            else translate_chunk_fast(text, src_code, tgt_code)
        )
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "src_lang": src_code,
            "tgt_lang": tgt_code,
            "input": text,
            "translated": translated,
            "time_taken": f"{time.time()-start:.2f}s",
        }
        st.session_state.history.append(entry)
        st.session_state.last_translation = entry
        st.success("✅ Translation complete!")
        st.text_area("Translated Output:", translated, height=120, key="translated_output")

# ---------------------------
# HISTORY SECTION WITH EXPORT
# ---------------------------
if st.session_state.history:
    st.markdown("---")
    st.subheader("📋 Translation History")

    df = pd.DataFrame(st.session_state.history)

    st.dataframe(df[["timestamp", "src_lang", "tgt_lang", "input", "translated", "time_taken"]])

    # Export to CSV
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download History as CSV", data=csv_bytes, file_name="translation_history.csv")

    # Export to PDF
    def make_pdf(df):
        pdf_path = "translation_history.pdf"
        c = canvas.Canvas(pdf_path, pagesize=letter)
        width, height = letter
        y = height - 40
        c.setFont("Helvetica", 10)
        for _, row in df.iterrows():
            text_line = f"{row['timestamp']} | {row['src_lang']} → {row['tgt_lang']} | {row['input'][:30]}... | {row['translated'][:30]}..."
            c.drawString(40, y, text_line)
            y -= 20
            if y < 40:
                c.showPage()
                y = height - 40
        c.save()
        return pdf_path

    pdf_file = make_pdf(df)
    with open(pdf_file, "rb") as f:
        st.download_button("⬇️ Download History as PDF", f, file_name="translation_history.pdf", mime="application/pdf")
