# app.py - COMPLETE UPDATED VERSION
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
import pandas as pd
from googletrans import Translator as GoogleTranslator
from gtts import gTTS
import base64

# Set page config first
st.set_page_config(page_title="Smart Translator with Grammar Check", layout="wide")

# Configuration
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Hindi": "hi", 
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Kannada": "kn"
}

LANGUAGE_CODES_TO_NAMES = {v: k for k, v in SUPPORTED_LANGUAGES.items()}

# Model selection
MODEL_MAPPINGS = {
    ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
    ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
    ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
    # Kannada will use Google Translate as fallback
}

FALLBACK_MODEL = "Helsinki-NLP/opus-mt-en-ROMANCE"

# Initialize Google Translator for fallback
google_translator = GoogleTranslator()

# Initialize LanguageTool for grammar checking
@st.cache_resource
def init_grammar_tool():
    try:
        return language_tool_python.LanguageTool('en-US')
    except:
        return None

grammar_tool = init_grammar_tool()

# Session state initialization
if "pipelines" not in st.session_state:
    st.session_state.pipelines = {}
if "history" not in st.session_state:
    st.session_state.history = []
if "last_input" not in st.session_state:
    st.session_state.last_input = ""
if "last_translation" not in st.session_state:
    st.session_state.last_translation = None
if "grammar_scores" not in st.session_state:
    st.session_state.grammar_scores = {}

# ---------------------------
# OPTIMIZED Model loading
# ---------------------------
@st.cache_resource
def load_model_fast(model_name):
    """Fast model loading with optimizations"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype='auto',
            low_cpu_mem_usage=True
        )
        return pipeline(
            "translation", 
            model=model, 
            tokenizer=tokenizer,
            device_map="auto",
            max_length=512
        )
    except:
        return None

def get_translator_fast(src, tgt):
    """Fast translator retrieval with Google fallback"""
    # Use Google Translate for Kannada and as fallback
    if src == "kn" or tgt == "kn" or (src, tgt) not in MODEL_MAPPINGS:
        return "google"
    
    model_name = MODEL_MAPPINGS.get((src, tgt), FALLBACK_MODEL)
    if model_name not in st.session_state.pipelines:
        pipeline_obj = load_model_fast(model_name)
        if pipeline_obj is None:
            return "google"
        st.session_state.pipelines[model_name] = pipeline_obj
    
    return st.session_state.pipelines[model_name]

# ---------------------------
# TEXT-TO-SPEECH FUNCTION
# ---------------------------
def text_to_speech(text, lang_code):
    """Convert text to speech and return audio data"""
    try:
        tts = gTTS(text=text, lang=lang_code, slow=False)
        audio_file = io.BytesIO()
        tts.write_to_fp(audio_file)
        audio_file.seek(0)
        return audio_file
    except Exception as e:
        st.error(f"Text-to-speech error: {e}")
        return None

def autoplay_audio(audio_bytes):
    """Generate HTML for audio autoplay"""
    b64 = base64.b64encode(audio_bytes.getvalue()).decode()
    md = f"""
        <audio controls autoplay="true">
        <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
        </audio>
    """
    return md

# ---------------------------
# GRAMMAR & QUALITY SCORING FUNCTIONS
# ---------------------------
def calculate_grammar_score(text, language='en'):
    """Calculate grammar accuracy score (0-100)"""
    if not text.strip() or grammar_tool is None:
        return 85  # Default score if no text or tool unavailable
    
    try:
        # Set language for grammar checking
        if language != 'en':
            try:
                tool = language_tool_python.LanguageTool(language)
            except:
                tool = grammar_tool
        else:
            tool = grammar_tool
            
        matches = tool.check(text)
        total_words = len(text.split())
        
        if total_words == 0:
            return 100
            
        error_density = len(matches) / max(total_words, 1)
        score = max(0, 100 - (error_density * 100))
        
        return min(100, int(score))
    except:
        return 85  # Fallback score

def calculate_fluency_score(text):
    """Calculate fluency score based on sentence structure"""
    if not text.strip():
        return 80
        
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        return 80
        
    # Calculate average sentence length (optimal: 15-25 words)
    avg_length = sum(len(s.split()) for s in sentences) / len(sentences)
    
    if 15 <= avg_length <= 25:
        length_score = 100
    else:
        length_score = max(0, 100 - abs(avg_length - 20) * 3)
    
    # Check for repetitive words
    words = text.lower().split()
    word_counts = Counter(words)
    most_common_count = word_counts.most_common(1)[0][1] if word_counts else 0
    repetition_penalty = min(30, (most_common_count - 2) * 10) if most_common_count > 2 else 0
    
    final_score = (length_score * 0.6 + 80 * 0.4) - repetition_penalty
    return max(0, min(100, int(final_score)))

def calculate_vocabulary_score(text):
    """Calculate vocabulary richness score"""
    if not text.strip():
        return 75
        
    words = text.lower().split()
    total_words = len(words)
    
    if total_words == 0:
        return 75
        
    unique_words = len(set(words))
    diversity_ratio = unique_words / total_words
    
    # Score based on vocabulary diversity
    if diversity_ratio > 0.7:
        score = 95
    elif diversity_ratio > 0.5:
        score = 85
    elif diversity_ratio > 0.3:
        score = 75
    else:
        score = 60
        
    return score

def get_quality_assessment(grammar_score, fluency_score, vocab_score):
    """Get overall quality assessment"""
    overall_score = (grammar_score * 0.5 + fluency_score * 0.3 + vocab_score * 0.2)
    
    if overall_score >= 90:
        return "Excellent", "🟢"
    elif overall_score >= 80:
        return "Good", "🟡"
    elif overall_score >= 70:
        return "Fair", "🟠"
    else:
        return "Needs Improvement", "🔴"

def analyze_text_quality(text, language='en'):
    """Comprehensive text quality analysis"""
    grammar_score = calculate_grammar_score(text, language)
    fluency_score = calculate_fluency_score(text)
    vocab_score = calculate_vocabulary_score(text)
    
    assessment, emoji = get_quality_assessment(grammar_score, fluency_score, vocab_score)
    
    return {
        "grammar_score": grammar_score,
        "fluency_score": fluency_score,
        "vocab_score": vocab_score,
        "overall_assessment": assessment,
        "assessment_emoji": emoji,
        "total_score": (grammar_score * 0.5 + fluency_score * 0.3 + vocab_score * 0.2)
    }

# ---------------------------
# OPTIMIZED Translation Functions
# ---------------------------
def detect_language_fast(text):
    """Ultra-fast language detection"""
    if not text.strip():
        return "en"
    lang, confidence = langid.classify(text[:500])  # Use more text for better accuracy
    return lang

def translate_chunk_fast(chunk, src, tgt):
    """Fast single chunk translation"""
    translator = get_translator_fast(src, tgt)
    
    # Use Google Translate for Kannada or as fallback
    if translator == "google" or src == "kn" or tgt == "kn":
        try:
            result = google_translator.translate(chunk, src=src, dest=tgt)
            return result.text
        except:
            return chunk  # Return original if translation fails
    
    # Use HuggingFace model
    try:
        result = translator(chunk, max_length=512)
        return result[0]['translation_text'] if isinstance(result, list) else str(result)
    except:
        # Fallback to Google Translate if model fails
        try:
            result = google_translator.translate(chunk, src=src, dest=tgt)
            return result.text
        except:
            return chunk  # Return original if translation fails

def parallel_translate(text, src, tgt, chunk_size=150):
    """Parallel processing for speed boost"""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    
    for sentence in sentences:
        if len(' '.join(current_chunk + [sentence]).split()) > chunk_size:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
        else:
            current_chunk.append(sentence)
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(translate_chunk_fast, chunk, src, tgt) for chunk in chunks]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]
    
    return ' '.join(results)

# ---------------------------
# ENHANCEMENT FUNCTIONS
# ---------------------------
def enhance_grammar(text, src_lang, tgt_lang):
    """Basic grammar correction"""
    grammar_rules = {
        "en": [
            (r'\ba\s+([aeiou])', r'an \1'),
            (r'\b(i)\s+am\b', r'I am'),
            (r'\b(\w+)\s+(\w+)\s+(\w+)\s+\2\b', r'\1 \2 \3'),
            (r'\b(their|there|they\'re)\b', correct_their_there_theyre),
        ],
        "hi": [
            (r'(\S+)\s+का\s+का', r'\1 का'),
            (r'(\S+)\s+ने\s+ने', r'\1 ने'),
        ],
        "fr": [
            (r'\ble\s+la\b', r"l'"),
            (r'\bde\s+le\b', r'du'),
            (r'\bde\s+les\b', r'des'),
        ],
        "es": [
            (r'\bel\s+la\b', r'la'),
            (r'\ba\s+el\b', r'al'),
        ],
        "kn": [
            # Add Kannada-specific rules if available
        ]
    }
    
    enhanced_text = text
    for pattern, replacement in grammar_rules.get(tgt_lang, []):
        if callable(replacement):
            enhanced_text = replacement(enhanced_text)
        else:
            enhanced_text = re.sub(pattern, replacement, enhanced_text, flags=re.IGNORECASE)
    
    return enhanced_text

def correct_their_there_theyre(text):
    """Context-aware correction for their/there/they're"""
    # This is a simplified version - in a real app you'd use a more sophisticated approach
    text = re.sub(r'\btheir\b', 'there', text)  # Simple replacement for demo
    return text

def process_idioms(text, src_lang, tgt_lang):
    """Handle common idioms"""
    idiom_mappings = {
        "en": {
            "hi": {
                "break a leg": "शुभकामनाएं",
                "piece of cake": "बहुत आसान",
                "costs an arm and a leg": "बहुत महंगा",
                "hit the road": "चल पड़ना",
                "blessing in disguise": "संकट में अवसर",
            },
            "fr": {
                "break a leg": "merde",
                "piece of cake": "un jeu d'enfant", 
                "costs an arm and a leg": "coûter les yeux de la tête",
                "hit the road": "se mettre en route",
                "blessing in disguise": "un mal pour un bien",
            },
            "es": {
                "break a leg": "mucha mierda",
                "piece of cake": "pan comido",
                "costs an arm and a leg": "costar un ojo de la cara",
                "hit the road": "ponerse en camino",
                "blessing in disguise": "no hay mal que por bien no venga",
            },
            "kn": {
                "break a leg": "ಶುಭವಾಗಲಿ",
                "piece of cake": "ತುಂಬಾ ಸುಲಭ",
                "costs an arm and a leg": "ತುಂಬಾ ದುಬಾರಿ",
                "hit the road": "ರಸ್ತೆ ಹಿಡಿ",
                "blessing in disguise": "ಆಪತ್ತಿನಲ್ಲಿ ಅವಕಾಶ",
            }
        }
    }
    
    enhanced_text = text
    src_dict = idiom_mappings.get(src_lang, {}).get(tgt_lang, {})
    
    for idiom, translation in src_dict.items():
        enhanced_text = re.sub(re.escape(idiom), translation, enhanced_text, flags=re.IGNORECASE)
    
    return enhanced_text

def apply_enhancements(translated_text, src_lang, tgt_lang, options):
    """Apply all selected enhancements"""
    if not options:
        return translated_text
    
    enhanced_text = translated_text
    
    if "Auto-correct Grammar" in options:
        enhanced_text = enhance_grammar(enhanced_text, src_lang, tgt_lang)
    
    if "Idiom Processing" in options:
        enhanced_text = process_idioms(enhanced_text, src_lang, tgt_lang)
    
    return enhanced_text

# ---------------------------
# FILE PROCESSING FUNCTIONS
# ---------------------------
def process_text_file(file):
    """Process uploaded text file"""
    try:
        text = file.getvalue().decode("utf-8")
        return text
    except:
        try:
            text = file.getvalue().decode("latin-1")
            return text
        except:
            st.error("Could not read the file. Please make sure it's a valid text file.")
            return ""

# ---------------------------
# STREAMLIT UI
# ---------------------------
st.title("🌐 Smart Translator with Grammar Scoring")

# Sidebar for history
with st.sidebar:
    st.header("📋 Translation History")
    if st.session_state.history:
        for i, item in enumerate(reversed(st.session_state.history)):
            with st.expander(f"#{len(st.session_state.history)-i}: {LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])} ({item['time_taken']})"):
                st.write("**Original:**")
                st.text(item['input'][:100] + "..." if len(item['input']) > 100 else item['input'])
                st.write("**Translated:**")
                st.text(item['translated'][:100] + "..." if len(item['translated']) > 100 else item['translated'])
                
                # Show quality score
                if 'quality' in item:
                    st.write(f"**Quality:** {item['quality']['assessment_emoji']} {item['quality']['overall_assessment']} "
                            f"(Score: {item['quality']['total_score']:.1f}/100)")
                
                if st.button(f"Load this translation #{len(st.session_state.history)-i}"):
                    st.session_state.last_translation = item
                    st.rerun()
    else:
        st.info("No translation history yet.")

# Main content area
col1, col2 = st.columns([3, 1])
with col1:
    text = st.text_area("Enter text to translate:", height=120, key="input_text")
with col2:
    text_file = st.file_uploader("📄 Text File", type=["txt"])
    audio_file = st.file_uploader("🎵 Audio", type=["wav", "mp3", "m4a"])

# Language selection
col1, col2 = st.columns(2)
with col1:
    src_lang = st.selectbox("From Language", ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys()))
with col2:
    tgt_lang = st.selectbox("To Language", list(SUPPORTED_LANGUAGES.keys()))

# Enhancement options
enhancement_options = st.multiselect(
    "Enhancement Options:",
    ["Auto-correct Grammar", "Idiom Processing"],
    default=["Auto-correct Grammar"]
)

# Translate button
if st.button("🚀 Translate & Analyze", type="primary"):
    if text or text_file or audio_file:
        start_time = time.time()
        
        # Process file uploads
        if text_file:
            text = process_text_file(text_file)
            st.session_state.last_input = text
        elif audio_file:
            st.warning("Audio processing is not implemented in this version. Please use text input.")
            text = st.session_state.last_input if st.session_state.last_input else ""
        else:
            st.session_state.last_input = text
        
        # Validate input language if not auto-detect
        if src_lang != "Auto-detect":
            detected_lang = detect_language_fast(text)
            selected_lang_code = SUPPORTED_LANGUAGES[src_lang]
            
            if detected_lang != selected_lang_code:
                st.warning(f"⚠️ The detected language ({LANGUAGE_CODES_TO_NAMES.get(detected_lang, detected_lang)}) doesn't match your selection ({src_lang}). Proceeding with your selection.")
        
        # Detect language
        src_code = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
        tgt_code = SUPPORTED_LANGUAGES[tgt_lang]
        
        # Translate
        with st.spinner("Translating..."):
            if len(text.split()) > 100:
                translated = parallel_translate(text, src_code, tgt_code)
            else:
                translated = translate_chunk_fast(text, src_code, tgt_code)
        
        # Apply enhancements
        enhanced = apply_enhancements(translated, src_code, tgt_code, enhancement_options)
        
        # Analyze quality
        quality_analysis = analyze_text_quality(enhanced, tgt_code)
        
        # Store results
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "src_lang": src_code,
            "tgt_lang": tgt_code,
            "input": text,
            "translated": enhanced,
            "quality": quality_analysis,
            "time_taken": f"{time.time()-start_time:.2f}s"
        }
        
        st.session_state.history.append(entry)
        st.session_state.last_translation = entry
        
        st.success(f"Translation completed in {time.time()-start_time:.2f}s")
        
        # Display results
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Text")
            st.text_area("", text, height=150, disabled=True, key="original_text")
        
        with col2:
            st.subheader("Translated Text")
            st.text_area("", enhanced, height=150, key="translated_output")
            
            # Text-to-speech for translated text
            if st.button("🔊 Listen to translation"):
                audio_data = text_to_speech(enhanced, tgt_code)
                if audio_data:
                    st.markdown(autoplay_audio(audio_data), unsafe_allow_html=True)
        
        # Quality Score Display
        st.subheader("📊 Translation Quality Score")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Grammar Score", f"{quality_analysis['grammar_score']}/100")
        with col2:
            st.metric("Fluency Score", f"{quality_analysis['fluency_score']}/100")
        with col3:
            st.metric("Vocabulary Score", f"{quality_analysis['vocab_score']}/100")
        with col4:
            st.metric("Overall", f"{quality_analysis['total_score']:.1f}/100", 
                     quality_analysis['overall_assessment'])
        
        # Quality visualization
        st.progress(quality_analysis['total_score'] / 100)
        st.caption(f"Assessment: {quality_analysis['assessment_emoji']} {quality_analysis['overall_assessment']}")

# ---------------------------
# GRAMMAR & CONTEXT ENHANCEMENT SECTION
# ---------------------------
if st.session_state.last_translation:
    st.markdown("---")
    st.subheader("🎯 Advanced Text Enhancement")
    
    original = st.session_state.last_translation['translated']
    src_code = st.session_state.last_translation['src_lang']
    tgt_code = st.session_state.last_translation['tgt_lang']
    
    enhanced = apply_enhancements(original, src_code, tgt_code, enhancement_options)
    
    if enhanced != original:
        st.success("✨ Enhanced Version Available")
        
        col1, col2 = st.columns(2)
        with col1:
            st.text_area("Original Translation", original, height=120, key="original_translation")
        with col2:
            st.text_area("Enhanced Translation", enhanced, height=120, key="enhanced_translation")
        
        # Compare quality
        enhanced_quality = analyze_text_quality(enhanced, tgt_code)
        
        if enhanced_quality['total_score'] > st.session_state.last_translation['quality']['total_score']:
            st.success(f"✅ Quality improved: +{enhanced_quality['total_score'] - st.session_state.last_translation['quality']['total_score']:.1f} points")
            
            if st.button("🔄 Use Enhanced Version"):
                st.session_state.history[-1]['translated'] = enhanced
                st.session_state.history[-1]['quality'] = enhanced_quality
                st.session_state.last_translation = st.session_state.history[-1]
                st.rerun()
    else:
        st.info("No enhancements available for this text.")

# ---------------------------
# GRAMMAR CHECKER SECTION
# ---------------------------
st.markdown("---")
st.subheader("🔍 Grammar Checker")

grammar_text = st.text_area("Enter text to check grammar:", height=100, key="grammar_text")
if st.button("Check Grammar"):
    if grammar_text:
        if grammar_tool:
            matches = grammar_tool.check(grammar_text)
            
            if matches:
                st.warning(f"Found {len(matches)} grammar issue(s):")
                
                for i, match in enumerate(matches[:5]):  # Show first 5 issues
                    st.write(f"{i+1}. {match.message} (Suggested: {match.replacements[0] if match.replacements else 'N/A'})")
                
                if len(matches) > 5:
                    st.info(f"... and {len(matches) - 5} more issues")
            else:
                st.success("No grammar issues found!")
        else:
            st.error("Grammar checker is not available at the moment.")

# ---------------------------
# IDIOM PROCESSING SECTION
# ---------------------------
st.markdown("---")
st.subheader("💬 Idiom Processor")

idiom_text = st.text_area("Enter text with idioms:", height=100, key="idiom_text")
idiom_src_lang = st.selectbox("Source Language for Idioms", list(SUPPORTED_LANGUAGES.keys()))
idiom_tgt_lang = st.selectbox("Target Language for Idioms", list(SUPPORTED_LANGUAGES.keys()))

if st.button("Process Idioms"):
    if idiom_text:
        src_code = SUPPORTED_LANGUAGES[idiom_src_lang]
        tgt_code = SUPPORTED_LANGUAGES[idiom_tgt_lang]
        
        processed = process_idioms(idiom_text, src_code, tgt_code)
        
        if processed != idiom_text:
            st.success("Idioms processed!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.text_area("Original Text", idiom_text, height=120, key="original_idiom")
            with col2:
                st.text_area("Processed Text", processed, height=120, key="processed_idiom")
        else:
            st.info("No idioms detected or no translations available for detected idioms.")

# ---------------------------
# FEEDBACK & TIPS SECTION
# ---------------------------
st.markdown("---")
st.subheader("💡 Tips for Better Translations")

with st.expander("Show Translation Tips"):
    st.write("""
    **For higher quality scores:**
    - Use complete sentences with proper punctuation
    - Avoid ambiguous pronouns (use specific nouns)
    - Keep sentences moderately sized (15-25 words)
    - Use common expressions and standard grammar
    
    **Quality Score Breakdown:**
    - **Grammar (50%)**: Correctness of grammar and syntax
    - **Fluency (30%)**: Natural flow and sentence structure  
    - **Vocabulary (20%)**: Word choice and diversity
    """)

# Footer
st.markdown("---")
st.caption("Powered by Hugging Face Transformers • Google Translate • Grammar checking by LanguageTool • Quality scoring algorithm")