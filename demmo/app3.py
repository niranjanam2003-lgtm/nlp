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
# import pandas as pd
# from googletrans import Translator as GoogleTranslator
# from gtts import gTTS
# import base64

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
#     # Kannada will use Google Translate as fallback
# }

# FALLBACK_MODEL = "Helsinki-NLP/opus-mt-en-ROMANCE"

# # Initialize Google Translator for fallback
# google_translator = GoogleTranslator()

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
#             max_length=512
#         )
#     except:
#         return None

# def get_translator_fast(src, tgt):
#     """Fast translator retrieval with Google fallback"""
#     # Use Google Translate for Kannada and as fallback
#     if src == "kn" or tgt == "kn" or (src, tgt) not in MODEL_MAPPINGS:
#         return "google"
    
#     model_name = MODEL_MAPPINGS.get((src, tgt), FALLBACK_MODEL)
#     if model_name not in st.session_state.pipelines:
#         pipeline_obj = load_model_fast(model_name)
#         if pipeline_obj is None:
#             return "google"
#         st.session_state.pipelines[model_name] = pipeline_obj
    
#     return st.session_state.pipelines[model_name]

# # ---------------------------
# # TEXT-TO-SPEECH FUNCTION
# # ---------------------------
# def text_to_speech(text, lang_code):
#     """Convert text to speech and return audio data"""
#     try:
#         tts = gTTS(text=text, lang=lang_code, slow=False)
#         audio_file = io.BytesIO()
#         tts.write_to_fp(audio_file)
#         audio_file.seek(0)
#         return audio_file
#     except Exception as e:
#         st.error(f"Text-to-speech error: {e}")
#         return None

# def autoplay_audio(audio_bytes):
#     """Generate HTML for audio autoplay"""
#     b64 = base64.b64encode(audio_bytes.getvalue()).decode()
#     md = f"""
#         <audio controls autoplay="true">
#         <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
#         </audio>
#     """
#     return md

# # ---------------------------
# # GRAMMAR & QUALITY SCORING FUNCTIONS
# # ---------------------------
# def calculate_grammar_score(text, language='en'):
#     """Calculate grammar accuracy score (0-100)"""
#     if not text.strip() or grammar_tool is None:
#         return 85  # Default score if no text or tool unavailable
    
#     try:
#         # Set language for grammar checking
#         if language != 'en':
#             try:
#                 tool = language_tool_python.LanguageTool(language)
#             except:
#                 tool = grammar_tool
#         else:
#             tool = grammar_tool
            
#         matches = tool.check(text)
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
#     lang, confidence = langid.classify(text[:500])  # Use more text for better accuracy
#     return lang

# def translate_chunk_fast(chunk, src, tgt):
#     """Fast single chunk translation"""
#     translator = get_translator_fast(src, tgt)
    
#     # Use Google Translate for Kannada or as fallback
#     if translator == "google" or src == "kn" or tgt == "kn":
#         try:
#             result = google_translator.translate(chunk, src=src, dest=tgt)
#             return result.text
#         except:
#             return chunk  # Return original if translation fails
    
#     # Use HuggingFace model
#     try:
#         result = translator(chunk, max_length=512)
#         return result[0]['translation_text'] if isinstance(result, list) else str(result)
#     except:
#         # Fallback to Google Translate if model fails
#         try:
#             result = google_translator.translate(chunk, src=src, dest=tgt)
#             return result.text
#         except:
#             return chunk  # Return original if translation fails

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
#             (r'\b(their|there|they\'re)\b', correct_their_there_theyre),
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
#         ],
#         "kn": [
#             # Add Kannada-specific rules if available
#         ]
#     }
    
#     enhanced_text = text
#     for pattern, replacement in grammar_rules.get(tgt_lang, []):
#         if callable(replacement):
#             enhanced_text = replacement(enhanced_text)
#         else:
#             enhanced_text = re.sub(pattern, replacement, enhanced_text, flags=re.IGNORECASE)
    
#     return enhanced_text

# def correct_their_there_theyre(text):
#     """Context-aware correction for their/there/they're"""
#     # This is a simplified version - in a real app you'd use a more sophisticated approach
#     text = re.sub(r'\btheir\b', 'there', text)  # Simple replacement for demo
#     return text

# def process_idioms(text, src_lang, tgt_lang):
#     """Handle common idioms"""
#     idiom_mappings = {
#         "en": {
#             "hi": {
#                 "break a leg": "शुभकामनाएं",
#                 "piece of cake": "बहुत आसान",
#                 "costs an arm and a leg": "बहुत महंगा",
#                 "hit the road": "चल पड़ना",
#                 "blessing in disguise": "संकट में अवसर",
#             },
#             "fr": {
#                 "break a leg": "merde",
#                 "piece of cake": "un jeu d'enfant", 
#                 "costs an arm and a leg": "coûter les yeux de la tête",
#                 "hit the road": "se mettre en route",
#                 "blessing in disguise": "un mal pour un bien",
#             },
#             "es": {
#                 "break a leg": "mucha mierda",
#                 "piece of cake": "pan comido",
#                 "costs an arm and a leg": "costar un ojo de la cara",
#                 "hit the road": "ponerse en camino",
#                 "blessing in disguise": "no hay mal que por bien no venga",
#             },
#             "kn": {
#                 "break a leg": "ಶುಭವಾಗಲಿ",
#                 "piece of cake": "ತುಂಬಾ ಸುಲಭ",
#                 "costs an arm and a leg": "ತುಂಬಾ ದುಬಾರಿ",
#                 "hit the road": "ರಸ್ತೆ ಹಿಡಿ",
#                 "blessing in disguise": "ಆಪತ್ತಿನಲ್ಲಿ ಅವಕಾಶ",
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
# # FILE PROCESSING FUNCTIONS
# # ---------------------------
# def process_text_file(file):
#     """Process uploaded text file"""
#     try:
#         text = file.getvalue().decode("utf-8")
#         return text
#     except:
#         try:
#             text = file.getvalue().decode("latin-1")
#             return text
#         except:
#             st.error("Could not read the file. Please make sure it's a valid text file.")
#             return ""

# # ---------------------------
# # STREAMLIT UI
# # ---------------------------
# st.title("🌐 Smart Translator with Grammar Scoring")

# # Sidebar for history
# with st.sidebar:
#     st.header("📋 Translation History")
#     if st.session_state.history:
#         for i, item in enumerate(reversed(st.session_state.history)):
#             with st.expander(f"#{len(st.session_state.history)-i}: {LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])} ({item['time_taken']})"):
#                 st.write("**Original:**")
#                 st.text(item['input'][:100] + "..." if len(item['input']) > 100 else item['input'])
#                 st.write("**Translated:**")
#                 st.text(item['translated'][:100] + "..." if len(item['translated']) > 100 else item['translated'])
                
#                 # Show quality score
#                 if 'quality' in item:
#                     st.write(f"**Quality:** {item['quality']['assessment_emoji']} {item['quality']['overall_assessment']} "
#                             f"(Score: {item['quality']['total_score']:.1f}/100)")
                
#                 if st.button(f"Load this translation #{len(st.session_state.history)-i}"):
#                     st.session_state.last_translation = item
#                     st.rerun()
#     else:
#         st.info("No translation history yet.")

# # Main content area
# col1, col2 = st.columns([3, 1])
# with col1:
#     text = st.text_area("Enter text to translate:", height=120, key="input_text")
# with col2:
#     text_file = st.file_uploader("📄 Text File", type=["txt"])
#     audio_file = st.file_uploader("🎵 Audio", type=["wav", "mp3", "m4a"])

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
#             text = process_text_file(text_file)
#             st.session_state.last_input = text
#         elif audio_file:
#             st.warning("Audio processing is not implemented in this version. Please use text input.")
#             text = st.session_state.last_input if st.session_state.last_input else ""
#         else:
#             st.session_state.last_input = text
        
#         # Validate input language if not auto-detect
#         if src_lang != "Auto-detect":
#             detected_lang = detect_language_fast(text)
#             selected_lang_code = SUPPORTED_LANGUAGES[src_lang]
            
#             if detected_lang != selected_lang_code:
#                 st.warning(f"⚠️ The detected language ({LANGUAGE_CODES_TO_NAMES.get(detected_lang, detected_lang)}) doesn't match your selection ({src_lang}). Proceeding with your selection.")
        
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
#             st.text_area("", text, height=150, disabled=True, key="original_text")
        
#         with col2:
#             st.subheader("Translated Text")
#             st.text_area("", enhanced, height=150, key="translated_output")
            
#             # Text-to-speech for translated text
#             if st.button("🔊 Listen to translation"):
#                 audio_data = text_to_speech(enhanced, tgt_code)
#                 if audio_data:
#                     st.markdown(autoplay_audio(audio_data), unsafe_allow_html=True)
        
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
        
#         col1, col2 = st.columns(2)
#         with col1:
#             st.text_area("Original Translation", original, height=120, key="original_translation")
#         with col2:
#             st.text_area("Enhanced Translation", enhanced, height=120, key="enhanced_translation")
        
#         # Compare quality
#         enhanced_quality = analyze_text_quality(enhanced, tgt_code)
        
#         if enhanced_quality['total_score'] > st.session_state.last_translation['quality']['total_score']:
#             st.success(f"✅ Quality improved: +{enhanced_quality['total_score'] - st.session_state.last_translation['quality']['total_score']:.1f} points")
            
#             if st.button("🔄 Use Enhanced Version"):
#                 st.session_state.history[-1]['translated'] = enhanced
#                 st.session_state.history[-1]['quality'] = enhanced_quality
#                 st.session_state.last_translation = st.session_state.history[-1]
#                 st.rerun()
#     else:
#         st.info("No enhancements available for this text.")

# # ---------------------------
# # GRAMMAR CHECKER SECTION
# # ---------------------------
# st.markdown("---")
# st.subheader("🔍 Grammar Checker")

# grammar_text = st.text_area("Enter text to check grammar:", height=100, key="grammar_text")
# if st.button("Check Grammar"):
#     if grammar_text:
#         if grammar_tool:
#             matches = grammar_tool.check(grammar_text)
            
#             if matches:
#                 st.warning(f"Found {len(matches)} grammar issue(s):")
                
#                 for i, match in enumerate(matches[:5]):  # Show first 5 issues
#                     st.write(f"{i+1}. {match.message} (Suggested: {match.replacements[0] if match.replacements else 'N/A'})")
                
#                 if len(matches) > 5:
#                     st.info(f"... and {len(matches) - 5} more issues")
#             else:
#                 st.success("No grammar issues found!")
#         else:
#             st.error("Grammar checker is not available at the moment.")

# # ---------------------------
# # IDIOM PROCESSING SECTION
# # ---------------------------
# st.markdown("---")
# st.subheader("💬 Idiom Processor")

# idiom_text = st.text_area("Enter text with idioms:", height=100, key="idiom_text")
# idiom_src_lang = st.selectbox("Source Language for Idioms", list(SUPPORTED_LANGUAGES.keys()))
# idiom_tgt_lang = st.selectbox("Target Language for Idioms", list(SUPPORTED_LANGUAGES.keys()))

# if st.button("Process Idioms"):
#     if idiom_text:
#         src_code = SUPPORTED_LANGUAGES[idiom_src_lang]
#         tgt_code = SUPPORTED_LANGUAGES[idiom_tgt_lang]
        
#         processed = process_idioms(idiom_text, src_code, tgt_code)
        
#         if processed != idiom_text:
#             st.success("Idioms processed!")
            
#             col1, col2 = st.columns(2)
#             with col1:
#                 st.text_area("Original Text", idiom_text, height=120, key="original_idiom")
#             with col2:
#                 st.text_area("Processed Text", processed, height=120, key="processed_idiom")
#         else:
#             st.info("No idioms detected or no translations available for detected idioms.")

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
# st.caption("Powered by Hugging Face Transformers • Google Translate • Grammar checking by LanguageTool • Quality scoring algorithm")

#----------------
# app.py - COMPLETE UPDATED VERSION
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
# import googletrans
# from googletrans import Translator as GoogleTranslator
# import pandas as pd
# from gtts import gTTS
# import base64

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
# }

# FALLBACK_MODEL = "Helsinki-NLP/opus-mt-en-ROMANCE"

# # Initialize Google Translator
# google_translator = GoogleTranslator()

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
#             max_length=512
#         )
#     except:
#         return None

# def get_translator_fast(src, tgt):
#     """Fast translator retrieval"""
#     if (src, tgt) in [("en", "kn"), ("kn", "en")]:
#         return "google"  # Use Google for Kannada
    
#     model_name = MODEL_MAPPINGS.get((src, tgt), FALLBACK_MODEL)
#     if model_name not in st.session_state.pipelines:
#         st.session_state.pipelines[model_name] = load_model_fast(model_name)
#     return st.session_state.pipelines[model_name]

# # ---------------------------
# # TRANSLATION FUNCTIONS
# # ---------------------------
# def translate_with_google(text, src, tgt):
#     """Translate using Google Translate API"""
#     try:
#         result = google_translator.translate(text, src=src, dest=tgt)
#         return result.text
#     except:
#         return text  # Fallback to original text if translation fails

# def translate_text(text, src, tgt):
#     """Main translation function with fallback"""
#     # If source and target are the same, return original text
#     if src == tgt:
#         return text
    
#     # Use Google Translate for Kannada
#     if (src, tgt) in [("en", "kn"), ("kn", "en")]:
#         return translate_with_google(text, src, tgt)
    
#     # Try Hugging Face model first
#     translator = get_translator_fast(src, tgt)
#     if translator == "google" or translator is None:
#         # Fallback to Google Translate
#         return translate_with_google(text, src, tgt)
    
#     try:
#         result = translator(text, max_length=512)
#         return result[0]['translation_text'] if isinstance(result, list) else str(result)
#     except:
#         # Fallback to Google Translate if Hugging Face fails
#         return translate_with_google(text, src, tgt)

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
#     return translate_text(chunk, src, tgt)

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
#                 "hit the road": "चल पड़ना",
#                 "blessing in disguise": "संकट में अवसर",
#             },
#             "fr": {
#                 "break a leg": "merde",
#                 "piece of cake": "un jeu d'enfant", 
#                 "costs an arm and a leg": "coûter les yeux de la tête",
#                 "hit the road": "se mettre en route",
#                 "blessing in disguise": "un mal pour un bien",
#             },
#             "es": {
#                 "break a leg": "mucha mierda",
#                 "piece of cake": "pan comido",
#                 "costs an arm and a leg": "costar un ojo de la cara",
#                 "hit the road": "ponerse en camino",
#                 "blessing in disguise": "no hay mal que por bien no venga",
#             },
#             "kn": {
#                 "break a leg": "ಶುಭವಾಗಲಿ",
#                 "piece of cake": "ತುಂಬಾ ಸುಲಭ",
#                 "costs an arm and a leg": "ತುಂಬಾ ದುಬಾರಿ",
#                 "hit the road": "ಪ್ರಯಾಣ ಬೆಳೆಸು",
#                 "blessing in disguise": "ಅಪಾರದರ್ಶಕ ಆಶೀರ್ವಾದ",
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
# # TEXT-TO-SPEECH FUNCTION
# # ---------------------------
# def text_to_speech(text, lang_code):
#     """Convert text to speech and return audio data"""
#     try:
#         tts = gTTS(text=text, lang=lang_code, slow=False)
#         audio_file = io.BytesIO()
#         tts.write_to_fp(audio_file)
#         audio_file.seek(0)
#         return audio_file
#     except Exception as e:
#         st.error(f"Text-to-speech error: {e}")
#         return None

# # ---------------------------
# # FILE PROCESSING FUNCTIONS
# # ---------------------------
# def process_text_file(file):
#     """Process uploaded text file"""
#     try:
#         text = file.getvalue().decode("utf-8")
#         return text
#     except:
#         try:
#             text = file.getvalue().decode("latin-1")
#             return text
#         except:
#             st.error("Could not read the file. Please ensure it's a valid text file.")
#             return ""

# # ---------------------------
# # AUDIO PROCESSING FUNCTIONS
# # ---------------------------
# def process_audio_file(audio_file):
#     """Placeholder for audio processing"""
#     # This would normally use speech recognition libraries
#     # For now, we'll just return a placeholder message
#     return "[Audio transcription would appear here. Please install speech_recognition library for full functionality.]"

# # ---------------------------
# # STREAMLIT UI
# # ---------------------------
# st.title("🌐 Smart Translator with Grammar Scoring")

# # Sidebar for history
# with st.sidebar:
#     st.header("📋 Translation History")
#     if st.session_state.history:
#         for i, item in enumerate(reversed(st.session_state.history)):
#             if st.button(f"#{len(st.session_state.history)-i}: {LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])} ({item['time_taken']})", key=f"hist_{i}"):
#                 st.session_state.last_translation = item
#                 st.rerun()
#     else:
#         st.write("No translation history yet.")

# # Main content area
# col1, col2 = st.columns([3, 1])
# with col1:
#     text = st.text_area("Enter text to translate:", height=120, key="input_text")
# with col2:
#     text_file = st.file_uploader("📄 Text File", type=["txt"])
#     audio_file = st.file_uploader("🎵 Audio", type=["wav", "mp3", "m4a"])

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
#             text = process_text_file(text_file)
#             st.session_state.last_input = text
#         elif audio_file:
#             text = process_audio_file(audio_file)
#             st.session_state.last_input = text
        
#         # Detect language
#         detected_lang = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
        
#         # Check if detected language matches selected language
#         if src_lang != "Auto-detect" and detected_lang != SUPPORTED_LANGUAGES[src_lang]:
#             st.warning(f"⚠️ The detected language ({LANGUAGE_CODES_TO_NAMES.get(detected_lang, detected_lang)}) doesn't match the selected source language ({src_lang}). Proceeding with detected language.")
        
#         src_code = detected_lang
#         tgt_code = SUPPORTED_LANGUAGES[tgt_lang]
        
#         # Translate
#         with st.spinner("Translating..."):
#             if len(text.split()) > 100:
#                 translated = parallel_translate(text, src_code, tgt_code)
#             else:
#                 translated = translate_text(text, src_code, tgt_code)
        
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
#             st.text_area("", text, height=150, disabled=True, key="original_text")
        
#         with col2:
#             st.subheader("Translated Text")
#             st.text_area("", enhanced, height=150, key="translated_output")
        
#         # Text-to-speech for translated text
#         audio_data = text_to_speech(enhanced, tgt_code)
#         if audio_data:
#             st.audio(audio_data, format="audio/mp3")
        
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
# # GRAMMAR CHECKER SECTION
# # ---------------------------
# st.markdown("---")
# st.subheader("🔍 Grammar Checker")

# if grammar_tool is None:
#     st.warning("Grammar checker is not available at the moment. Please install language_tool_python for full functionality.")
# else:
#     grammar_text = st.text_area("Enter text to check grammar:", height=100, key="grammar_text")
#     if st.button("Check Grammar"):
#         if grammar_text:
#             matches = grammar_tool.check(grammar_text)
#             if matches:
#                 st.warning(f"Found {len(matches)} grammar issue(s):")
#                 for match in matches[:5]:  # Show first 5 issues
#                     st.write(f"- {match.message} (Suggested: {match.replacements})")
#             else:
#                 st.success("No grammar issues found!")

# # ---------------------------
# # IDIOM PROCESSING SECTION
# # ---------------------------
# st.markdown("---")
# st.subheader("💬 Idiom Processor")

# idiom_text = st.text_area("Enter text with idioms:", height=100, key="idiom_text")
# col1, col2 = st.columns(2)
# with col1:
#     idiom_src = st.selectbox("Source Language", list(SUPPORTED_LANGUAGES.keys()), key="idiom_src")
# with col2:
#     idiom_tgt = st.selectbox("Target Language", list(SUPPORTED_LANGUAGES.keys()), key="idiom_tgt")

# if st.button("Process Idioms"):
#     if idiom_text:
#         src_code = SUPPORTED_LANGUAGES[idiom_src]
#         tgt_code = SUPPORTED_LANGUAGES[idiom_tgt]
#         processed = process_idioms(idiom_text, src_code, tgt_code)
        
#         if processed != idiom_text:
#             st.success("Idioms processed:")
#             st.text_area("", processed, height=100, key="idiom_output")
#         else:
#             st.info("No idioms detected or no translation available for detected idioms.")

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
# st.caption("Powered by Hugging Face Transformers • Google Translate • LanguageTool • Quality scoring algorithm")

#----Step3 final
# app.py - COMPLETE UPDATED VERSION
# import io
# import os
# import tempfile
# import csv
# import time
# import re
# import concurrent.futures
# from collections import Counter
# import pandas as pd
# from reportlab.lib.pagesizes import letter
# from reportlab.pdfgen import canvas

# import streamlit as st
# from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
# import langid  # Faster than langdetect
# from gingerit.gingerit import GingerIt  # Grammar correction
# import gtts  # Text-to-speech
# import speech_recognition as sr  # Speech recognition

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
#     # Kannada will use Google Translate as fallback
# }

# # Google Translate fallback function
# def google_translate(text, src, tgt):
#     """Fallback to Google Translate if model not available"""
#     try:
#         from googletrans import Translator
#         translator = Translator()
#         result = translator.translate(text, src=src, dest=tgt)
#         return result.text
#     except:
#         return "Translation service temporarily unavailable"

# # Initialize Grammar tool (GingerIt)
# @st.cache_resource
# def init_grammar_tool():
#     try:
#         return GingerIt()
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
#             max_length=512
#         )
#     except Exception as e:
#         st.error(f"Model loading failed: {str(e)}")
#         return None

# def get_translator_fast(src, tgt):
#     """Fast translator retrieval with Google fallback"""
#     # For Kannada, always use Google Translate
#     if src == "kn" or tgt == "kn":
#         return None  # Will trigger Google fallback
    
#     model_name = MODEL_MAPPINGS.get((src, tgt))
#     if not model_name:
#         return None  # Will trigger Google fallback
    
#     if model_name not in st.session_state.pipelines:
#         pipeline_obj = load_model_fast(model_name)
#         if pipeline_obj:
#             st.session_state.pipelines[model_name] = pipeline_obj
#         else:
#             return None  # Will trigger Google fallback
    
#     return st.session_state.pipelines[model_name]

# # ---------------------------
# # GRAMMAR & QUALITY SCORING FUNCTIONS
# # ---------------------------
# def calculate_grammar_score(text, language='en'):
#     """Calculate grammar accuracy score (0-100) using GingerIt"""
#     if not text.strip() or grammar_tool is None:
#         return 85  # Default score if no text or tool unavailable
    
#     try:
#         result = grammar_tool.parse(text)
#         errors = len(result.get('corrections', []))
#         total_words = len(text.split())
        
#         if total_words == 0:
#             return 100
            
#         error_density = errors / max(total_words, 1)
#         score = max(0, 100 - (error_density * 100))
        
#         return min(100, int(score))
#     except Exception as e:
#         st.error(f"Grammar check error: {str(e)}")
#         return 85  # Fallback score

# def correct_grammar(text):
#     """Correct grammar using GingerIt"""
#     if not text.strip() or grammar_tool is None:
#         return text
    
#     try:
#         result = grammar_tool.parse(text)
#         return result.get('result', text)
#     except:
#         return text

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
#     """Fast single chunk translation with Google fallback"""
#     translator = get_translator_fast(src, tgt)
    
#     if translator is None:
#         # Use Google Translate fallback
#         return google_translate(chunk, src, tgt)
    
#     try:
#         result = translator(chunk, max_length=512)
#         return result[0]['translation_text'] if isinstance(result, list) else str(result)
#     except Exception as e:
#         st.error(f"Translation error: {str(e)}")
#         # Fallback to Google Translate
#         return google_translate(chunk, src, tgt)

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
#     return correct_grammar(text)

# def process_idioms(text, src_lang, tgt_lang):
#     """Handle common idioms"""
#     idiom_mappings = {
#         "en": {
#             "hi": {
#                 "break a leg": "शुभकामनाएं",
#                 "piece of cake": "बहुत आसान",
#                 "costs an arm and a leg": "बहुत महंगा",
#                 "hit the road": "चल पड़ना",
#                 "blessing in disguise": "छिपा हुआ वरदान",
#             },
#             "fr": {
#                 "break a leg": "merde",
#                 "piece of cake": "un jeu d'enfant", 
#                 "costs an arm and a leg": "coûter les yeux de la tête",
#                 "hit the road": "se mettre en route",
#                 "blessing in disguise": "une bénédiction déguisée",
#             },
#             "es": {
#                 "break a leg": "mucha mierda",
#                 "piece of cake": "pan comido",
#                 "costs an arm and a leg": "costar un ojo de la cara",
#                 "hit the road": "ponerse en camino",
#                 "blessing in disguise": "una bendición disfrazada",
#             },
#             "kn": {
#                 "break a leg": "ಶುಭವಾಗಲಿ",
#                 "piece of cake": "ತುಂಬಾ ಸುಲಭ",
#                 "costs an arm and a leg": "ತುಂಬಾ ದುಬಾರಿ",
#                 "hit the road": "ರಸ್ತೆ ಹಿಡಿಯಿರಿ",
#                 "blessing in disguise": "ಮರೆಮಾಡಲಾದ ಆಶೀರ್ವಾದ",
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
# # AUDIO FUNCTIONS
# # ---------------------------
# def transcribe_audio(audio_file):
#     """Transcribe audio to text"""
#     try:
#         recognizer = sr.Recognizer()
        
#         # Save uploaded file to temporary location
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
#             tmp_file.write(audio_file.read())
#             tmp_path = tmp_file.name
        
#         # Transcribe audio
#         with sr.AudioFile(tmp_path) as source:
#             audio_data = recognizer.record(source)
#             text = recognizer.recognize_google(audio_data)
        
#         # Clean up
#         os.unlink(tmp_path)
        
#         return text
#     except Exception as e:
#         st.error(f"Audio transcription failed: {str(e)}")
#         return ""

# def text_to_speech(text, lang_code):
#     """Convert text to speech"""
#     try:
#         tts = gtts.gTTS(text=text, lang=lang_code, slow=False)
        
#         # Save to temporary file
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
#             tts.save(tmp_file.name)
#             return tmp_file.name
#     except Exception as e:
#         st.error(f"Text-to-speech failed: {str(e)}")
#         return None

# # ---------------------------
# # EXPORT FUNCTIONS
# # ---------------------------
# def export_to_csv(history):
#     """Export translation history to CSV"""
#     output = io.StringIO()
#     writer = csv.writer(output)
    
#     # Write header
#     writer.writerow(["Timestamp", "Source Language", "Target Language", "Input Text", "Translated Text", "Time Taken"])
    
#     # Write data
#     for item in history:
#         writer.writerow([
#             item["timestamp"],
#             LANGUAGE_CODES_TO_NAMES.get(item["src_lang"], item["src_lang"]),
#             LANGUAGE_CODES_TO_NAMES.get(item["tgt_lang"], item["tgt_lang"]),
#             item["input"],
#             item["translated"],
#             item["time_taken"]
#         ])
    
#     return output.getvalue()

# def export_to_pdf(history):
#     """Export translation history to PDF"""
#     try:
#         # Create a PDF in memory
#         buffer = io.BytesIO()
#         c = canvas.Canvas(buffer, pagesize=letter)
#         width, height = letter
        
#         # Set initial position
#         y_position = height - 40
#         c.setFont("Helvetica", 10)
        
#         # Add title
#         c.drawString(40, height - 20, "Translation History")
        
#         # Add entries
#         for i, item in enumerate(history):
#             if y_position < 40:
#                 c.showPage()
#                 y_position = height - 40
#                 c.setFont("Helvetica", 10)
            
#             # Format entry
#             lang_info = f"{LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])}"
#             time_info = f"{item['timestamp']} ({item['time_taken']})"
            
#             c.drawString(40, y_position, time_info)
#             c.drawString(200, y_position, lang_info)
            
#             # Shortened text preview
#             input_preview = item['input'][:50] + "..." if len(item['input']) > 50 else item['input']
#             translated_preview = item['translated'][:50] + "..." if len(item['translated']) > 50 else item['translated']
            
#             y_position -= 15
#             c.drawString(40, y_position, f"Input: {input_preview}")
            
#             y_position -= 15
#             c.drawString(40, y_position, f"Translated: {translated_preview}")
            
#             y_position -= 20
            
#             # Add separator
#             if i < len(history) - 1:
#                 c.line(40, y_position, width - 40, y_position)
#                 y_position -= 10
        
#         c.save()
#         buffer.seek(0)
#         return buffer
#     except Exception as e:
#         st.error(f"PDF export failed: {str(e)}")
#         return None

# # ---------------------------
# # SIDEBAR FOR HISTORY
# # ---------------------------
# with st.sidebar:
#     st.header("📋 Translation History")
    
#     if st.session_state.history:
#         for i, item in enumerate(reversed(st.session_state.history)):
#             with st.expander(f"#{len(st.session_state.history)-i}: {LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])} ({item['time_taken']})"):
#                 st.write(f"**Original:** {item['input'][:100]}{'...' if len(item['input']) > 100 else ''}")
#                 st.write(f"**Translated:** {item['translated'][:100]}{'...' if len(item['translated']) > 100 else ''}")
                
#                 if st.button("Load this translation", key=f"load_{i}"):
#                     st.session_state.last_input = item['input']
#                     st.session_state.last_translation = item
#                     st.rerun()
        
#         # Export buttons
#         st.markdown("---")
#         st.subheader("Export History")
        
#         col1, col2 = st.columns(2)
#         with col1:
#             csv_data = export_to_csv(st.session_state.history)
#             st.download_button(
#                 label="📥 Export as CSV",
#                 data=csv_data,
#                 file_name="translation_history.csv",
#                 mime="text/csv"
#             )
        
#         with col2:
#             pdf_data = export_to_pdf(st.session_state.history)
#             if pdf_data:
#                 st.download_button(
#                     label="📥 Export as PDF",
#                     data=pdf_data,
#                     file_name="translation_history.pdf",
#                     mime="application/pdf"
#                 )
#     else:
#         st.info("No translation history yet.")

# # ---------------------------
# # MAIN UI
# # ---------------------------
# st.title("🌐 Smart Translator with Grammar Check")

# # Input section
# col1, col2 = st.columns([3, 1])
# with col1:
#     text = st.text_area("Enter text to translate:", height=120, key="input_text", value=st.session_state.get("last_input", ""))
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
#         elif audio_file:
#             text = transcribe_audio(audio_file)
#             st.session_state.last_input = text
        
#         # Detect language and validate
#         detected_lang = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
        
#         # Warn if detected language doesn't match selected language
#         if src_lang != "Auto-detect" and detected_lang != SUPPORTED_LANGUAGES[src_lang]:
#             st.warning(f"⚠️ The input text appears to be in {LANGUAGE_CODES_TO_NAMES.get(detected_lang, detected_lang)} but you selected {src_lang}. Using detected language: {LANGUAGE_CODES_TO_NAMES.get(detected_lang, detected_lang)}")
        
#         src_code = detected_lang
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
#             st.text_area("", text, height=150, disabled=True, key="original_output")
        
#         with col2:
#             st.subheader("Translated Text")
#             st.text_area("", enhanced, height=150, key="translated_output")
            
#             # Text-to-speech button
#             if enhanced:
#                 audio_path = text_to_speech(enhanced, tgt_code)
#                 if audio_path:
#                     with open(audio_path, "rb") as audio_file:
#                         audio_bytes = audio_file.read()
#                     st.audio(audio_bytes, format="audio/mp3")
#                     # Clean up
#                     os.unlink(audio_path)
        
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
# # GRAMMAR & CONTEXT ENHANCEMENT SECTION
# # ---------------------------
# if st.session_state.get('last_translation'):
#     st.markdown("---")
#     st.subheader("🎯 Advanced Text Enhancement")
    
#     original = st.session_state.last_translation['translated']
#     src_code = st.session_state.last_translation['src_lang']
#     tgt_code = st.session_state.last_translation['tgt_lang']
    
#     # Grammar correction
#     st.write("**Grammar Correction:**")
#     grammar_corrected = correct_grammar(original)
#     if grammar_corrected != original:
#         st.text_area("Grammar Enhanced", grammar_corrected, height=100, key="grammar_enhanced")
#     else:
#         st.info("No grammar corrections suggested.")
    
#     # Idiom processing
#     st.write("**Idiom Processing:**")
#     idiom_processed = process_idioms(original, src_code, tgt_code)
#     if idiom_processed != original:
#         st.text_area("Idiom Enhanced", idiom_processed, height=100, key="idiom_enhanced")
#     else:
#         st.info("No idioms detected or no translations available for detected idioms.")
    
#     # Apply all enhancements
#     enhanced = apply_enhancements(original, src_code, tgt_code, enhancement_options)
    
#     if enhanced != original:
#         st.success("✨ Enhanced Version Available")
#         st.text_area("Fully Enhanced Translation", enhanced, height=120)
        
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
# st.caption("Powered by Hugging Face Transformers • Grammar checking by GingerIt • Quality scoring algorithm")

# # Install instructions for required packages
# with st.expander("Installation Requirements"):
#     st.code("""
# pip install streamlit transformers torch langid gingerit gtts speechrecognition googletrans==4.0.0-rc1 pandas reportlab
# """)



#-----Step4
# app.py - COMPLETE UPDATED VERSION deepseek
import io
import os
import tempfile
import csv
import time
import re
import concurrent.futures
from collections import Counter
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import langid  # Faster than langdetect
import gtts  # Text-to-speech
import speech_recognition as sr  # Speech recognition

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

# Google Translate fallback function
def google_translate(text, src, tgt):
    """Fallback to Google Translate if model not available"""
    try:
        from googletrans import Translator
        translator = Translator()
        result = translator.translate(text, src=src, dest=tgt)
        return result.text
    except:
        return "Translation service temporarily unavailable"

# Session state initialization
if "pipelines" not in st.session_state:
    st.session_state.pipelines = {}
if "history" not in st.session_state:
    st.session_state.history = []
if "last_input" not in st.session_state:
    st.session_state.last_input = ""
if "last_translation" not in st.session_state:
    st.session_state.last_translation = None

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
    except Exception as e:
        st.error(f"Model loading failed: {str(e)}")
        return None

def get_translator_fast(src, tgt):
    """Fast translator retrieval with Google fallback"""
    # For Kannada, always use Google Translate
    if src == "kn" or tgt == "kn":
        return None  # Will trigger Google fallback
    
    model_name = MODEL_MAPPINGS.get((src, tgt))
    if not model_name:
        return None  # Will trigger Google fallback
    
    if model_name not in st.session_state.pipelines:
        pipeline_obj = load_model_fast(model_name)
        if pipeline_obj:
            st.session_state.pipelines[model_name] = pipeline_obj
        else:
            return None  # Will trigger Google fallback
    
    return st.session_state.pipelines[model_name]

# ---------------------------
# QUALITY SCORING FUNCTIONS
# ---------------------------
def calculate_grammar_score(text, language='en'):
    """Calculate grammar accuracy score (0-100) using basic rules"""
    if not text.strip():
        return 85  # Default score if no text
    
    # Basic grammar rules for English
    if language == 'en':
        # Count common errors
        errors = 0
        words = text.split()
        total_words = len(words)
        
        if total_words == 0:
            return 100
            
        # Check for common errors
        # 1. Check for a/an usage
        a_an_errors = len(re.findall(r'\ba\s+[aeiouAEIOU]', text))
        errors += a_an_errors
        
        # 2. Check for subject-verb agreement (basic)
        s_v_errors = len(re.findall(r'\b(he|she|it)\s+(are|am)\b', text)) + \
                     len(re.findall(r'\b(I)\s+(is|are)\b', text)) + \
                     len(re.findall(r'\b(they|we|you)\s+(is|am)\b', text))
        errors += s_v_errors
        
        # 3. Check for double spaces
        double_space_errors = len(re.findall(r'\s{2,}', text))
        errors += double_space_errors
        
        # 4. Check for missing capitalization after periods
        cap_errors = len(re.findall(r'[.!?]\s+[a-z]', text))
        errors += cap_errors
        
        error_density = errors / max(total_words, 1)
        score = max(0, 100 - (error_density * 100))
        
        return min(100, int(score))
    else:
        # For other languages, return a default score
        return 85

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
    lang, _ = langid.classify(text[:100])
    return lang

def translate_chunk_fast(chunk, src, tgt):
    """Fast single chunk translation with Google fallback"""
    translator = get_translator_fast(src, tgt)
    
    if translator is None:
        # Use Google Translate fallback
        return google_translate(chunk, src, tgt)
    
    try:
        result = translator(chunk, max_length=512)
        return result[0]['translation_text'] if isinstance(result, list) else str(result)
    except Exception as e:
        st.error(f"Translation error: {str(e)}")
        # Fallback to Google Translate
        return google_translate(chunk, src, tgt)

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
def process_idioms(text, src_lang, tgt_lang):
    """Handle common idioms"""
    idiom_mappings = {
        "en": {
            "hi": {
                "break a leg": "शुभकामनाएं",
                "piece of cake": "बहुत आसान",
                "costs an arm and a leg": "बहुत महंगा",
                "hit the road": "चल पड़ना",
                "blessing in disguise": "छिपा हुआ वरदान",
            },
            "fr": {
                "break a leg": "merde",
                "piece of cake": "un jeu d'enfant", 
                "costs an arm and a leg": "coûter les yeux de la tête",
                "hit the road": "se mettre en route",
                "blessing in disguise": "une bénédiction déguisée",
            },
            "es": {
                "break a leg": "mucha mierda",
                "piece of cake": "pan comido",
                "costs an arm and a leg": "costar un ojo de la cara",
                "hit the road": "ponerse en camino",
                "blessing in disguise": "una bendición disfrazada",
            },
            "kn": {
                "break a leg": "ಶುಭವಾಗಲಿ",
                "piece of cake": "ತುಂಬಾ ಸುಲಭ",
                "costs an arm and a leg": "ತುಂಬಾ ದುಬಾರಿ",
                "hit the road": "ರಸ್ತೆ ಹಿಡಿಯಿರಿ",
                "blessing in disguise": "ಮರೆಮಾಡಲಾದ ಆಶೀರ್ವಾದ",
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
    
    if "Idiom Processing" in options:
        enhanced_text = process_idioms(enhanced_text, src_lang, tgt_lang)
    
    return enhanced_text

# ---------------------------
# AUDIO FUNCTIONS
# ---------------------------
def transcribe_audio(audio_file):
    """Transcribe audio to text"""
    try:
        recognizer = sr.Recognizer()
        
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(audio_file.read())
            tmp_path = tmp_file.name
        
        # Transcribe audio
        with sr.AudioFile(tmp_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
        
        # Clean up
        os.unlink(tmp_path)
        
        return text
    except Exception as e:
        st.error(f"Audio transcription failed: {str(e)}")
        return ""

def text_to_speech(text, lang_code):
    """Convert text to speech"""
    try:
        tts = gtts.gTTS(text=text, lang=lang_code, slow=False)
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
            tts.save(tmp_file.name)
            return tmp_file.name
    except Exception as e:
        st.error(f"Text-to-speech failed: {str(e)}")
        return None

# ---------------------------
# EXPORT FUNCTIONS
# ---------------------------
def export_to_csv(history):
    """Export translation history to CSV"""
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow(["Timestamp", "Source Language", "Target Language", "Input Text", "Translated Text", "Time Taken"])
    
    # Write data
    for item in history:
        writer.writerow([
            item["timestamp"],
            LANGUAGE_CODES_TO_NAMES.get(item["src_lang"], item["src_lang"]),
            LANGUAGE_CODES_TO_NAMES.get(item["tgt_lang"], item["tgt_lang"]),
            item["input"],
            item["translated"],
            item["time_taken"]
        ])
    
    return output.getvalue()

def export_to_pdf(history):
    """Export translation history to PDF"""
    try:
        # Create a PDF in memory
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter
        
        # Set initial position
        y_position = height - 40
        c.setFont("Helvetica", 10)
        
        # Add title
        c.drawString(40, height - 20, "Translation History")
        
        # Add entries
        for i, item in enumerate(history):
            if y_position < 40:
                c.showPage()
                y_position = height - 40
                c.setFont("Helvetica", 10)
            
            # Format entry
            lang_info = f"{LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])}"
            time_info = f"{item['timestamp']} ({item['time_taken']})"
            
            c.drawString(40, y_position, time_info)
            c.drawString(200, y_position, lang_info)
            
            # Shortened text preview
            input_preview = item['input'][:50] + "..." if len(item['input']) > 50 else item['input']
            translated_preview = item['translated'][:50] + "..." if len(item['translated']) > 50 else item['translated']
            
            y_position -= 15
            c.drawString(40, y_position, f"Input: {input_preview}")
            
            y_position -= 15
            c.drawString(40, y_position, f"Translated: {translated_preview}")
            
            y_position -= 20
            
            # Add separator
            if i < len(history) - 1:
                c.line(40, y_position, width - 40, y_position)
                y_position -= 10
        
        c.save()
        buffer.seek(0)
        return buffer
    except Exception as e:
        st.error(f"PDF export failed: {str(e)}")
        return None

# ---------------------------
# SIDEBAR FOR HISTORY
# ---------------------------
with st.sidebar:
    st.header("📋 Translation History")
    
    if st.session_state.history:
        for i, item in enumerate(reversed(st.session_state.history)):
            with st.expander(f"#{len(st.session_state.history)-i}: {LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])} ({item['time_taken']})"):
                st.write(f"**Original:** {item['input'][:100]}{'...' if len(item['input']) > 100 else ''}")
                st.write(f"**Translated:** {item['translated'][:100]}{'...' if len(item['translated']) > 100 else ''}")
                
                if st.button("Load this translation", key=f"load_{i}"):
                    st.session_state.last_input = item['input']
                    st.session_state.last_translation = item
                    st.rerun()
        
        # Export buttons
        st.markdown("---")
        st.subheader("Export History")
        
        col1, col2 = st.columns(2)
        with col1:
            csv_data = export_to_csv(st.session_state.history)
            st.download_button(
                label="📥 Export as CSV",
                data=csv_data,
                file_name="translation_history.csv",
                mime="text/csv"
            )
        
        with col2:
            pdf_data = export_to_pdf(st.session_state.history)
            if pdf_data:
                st.download_button(
                    label="📥 Export as PDF",
                    data=pdf_data,
                    file_name="translation_history.pdf",
                    mime="application/pdf"
                )
    else:
        st.info("No translation history yet.")

# ---------------------------
# MAIN UI
# ---------------------------
st.title("🌐 Smart Translator with Quality Scoring")

# Input section
col1, col2 = st.columns([3, 1])
with col1:
    text = st.text_area("Enter text to translate:", height=120, key="input_text", value=st.session_state.get("last_input", ""))
with col2:
    audio_file = st.file_uploader("🎵 Audio", type=["wav", "mp3", "m4a"])
    text_file = st.file_uploader("📄 Text File", type=["txt"])

# Language selection
col1, col2 = st.columns(2)
with col1:
    src_lang = st.selectbox("From Language", ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys()))
with col2:
    tgt_lang = st.selectbox("To Language", list(SUPPORTED_LANGUAGES.keys()))

# Enhancement options
enhancement_options = st.multiselect(
    "Enhancement Options:",
    ["Idiom Processing"],
    default=["Idiom Processing"]
)

# Translate button
if st.button("🚀 Translate & Analyze", type="primary"):
    if text or text_file or audio_file:
        start_time = time.time()
        
        # Process file uploads
        if text_file:
            text = text_file.getvalue().decode("utf-8", errors="ignore")
            st.session_state.last_input = text
        elif audio_file:
            text = transcribe_audio(audio_file)
            st.session_state.last_input = text
        
        # Detect language and validate
        detected_lang = detect_language_fast(text) if src_lang == "Auto-detect" else SUPPORTED_LANGUAGES[src_lang]
        
        # Warn if detected language doesn't match selected language
        if src_lang != "Auto-detect" and detected_lang != SUPPORTED_LANGUAGES[src_lang]:
            detected_lang_name = LANGUAGE_CODES_TO_NAMES.get(detected_lang, detected_lang)
            st.warning(f"⚠️ The input text appears to be in {detected_lang_name} but you selected {src_lang}. Using detected language: {detected_lang_name}")
        
        src_code = detected_lang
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
            st.text_area("", text, height=150, disabled=True, key="original_output")
        
        with col2:
            st.subheader("Translated Text")
            st.text_area("", enhanced, height=150, key="translated_output")
            
            # Text-to-speech button
            if enhanced:
                audio_path = text_to_speech(enhanced, tgt_code)
                if audio_path:
                    with open(audio_path, "rb") as audio_file:
                        audio_bytes = audio_file.read()
                    st.audio(audio_bytes, format="audio/mp3")
                    # Clean up
                    os.unlink(audio_path)
        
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
# IDIOM PROCESSING SECTION
# ---------------------------
if st.session_state.get('last_translation'):
    st.markdown("---")
    st.subheader("🎯 Idiom Processing")
    
    original = st.session_state.last_translation['translated']
    src_code = st.session_state.last_translation['src_lang']
    tgt_code = st.session_state.last_translation['tgt_lang']
    
    # Idiom processing
    idiom_processed = process_idioms(original, src_code, tgt_code)
    if idiom_processed != original:
        st.text_area("Idiom Enhanced", idiom_processed, height=100, key="idiom_enhanced")
        
        # Compare quality
        enhanced_quality = analyze_text_quality(idiom_processed, tgt_code)
        
        if enhanced_quality['total_score'] > st.session_state.last_translation['quality']['total_score']:
            st.success(f"✅ Quality improved: +{enhanced_quality['total_score'] - st.session_state.last_translation['quality']['total_score']:.1f} points")
            
            if st.button("🔄 Use Enhanced Version"):
                st.session_state.history[-1]['translated'] = idiom_processed
                st.session_state.history[-1]['quality'] = enhanced_quality
                st.session_state.last_translation = st.session_state.history[-1]
                st.rerun()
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
st.caption("Powered by Hugging Face Transformers • Google Translate • Quality scoring algorithm")

# Install instructions for required packages
with st.expander("Installation Requirements"):
    st.code("""
pip install streamlit transformers torch langid gtts speechrecognition googletrans==4.0.0-rc1 pandas reportlab
""")









#gpt - need to update
# # ---------------------------
# # IMPORTS
# # ---------------------------
# import io
# import os
# import tempfile
# import csv
# import time
# import re
# import concurrent.futures
# from collections import Counter
# import pandas as pd
# from datetime import datetime
# from reportlab.lib.pagesizes import letter
# from reportlab.pdfgen import canvas

# import streamlit as st

# # ---------------------------
# # STREAMLIT PAGE CONFIG
# # ---------------------------
# st.set_page_config(
#     page_title="Smart Translator with Grammar Check",
#     layout="wide"
# )

# # ---------------------------
# # OTHER IMPORTS AFTER PAGE CONFIG
# # ---------------------------
# from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
# import langid  # Fast language detection
# import gtts  # Text-to-speech
# import speech_recognition as sr  # Speech recognition

# # Try to import GingerIt
# GINGER_AVAILABLE = False
# warning_message = None
# try:
#     from gingerit import GingerIt
#     GINGER_AVAILABLE = True
# except ImportError:
#     try:
#         from gingerit.gingerit import GingerIt
#         GINGER_AVAILABLE = True
#     except ImportError:
#         warning_message = "GingerIt not available for grammar checking"

# # Show warning after page config
# if warning_message:
#     st.warning(warning_message)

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
# # SESSION STATE INIT
# # ---------------------------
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
# # GRAMMAR TOOL
# # ---------------------------
# @st.cache_resource
# def init_grammar_tool():
#     if not GINGER_AVAILABLE:
#         return None
#     try:
#         return GingerIt()
#     except:
#         return None

# grammar_tool = init_grammar_tool()

# # ---------------------------
# # HELPER FUNCTIONS
# # ---------------------------
# def google_translate(text, src, tgt):
#     """Fallback to Google Translate"""
#     try:
#         from googletrans import Translator
#         translator = Translator()
#         result = translator.translate(text, src=src, dest=tgt)
#         return result.text
#     except:
#         return "Translation service temporarily unavailable"

# @st.cache_resource
# def load_model_fast(model_name):
#     """Fast model loading with Hugging Face pipeline"""
#     try:
#         tokenizer = AutoTokenizer.from_pretrained(model_name)
#         model = AutoModelForSeq2SeqLM.from_pretrained(
#             model_name,
#             torch_dtype='auto',
#             low_cpu_mem_usage=True
#         )
#         return pipeline("translation", model=model, tokenizer=tokenizer, device_map="auto", max_length=512)
#     except Exception as e:
#         st.error(f"Model loading failed: {str(e)}")
#         return None

# def get_translator_fast(src, tgt):
#     """Retrieve translator pipeline with Google fallback"""
#     if src == "kn" or tgt == "kn":
#         return None  # Always use Google for Kannada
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

# def detect_language_fast(text):
#     if not text.strip():
#         return "en"
#     lang, _ = langid.classify(text[:100])
#     return lang

# def translate_chunk_fast(chunk, src, tgt):
#     translator = get_translator_fast(src, tgt)
#     if translator is None:
#         return google_translate(chunk, src, tgt)
#     try:
#         result = translator(chunk, max_length=512)
#         return result[0]['translation_text'] if isinstance(result, list) else str(result)
#     except:
#         return google_translate(chunk, src, tgt)

# def parallel_translate(text, src, tgt, chunk_size=150):
#     sentences = re.split(r'(?<=[.!?])\s+', text)
#     chunks, current_chunk = [], []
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

# def correct_grammar(text):
#     if not text.strip() or not GINGER_AVAILABLE:
#         return text
#     try:
#         result = grammar_tool.parse(text)
#         return result.get('result', text)
#     except:
#         return text

# def calculate_grammar_score(text, language='en'):
#     if not text.strip():
#         return 85
#     if language == 'en':
#         errors = 0
#         words = text.split()
#         total_words = len(words)
#         if total_words == 0:
#             return 100
#         errors += len(re.findall(r'\ba\s+[aeiouAEIOU]', text))
#         errors += len(re.findall(r'\b(he|she|it)\s+(are|am)\b', text))
#         errors += len(re.findall(r'\b(I)\s+(is|are)\b', text))
#         errors += len(re.findall(r'\b(they|we|you)\s+(is|am)\b', text))
#         errors += len(re.findall(r'\s{2,}', text))
#         errors += len(re.findall(r'[.!?]\s+[a-z]', text))
#         score = max(0, 100 - (errors / max(total_words, 1) * 100))
#         return min(100, int(score))
#     return 85

# def calculate_fluency_score(text):
#     if not text.strip():
#         return 80
#     sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
#     if not sentences:
#         return 80
#     avg_length = sum(len(s.split()) for s in sentences) / len(sentences)
#     length_score = 100 if 15 <= avg_length <= 25 else max(0, 100 - abs(avg_length - 20) * 3)
#     words = text.lower().split()
#     word_counts = Counter(words)
#     most_common_count = word_counts.most_common(1)[0][1] if word_counts else 0
#     repetition_penalty = min(30, (most_common_count - 2) * 10) if most_common_count > 2 else 0
#     final_score = (length_score * 0.6 + 80 * 0.4) - repetition_penalty
#     return max(0, min(100, int(final_score)))

# def calculate_vocabulary_score(text):
#     if not text.strip():
#         return 75
#     words = text.lower().split()
#     total_words = len(words)
#     if total_words == 0:
#         return 75
#     unique_words = len(set(words))
#     diversity_ratio = unique_words / total_words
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
# # AUDIO FUNCTIONS
# # ---------------------------
# def transcribe_audio(audio_file):
#     try:
#         recognizer = sr.Recognizer()
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
#             tmp_file.write(audio_file.read())
#             tmp_path = tmp_file.name
#         with sr.AudioFile(tmp_path) as source:
#             audio_data = recognizer.record(source)
#             text = recognizer.recognize_google(audio_data)
#         os.unlink(tmp_path)
#         return text
#     except Exception as e:
#         st.error(f"Audio transcription failed: {str(e)}")
#         return ""

# def text_to_speech(text, lang_code):
#     try:
#         tts = gtts.gTTS(text=text, lang=lang_code, slow=False)
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
#             tts.save(tmp_file.name)
#             return tmp_file.name
#     except Exception as e:
#         st.error(f"Text-to-speech failed: {str(e)}")
#         return None

# # ---------------------------
# # EXPORT FUNCTIONS
# # ---------------------------
# def export_to_csv(history):
#     output = io.StringIO()
#     writer = csv.writer(output)
#     writer.writerow(["Timestamp", "Source Language", "Target Language", "Input Text", "Translated Text", "Time Taken"])
#     for item in history:
#         writer.writerow([item["timestamp"], LANGUAGE_CODES_TO_NAMES.get(item["src_lang"], item["src_lang"]),
#                          LANGUAGE_CODES_TO_NAMES.get(item["tgt_lang"], item["tgt_lang"]), item["input"],
#                          item["translated"], item["time_taken"]])
#     return output.getvalue()

# def export_to_pdf(history):
#     try:
#         buffer = io.BytesIO()
#         c = canvas.Canvas(buffer, pagesize=letter)
#         width, height = letter
#         y_position = height - 40
#         c.setFont("Helvetica", 10)
#         c.drawString(40, height - 20, "Translation History")
#         for i, item in enumerate(history):
#             if y_position < 40:
#                 c.showPage()
#                 y_position = height - 40
#                 c.setFont("Helvetica", 10)
#             lang_info = f"{LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])}"
#             time_info = f"{item['timestamp']} ({item['time_taken']})"
#             c.drawString(40, y_position, time_info)
#             c.drawString(200, y_position, lang_info)
#             input_preview = item['input'][:50] + "..." if len(item['input']) > 50 else item['input']
#             translated_preview = item['translated'][:50] + "..." if len(item['translated']) > 50 else item['translated']
#             y_position -= 15
#             c.drawString(40, y_position, f"Input: {input_preview}")
#             y_position -= 15
#             c.drawString(40, y_position, f"Translated: {translated_preview}")
#             y_position -= 20
#             if i < len(history) - 1:
#                 c.line(40, y_position, width - 40, y_position)
#                 y_position -= 10
#         c.save()
#         buffer.seek(0)
#         return buffer
#     except Exception as e:
#         st.error(f"PDF export failed: {str(e)}")
#         return None

# # ---------------------------
# # STREAMLIT UI
# # ---------------------------
# st.title("🌐 Smart Translator with Grammar & Quality Analysis")

# with st.sidebar:
#     st.header("History & Export")
#     if st.session_state.history:
#         for item in reversed(st.session_state.history[-5:]):
#             st.markdown(f"{item['timestamp']} | {LANGUAGE_CODES_TO_NAMES.get(item['src_lang'], item['src_lang'])} → {LANGUAGE_CODES_TO_NAMES.get(item['tgt_lang'], item['tgt_lang'])}")
#             st.markdown(f"**Input:** {item['input'][:50]}{'...' if len(item['input'])>50 else ''}")
#             st.markdown(f"**Translated:** {item['translated'][:50]}{'...' if len(item['translated'])>50 else ''}")
#             st.markdown("---")
#         csv_data = export_to_csv(st.session_state.history)
#         st.download_button("📥 Export CSV", csv_data, "translation_history.csv")
#         pdf_buffer = export_to_pdf(st.session_state.history)
#         if pdf_buffer:
#             st.download_button("📥 Export PDF", pdf_buffer, "translation_history.pdf")

# # ---------------------------
# # INPUT SECTION
# # ---------------------------
# col1, col2 = st.columns([2,1])
# with col1:
#     input_text = st.text_area("Enter text to translate:", height=150)
# with col2:
#     src_lang = st.selectbox("Source Language:", list(SUPPORTED_LANGUAGES.keys()), index=0)
#     tgt_lang = st.selectbox("Target Language:", list(SUPPORTED_LANGUAGES.keys()), index=1)

# enhance_grammar = st.checkbox("✅ Enhance Grammar", value=True)
# analyze_quality = st.checkbox("📊 Analyze Text Quality", value=True)
# audio_translate = st.checkbox("🔊 Convert to Audio", value=False)

# # ---------------------------
# # TRANSLATE BUTTON
# # ---------------------------
# if st.button("Translate"):
#     start_time = time.time()
#     src_code = SUPPORTED_LANGUAGES[src_lang]
#     tgt_code = SUPPORTED_LANGUAGES[tgt_lang]

#     translated_text = parallel_translate(input_text, src_code, tgt_code)

#     if enhance_grammar:
#         translated_text = correct_grammar(translated_text)

#     end_time = time.time()
#     elapsed_time = round(end_time - start_time, 2)

#     st.session_state.history.append({
#         "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#         "src_lang": src_code,
#         "tgt_lang": tgt_code,
#         "input": input_text,
#         "translated": translated_text,
#         "time_taken": f"{elapsed_time} sec"
#     })

#     st.subheader("📝 Translated Text")
#     st.write(translated_text)

#     if analyze_quality:
#         quality = analyze_text_quality(translated_text, tgt_code)
#         st.subheader("📊 Quality Analysis")
#         st.markdown(f"**Grammar Score:** {quality['grammar_score']} / 100")
#         st.markdown(f"**Fluency Score:** {quality['fluency_score']} / 100")
#         st.markdown(f"**Vocabulary Score:** {quality['vocab_score']} / 100")
#         st.markdown(f"**Overall Assessment:** {quality['overall_assessment']} {quality['assessment_emoji']}")
#         st.markdown(f"**Total Score:** {quality['total_score']:.2f}")

#     if audio_translate:
#         audio_file = text_to_speech(translated_text, tgt_code)
#         if audio_file:
#             st.audio(audio_file, format="audio/mp3")
