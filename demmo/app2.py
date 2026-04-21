import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from langdetect import detect, DetectorFactory


# Ensure consistent language detection results
DetectorFactory.seed = 0

# ===============================
# Load models with caching
# ===============================
@st.cache_resource
def load_translation_model(model_name="t5-small"):
    """
    Load translation model with caching
    Options: "t5-small", "Helsinki-NLP/opus-mt-en-hi", "facebook/mbart-large-50-many-to-many-mmt"
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    translator = pipeline("translation", model=model, tokenizer=tokenizer)
    return translator


# ===============================
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Kannada": "kn"
}

MODEL_MAPPINGS = {
    ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
    ("en", "kn"): "Helsinki-NLP/opus-mt-en-dra",
    ("kn", "en"): "Helsinki-NLP/opus-mt-dra-en",
    # Add more language pairs as needed
}

# ===============================
# Helper functions
# ===============================
def detect_language(text):
    """Detect language of input text using langdetect"""
    try:
        return detect(text)
    except:
        return "en"  # default to English if detection fails

def translate_text(text, source_lang, target_lang, model_name="t5-small"):
    """
    Translate text from source_lang to target_lang
    Handles language pairs with specific models or falls back to T5
    """
    # Check for specific model mapping
    model_key = (source_lang, target_lang)
    if model_key in MODEL_MAPPINGS:
        model_name = MODEL_MAPPINGS[model_key]
    
    translator = load_translation_model(model_name)
    
    # For T5 models, prepend task prefix
    if "t5" in model_name.lower():
        text = f"translate {source_lang} to {target_lang}: {text}"
    elif model_name == "Helsinki-NLP/opus-mt-en-dra" and target_lang == "kn":
        text = f">>kan<< {text}"
    
    translated = translator(text, max_length=400)
    return translated[0]['translation_text']

# ===============================
# Main App
# ===============================
def main():
    st.title("🌐 NLP Machine Translation System")
    st.markdown("""
    Translate text between multiple languages using advanced NLP models  
    (T5, MarianMT, mBART) powered by Hugging Face Transformers.
    """)

    # File upload for translation
    uploaded_file = st.file_uploader("Upload a text file to translate", type=["txt"])
    file_text = ""
    if uploaded_file is not None:
        file_text = uploaded_file.read().decode("utf-8")

    # Input text
    st.header("Input Text")
    input_text = st.text_area("Enter text to translate:", file_text, height=150)

    # Language selection
    col1, col2, col3 = st.columns(3)
    with col1:
        source_option = st.radio(
            "Source language:",
            ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys())
        )
    with col2:
        target_lang = st.selectbox(
            "Target language:",
            list(SUPPORTED_LANGUAGES.keys()),
            index=1  # Default Hindi
        )
    with col3:
        swap = st.button("🔄 Swap Languages")
        if swap and source_option != "Auto-detect":
            source_option, target_lang = target_lang, source_option

    # Translation button
    if st.button("Translate"):
        if not input_text.strip():
            st.warning("Please enter some text to translate")
            return

        # Detect language if auto is selected
        if source_option == "Auto-detect":
            detected_lang = detect_language(input_text)
            st.info(f"Detected language: {detected_lang}")
            source_lang = detected_lang
        else:
            source_lang = SUPPORTED_LANGUAGES[source_option]

        target_lang_code = SUPPORTED_LANGUAGES[target_lang]

        if source_lang == target_lang_code:
            st.warning("Source and target languages are the same!")
            return

        try:
            with st.spinner("Translating..."):
                translated_text = translate_text(
                    input_text,
                    source_lang,
                    target_lang_code
                )

            st.header("Translation Result")
            st.text_area("Translated text:", translated_text, height=150)

            # Download option
            st.download_button(
                label="Download Translation",
                data=translated_text,
                file_name="translation.txt",
                mime="text/plain"
            )

            # Metrics
            st.subheader("Translation Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Characters", len(translated_text))
            col2.metric("Words", len(translated_text.split()))
            col3.metric("Language Pair", f"{source_lang} → {target_lang_code}")

        except Exception as e:
            st.error(f"Translation failed: {str(e)}")

    # Info section
    st.markdown("---")
    st.subheader("About this System")
    st.markdown("""
    **Technologies Used**:
    - Transformer models (T5, MarianMT, mBART)
    - Hugging Face Transformers
    - langdetect for language detection
    - Streamlit for UI
    
    **Features**:
    - Multi-language translation
    - Automatic language detection
    - File upload support
    - Swap source/target languages
    - Download translated text
    """)

if __name__ == "__main__":
    main()
#2main
