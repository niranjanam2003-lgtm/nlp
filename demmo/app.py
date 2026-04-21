import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from langdetect import detect, DetectorFactory

import speech_recognition as sr
import os
import tempfile
import static_ffmpeg
static_ffmpeg.add_paths()
from pydub import AudioSegment

# Set seed for langdetect to get consistent results
DetectorFactory.seed = 0

# Load models with caching
@st.cache_resource
def load_translation_model(model_name="t5-small"):
    """
    Load translation model with caching
    Options: "t5-small", "Helsinki-NLP/opus-mt-en-hi", "facebook/mbart-large-50-many-to-many-mmt"
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return model, tokenizer



def transcribe_audio(uploaded_file):
    """
    Transcribe uploaded audio file using SpeechRecognition.
    Supports various formats by converting to WAV if necessary.
    """
    recognizer = sr.Recognizer()
    
    try:
        # Streamlit re-runs the script on user interaction. We MUST reset the file pointer
        # to the beginning of the file, otherwise subsequent reads will return empty bytes!
        uploaded_file.seek(0)
        
        # Create a temporary file to store the uploaded audio
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        # Convert to WAV if not already (SpeechRecognition works best with WAV)
        if not tmp_path.lower().endswith(".wav"):
            audio = AudioSegment.from_file(tmp_path)
            wav_path = tmp_path + ".wav"
            audio.export(wav_path, format="wav")
            os.unlink(tmp_path)
            tmp_path = wav_path
            
        with sr.AudioFile(tmp_path) as source:
            audio_data = recognizer.record(source)
            # Using Google Web Speech API for better accuracy
            text = recognizer.recognize_google(audio_data)
            
        # Cleanup
        os.unlink(tmp_path)
        return text, None
    except sr.UnknownValueError:
        return None, "Speech was unintelligible"
    except sr.RequestError as e:
        return None, f"Could not request results from service; {e}"
    except Exception as e:
        return None, f"Error processing audio: {str(e)}"

# Supported languages and their model mappings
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
    # Check if we have a specific model for this language pair
    model_key = (source_lang, target_lang)
    if model_key in MODEL_MAPPINGS:
        model_name = MODEL_MAPPINGS[model_key]
    
    model, tokenizer = load_translation_model(model_name)
    
    # For T5, we need to specify the task prefix
    if "t5" in model_name.lower():
        task_prefix = f"translate {source_lang} to {target_lang}: "
        text = task_prefix + text
    elif model_name == "Helsinki-NLP/opus-mt-en-dra" and target_lang == "kn":
        text = f">>kan<< {text}"
    
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    outputs = model.generate(**inputs, max_length=400)
    translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return translated_text

def main():
    st.set_page_config(page_title="NLP MT System", layout="wide")
    st.title("🌐 NLP Machine Translation System")
    st.markdown("""
    This system translates text and **audio** between languages using advanced NLP techniques 
    and transformer models.
    """)
    
    # Input selection (Text vs Audio)
    input_type = st.radio("Choose Input Type:", ["Text", "Upload Audio", "Record Audio"])
    
    input_text = ""
    
    if input_type == "Text":
        st.header("Input Text")
        input_text = st.text_area("Enter text to translate:", height=150)
    elif input_type == "Upload Audio":
        st.header("Upload Audio")
        audio_file = st.file_uploader("Choose an audio file (wav, mp3, m4a):", type=["wav", "mp3", "m4a"])
        if audio_file is not None:
            with st.spinner("Transcribing audio..."):
                transcribed_text, error = transcribe_audio(audio_file)
                if error:
                    st.error(error)
                    input_text = ""
                else:
                    st.success("Transcription complete!")
                    input_text = st.text_area("Transcribed Text (you can edit):", transcribed_text, height=150)
    elif input_type == "Record Audio":
        st.header("Record Audio")
        from streamlit_mic_recorder import mic_recorder
        
        st.write("Click 'Record Audio' and speak into your microphone. Click 'Stop Recording' when finished.")
        audio_data = mic_recorder(
            start_prompt="🎙️ Record Audio",
            stop_prompt="⏹️ Stop Recording",
            format="wav",
            key="mic_recorder"
        )
        
        if audio_data is not None:
            with st.spinner("Transcribing audio..."):
                import io
                # Mock a file-like object with a name attribute (expected by transcribe_audio)
                audio_bytes_io = io.BytesIO(audio_data["bytes"])
                audio_bytes_io.name = "recording.wav"
                
                transcribed_text, error = transcribe_audio(audio_bytes_io)
                if error:
                    st.error(error)
                    input_text = ""
                else:
                    st.success("Transcription complete!")
                    input_text = st.text_area("Transcribed Text (you can edit):", transcribed_text, height=150)
    
    # Language selection
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        source_option = st.radio(
            "Source language:",
            ["Auto-detect"] + list(SUPPORTED_LANGUAGES.keys())
        )
    with col2:
        target_lang = st.selectbox(
            "Target language:",
            list(SUPPORTED_LANGUAGES.keys()),
            index=1  # Default to Hindi
        )
    
    if st.button("Translate", type="primary"):
        if not input_text.strip():
            st.warning("Please provide some text or audio to translate")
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
            
            # Generate and display text-to-speech audio
            try:
                from gtts import gTTS
                import io
                with st.spinner("Generating speech audio..."):
                    # gTTS requires the language code (e.g., 'en', 'fr', 'hi')
                    tts = gTTS(text=translated_text, lang=target_lang_code)
                    audio_fp = io.BytesIO()
                    tts.write_to_fp(audio_fp)
                    audio_fp.seek(0)
                    st.audio(audio_fp, format='audio/mp3')
            except Exception as e:
                st.warning(f"Could not generate speech audio automatically: {e}")
            
            # Show some metrics
            st.subheader("Translation Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Characters", len(translated_text))
            col2.metric("Words", len(translated_text.split()))
            col3.metric("Language Pair", f"{source_lang} → {target_lang_code}")
            
        except Exception as e:
            st.error(f"Translation failed: {str(e)}")
    
    # Add information about the system
    st.markdown("---")
    st.subheader("About this System")
    st.markdown("""
    This machine translation system uses:
    - **Audio-to-Text**: Powered by Google Web Speech API for high accuracy.
    - **Transformer models** (T5, MarianMT) for high-quality translations.
    - **langdetect** for language detection.
    - **Streamlit** for a premium user interface.
    """)

if __name__ == "__main__":
    main()