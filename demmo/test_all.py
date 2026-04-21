import app
import io

class MockUploadedFile:
    def __init__(self, filepath):
        self.filepath = filepath
        self.name = filepath
    
    def read(self):
        with open(self.filepath, "rb") as f:
            return f.read()

def test_all():
    print("=== Testing All App Features ===\n")
    
    # 1. Test Language Detection
    print("1. Testing Language Auto-Detect...")
    try:
        lang = app.detect_language("Bonjour tout le monde")
        print(f"   [SUCCESS] Detected language: {lang}")
    except Exception as e:
        print(f"   [FAILED] Detection error: {e}")
        
    # 2. Test Text Translation (T5-small model for unspecified combinations)
    print("\n2. Testing Text Translation (T5-small: English -> French)...")
    try:
        translated_t5 = app.translate_text("How are you doing today?", "en", "fr")
        print(f"   [SUCCESS] Translated text: {translated_t5}")
    except Exception as e:
        print(f"   [FAILED] T5 Translation error: {e}")

    # 3. Test Text Translation (Helsinki-NLP model for en->hi)
    print("\n3. Testing Text Translation (Helsinki-NLP: English -> Hindi)...")
    try:
        translated_helsinki = app.translate_text("The weather is very nice.", "en", "hi")
        print(f"   [SUCCESS] Translated text: {translated_helsinki}")
    except Exception as e:
        print(f"   [FAILED] Helsinki Translation error: {e}")

    # 4. Test Audio Transcription
    print("\n4. Testing Audio Transcription (Google Speech API)...")
    try:
        mock_file = MockUploadedFile("sample_audio.mp3")
        text, err = app.transcribe_audio(mock_file)
        if err:
            print(f"   [FAILED] Transcription error: {err}")
        else:
            print(f"   [SUCCESS] Transcribed text: {text}")
    except Exception as e:
        print(f"   [FAILED] Audio processing crashed: {e}")

if __name__ == "__main__":
    test_all()
