import app
import io

class MockUploadedFile:
    def __init__(self, filepath):
        self.filepath = filepath
        self.name = filepath
    
    def read(self):
        with open(self.filepath, "rb") as f:
            return f.read()

def test():
    print("Testing audio transcription with sample_audio.mp3...")
    mock_file = MockUploadedFile("sample_audio.mp3")
    
    # transcribe_audio expects object with .name and .read()
    text, err = app.transcribe_audio(mock_file)
    
    if err:
        print(f"FAILED: {err}")
    else:
        print(f"SUCCESS! Transcribed text: {text}")

if __name__ == "__main__":
    test()
