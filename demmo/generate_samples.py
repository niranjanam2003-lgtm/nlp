import os
from gtts import gTTS

def generate():
    print("Generating audio files...")
    text = "Hello, this is a test audio file for the machine translation system."
    tts = gTTS(text=text, lang='en')
    
    # Save as MP3
    tts.save("sample_audio.mp3")
    print("Created sample_audio.mp3")
    
if __name__ == "__main__":
    generate()
