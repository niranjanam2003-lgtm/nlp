# 🌐 NLP Machine Translation System

Welcome to the NLP Machine Translation System! This application allows you to translate text and transcribe/translate audio files between multiple languages using state-of-the-art Hugging Face Transformer models and Google Speech Recognition APIs.

## Prerequisites

The project comes with a pre-configured Python virtual environment (`.venv`) which contains all the necessary dependencies (Streamlit, Transformers, PyDub, gTTS, etc.).

## How to Run the Application

Follow these steps to start the Streamlit web server:

**Step 1. Open your Terminal or Command Prompt**
Navigate to the project folder (`c:\Users\varun\OneDrive\Desktop\demmo`).

**Step 2. Activate the Virtual Environment**
Depending on your terminal, run the appropriate activation command:

- **Command Prompt (cmd):**
  ```cmd
  .\.venv\Scripts\activate.bat
  ```

- **PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```

Once activated, you should see `(.venv)` at the beginning of your terminal prompt.

**Step 3. Run the Streamlit App**
Start the web interface by running:
```bash
streamlit run app.py
```
*(Alternatively, you can start it directly without manually activating the environment by simply typing: `.\.venv\Scripts\python.exe -m streamlit run app.py`)*

**Step 4. Open Application in your Browser**
Your terminal will output two URLs (typically `Local URL: http://localhost:8501`). Your default browser should automatically open this link. If it doesn't, simply Ctrl+Click the link or copy and paste it into Chrome/Edge/Firefox.

## Features Included
1. **Text-to-Text Translation**: Leverages `t5-small` and `Helsinki-NLP` models for fast and accurate manual text translation.
2. **Audio-to-Text Transcription**: Upload `.mp3`, `.wav`, or `.m4a` files; the app converts and transcodes them natively behind the scenes using internal `ffmpeg` dependencies to transcribe using the highly accurate Google Speech API.
3. **Language Auto-Detect**: Automatically figures out the language of your input text using `langdetect`.
4. **Text-to-Speech (TTS)**: Translates your input and provides an interactive audio player built natively into the UI to read the translation out loud with the correct native accent using `gTTS`.

## Troubleshooting
- **Missing FFMPEG Error**: This environment is pre-patched using `static-ffmpeg`. The binaries download automatically on the first execution so you don't need to manually configure your system's PATH variables!
- **Permission Errors in PowerShell**: If PowerShell forbids the execution of `Activate.ps1`, you can fix it by running: `Set-ExecutionPolicy Unrestricted -Scope CurrentUser` before activating.
