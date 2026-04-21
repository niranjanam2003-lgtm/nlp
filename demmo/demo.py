# app.py
import streamlit as st

st.set_page_config(page_title="English ↔ Kannada Translator", layout="centered")
st.title("🌐 English ↔ Kannada Translator")

# Try loading Hugging Face model
use_transformers = True
try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import torch

    model_name = "ai4bharat/IndicTrans3-en-indic-1B"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)

    def translate_hf(text, src="en", tgt="kn"):
        inputs = tokenizer(f"<2{tgt}> {text}", return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=200)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

except Exception as e:
    use_transformers = False
    from googletrans import Translator
    translator = Translator()

# UI
text = st.text_area("Enter text:")

lang_option = st.selectbox("Translation direction:", ["English → Kannada", "Kannada → English"])

if st.button("Translate"):
    if not text.strip():
        st.warning("⚠️ Please enter text to translate.")
    else:
        with st.spinner("Translating..."):
            if use_transformers:
                if lang_option == "English → Kannada":
                    kannada_text = translate_hf(text, src="en", tgt="kn")
                else:
                    kannada_text = translate_hf(text, src="kn", tgt="en")
                st.info("✅ Used Hugging Face IndicTrans3 model")
            else:
                if lang_option == "English → Kannada":
                    result = translator.translate(text, src="en", dest="kn")
                else:
                    result = translator.translate(text, src="kn", dest="en")
                kannada_text = result.text
                st.info("✅ Used Google Translate fallback")

        st.success("Translation complete!")
        st.text_area("Translated Text:", kannada_text, height=150)
