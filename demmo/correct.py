from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import random
import os

# Context-based idioms dictionary
idioms_dict = {
    "study": ["burning the midnight oil", "hit the books", "learn the ropes"],
    "work": ["back to the drawing board", "the ball is in your court", "think outside the box"],
    "sports": ["throw in the towel", "hit the nail on the head", "step up to the plate"],
    "life": ["every cloud has a silver lining", "once in a blue moon", "a blessing in disguise"],
    "default": ["break the ice", "bite the bullet", "the best of both worlds"]
}

def correct_grammar(pipe, sentence):
    """Correct grammar using model"""
    result = pipe(sentence, max_length=128, clean_up_tokenization_spaces=True)
    return result[0]['generated_text']

def choose_idioms(sentence):
    """Choose multiple idioms based on context keywords"""
    s = sentence.lower()
    selected = []

    # Check each category
    if any(word in s for word in ["study", "school", "exam", "learn", "college"]):
        selected.append(random.choice(idioms_dict["study"]))
    if any(word in s for word in ["work", "office", "job", "career", "boss"]):
        selected.append(random.choice(idioms_dict["work"]))
    if any(word in s for word in ["game", "play", "team", "match", "sport"]):
        selected.append(random.choice(idioms_dict["sports"]))
    if any(word in s for word in ["life", "day", "happy", "sad", "problem"]):
        selected.append(random.choice(idioms_dict["life"]))
    
    if not selected:
        selected.append(random.choice(idioms_dict["default"]))

    return selected

def process_sentence(pipe, user_input):
    corrected = correct_grammar(pipe, user_input)
    
    # Idioms based on original input
    idioms_input = choose_idioms(user_input)
    
    # Idioms based on corrected sentence
    idioms_corrected = choose_idioms(corrected)
    
    return {
        "user_input": user_input,
        "corrected_sentence": corrected,
        "idioms_input": idioms_input,
        "idioms_corrected": idioms_corrected
    }

if __name__ == "__main__":
    # Auto-detect GPU if available
    device = 0 if torch.cuda.is_available() else -1  

    # Define model name and local path
    model_name = "prithivida/grammar_error_correcter_v1"
    local_path = os.path.join(os.getcwd(), "models", "grammar_corrector")

    # Load model (use local cache if available)
    if os.path.exists(local_path):
        print(f"🔹 Loading model from local path: {local_path}")
        model = AutoModelForSeq2SeqLM.from_pretrained(local_path)
        tokenizer = AutoTokenizer.from_pretrained(local_path)
    else:
        print("⬇️ Downloading model from Hugging Face (first time only)...")
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, cache_dir=local_path)
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=local_path)
        print(f"✅ Model downloaded & cached at {local_path}")

    # Create pipeline
    grammar_corrector = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=device
    )

    print("💡 Type a sentence and I’ll correct it with idioms. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("👋 Goodbye!")
            break
        
        result = process_sentence(grammar_corrector, user_input)
        print("\n--- Output ---")
        print(f"User Input: {result['user_input']}")
        print(f"Corrected Sentence: {result['corrected_sentence']}")
        print(f"Idioms (from input): {', '.join(result['idioms_input'])}")
        print(f"Idioms (from corrected sentence): {', '.join(result['idioms_corrected'])}\n")
