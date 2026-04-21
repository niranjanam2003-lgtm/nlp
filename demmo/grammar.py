from transformers import pipeline
import random

# Context-based idioms dictionary
idioms_dict = {
    "study": [
        "burning the midnight oil",
        "hit the books",
        "learn the ropes"
    ],
    "work": [
        "back to the drawing board",
        "the ball is in your court",
        "think outside the box"
    ],
    "sports": [
        "throw in the towel",
        "hit the nail on the head",
        "step up to the plate"
    ],
    "life": [
        "every cloud has a silver lining",
        "once in a blue moon",
        "a blessing in disguise"
    ],
    "default": [
        "break the ice",
        "bite the bullet",
        "the best of both worlds"
    ]
}

def correct_grammar(pipe, sentence):
    """Correct grammar using T5 model"""
    result = pipe("fix: " + sentence, max_length=128, clean_up_tokenization_spaces=True)
    return result[0]['generated_text']

def choose_idiom(sentence):
    """Choose idiom based on context keywords"""
    s = sentence.lower()
    if any(word in s for word in ["study", "school", "exam", "learn", "college"]):
        idiom = random.choice(idioms_dict["study"])
    elif any(word in s for word in ["work", "office", "job", "career", "boss"]):
        idiom = random.choice(idioms_dict["work"])
    elif any(word in s for word in ["game", "play", "team", "match", "sport"]):
        idiom = random.choice(idioms_dict["sports"])
    elif any(word in s for word in ["life", "day", "happy", "sad", "problem"]):
        idiom = random.choice(idioms_dict["life"])
    else:
        idiom = random.choice(idioms_dict["default"])
    return idiom

def process_sentence(pipe, user_input):
    corrected = correct_grammar(pipe, user_input)
    idiom = choose_idiom(user_input)
    return f"{corrected}. As they say, {idiom}."

if __name__ == "__main__":
    # Load grammar correction model (force PyTorch)
    grammar_corrector = pipeline(
        "text2text-generation",
        model="vennify/t5-base-grammar-correction",
        from_pt=True
    )

    print("💡 Type a sentence and I’ll correct it with an idiom. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("👋 Goodbye!")
            break
        print("Bot:", process_sentence(grammar_corrector, user_input))



# from transformers import pipeline
# import random

# # Load a T5 model for grammar correction
# grammar_corrector = pipeline("text2text-generation", model="vennify/t5-base-grammar-correction")

# # Idioms list
# idioms = [
#     "a blessing in disguise",
#     "the ball is in your court",
#     "burning the midnight oil",
#     "hit the nail on the head",
#     "every cloud has a silver lining",
#     "once in a blue moon",
#     "when pigs fly",
#     "the best of both worlds",
#     "bite the bullet",
#     "break the ice"
# ]

# def correct_grammar(sentence):
#     """Correct grammar using T5 model"""
#     result = grammar_corrector("fix: " + sentence, max_length=128, clean_up_tokenization_spaces=True)
#     return result[0]['generated_text']

# def add_idiom(sentence):
#     """Add a random idiom to the sentence"""
#     idiom = random.choice(idioms)
#     return f"{sentence}. As they say, {idiom}."

# if __name__ == "__main__":
#     user_input = input("Enter a sentence: ")
#     corrected = correct_grammar(user_input)
#     final_output = add_idiom(corrected)
#     print("\nCorrected Sentence with Idiom:")
#     print(final_output)
