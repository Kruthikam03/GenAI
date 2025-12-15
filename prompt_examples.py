from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Free open-source model you already downloaded
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)


def generate(prompt, max_new_tokens=150):
    """Helper to generate text from local LLM."""
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full[len(prompt):].strip()  # remove prompt from output


print("\n======================")
print(" LESSON 2 — PROMPT ENGINEERING")
print("======================\n")


# 1) Basic Instruction Prompt
print("\n1️⃣ BASIC INSTRUCTION PROMPT:\n")
prompt1 = "Explain what binary search is in simple words."
print(generate(prompt1))


# 2) Role Prompting
print("\n2️⃣ ROLE PROMPTING:\n")
prompt2 = (
    "You are an expert Python tutor.\n"
    "Explain binary search to a beginner using simple language."
)
print(generate(prompt2))


# 3) Style Prompting
print("\n3️⃣ STYLE PROMPTING (bullets + short):\n")
prompt3 = (
    "You are a friendly teacher.\n"
    "Explain binary search in 4 bullet points, short and easy."
)
print(generate(prompt3))


# 4) Constraint Prompting
print("\n4️⃣ CONSTRAINT PROMPTING (word limit):\n")
prompt4 = (
    "Explain binary search in exactly 3 sentences. "
    "Use simple English. Do not exceed 3 sentences."
)
print(generate(prompt4))


# 5) Few Shot Prompting
print("\n5️⃣ FEW-SHOT EXAMPLE PROMPTING:\n")
prompt5 = (
    "Classify the review as Positive or Negative.\n\n"
    "Review: 'The food was great and I loved it.'\n"
    "Sentiment: Positive\n\n"
    "Review: 'The service was slow and terrible.'\n"
    "Sentiment: Negative\n\n"
    "Review: 'The product was useful and I am happy with it.'\n"
    "Sentiment:"
)
print(generate(prompt5, max_new_tokens=10))


# 6) Chain of Thought Prompting
print("\n6️⃣ CHAIN OF THOUGHT PROMPTING (step by step reasoning):\n")
prompt6 = (
    "Explain step by step how binary search works on the list [2,5,9,12,18,21]."
)
print(generate(prompt6))


# 7) Anti-Hallucination Prompting
print("\n7️⃣ ANTI-HALLUCINATION PROMPT:\n")
prompt7 = (
    "If you don't know something, say 'I don't know'.\n"
    "Question: Who is the author of the book 'Galaxy of Dreams'?"
)
print(generate(prompt7))


# 8) Structured Output Prompting (JSON-like)
print("\n8️⃣ STRUCTURED OUTPUT PROMPTING:\n")
prompt8 = (
    "Extract the details from this text and reply ONLY as JSON.\n"
    "Text: 'Kruthika is learning GenAI and wants to become a full-stack + data science engineer.'\n\n"
    "JSON format:\n"
    "{\n"
    "  'name': string,\n"
    "  'skills': [string],\n"
    "  'goal': string\n"
    "}\n\n"
    "Output JSON:"
)
print(generate(prompt8))
