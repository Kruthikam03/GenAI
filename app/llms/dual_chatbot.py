import ollama
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


# ===============================
#  LOAD TINYLLAMA (HUGGINGFACE)
# ===============================
print("Loading TinyLlama... (only slow on first time)")
hf_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

hf_tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
hf_model = AutoModelForCausalLM.from_pretrained(hf_model_name)


def generate_hf(prompt, max_new_tokens=200):
    """Generate text using TinyLlama locally."""
    inputs = hf_tokenizer(prompt, return_tensors="pt")
    outputs = hf_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=hf_tokenizer.eos_token_id,
    )
    full = hf_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full[len(prompt):].strip()


# ===============================
#  CHAT LOOP
# ===============================
print("\n===============================")
print("  Dual Chatbot: TinyLlama + Mistral")
print("===============================\n")
print("Type 'exit' to stop.\n")

chat_history = []  # Store multi-turn conversation

while True:
    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    # Append user message to history
    chat_history.append({"role": "user", "content": user_input})

    # Prepare conversation text for HF (TinyLlama)
    conversation_text = ""
    for msg in chat_history:
        if msg["role"] == "user":
            conversation_text += f"You: {msg['content']}\n"
        else:
            conversation_text += f"AI: {msg['content']}\n"

    # ===============================
    # TINYLLAMA RESPONSE
    # ===============================
    hf_response = generate_hf(conversation_text)

    # Save to history
    chat_history.append({"role": "assistant", "content": hf_response})

    # ===============================
    # OLLAMA (MISTRAL) RESPONSE
    # ===============================
    ollama_response = ollama.chat(
        model="mistral",
        messages=chat_history
    )["message"]["content"]

    # ===============================
    #  PRINT BOTH RESPONSES
    # ===============================
    print("\n------------------------------")
    print("TinyLlama (HF) says:")
    print("------------------------------")
    print(hf_response)

    print("\n------------------------------")
    print("Mistral (Ollama) says:")
    print("------------------------------")
    print(ollama_response)
    print("\n")
