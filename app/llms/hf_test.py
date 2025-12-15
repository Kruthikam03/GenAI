from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Choose a small instruct model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


print("Loading tokenizer and model... (first time may take time)")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

prompt = "Explain recursion in simple words with a small example."

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=80)

print("\nModel reply:\n")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
