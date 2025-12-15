import ollama

# Send a chat message to the local Mistral model
response = ollama.chat(
    model="mistral",
    messages=[
        {"role": "user", "content": "Explain recursion very simply with a small example"}
    ]
)

print("Model reply:\n")
print(response["message"]["content"])
