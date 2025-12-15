from sentence_transformers import SentenceTransformer
import torch
import torch.nn.functional as F

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")  # small, free, very popular

# 1) Some example sentences
sentences = [
    "I love learning GenAI and LLMs.",
    "Studying artificial intelligence is very exciting.",
    "I cooked biryani for lunch today.",
]

print("\nSentences:")
for i, s in enumerate(sentences, start=1):
    print(f"{i}. {s}")

# 2) Convert them to embeddings (vectors)
embeddings = model.encode(sentences, convert_to_tensor=True)
print(f"\nEmbedding shape: {embeddings.shape}")  # e.g. (3, 384)


# 3) Compute cosine similarity between sentence 1 and others
def cosine_sim(a, b):
    return F.cosine_similarity(a, b, dim=0).item()


print("\nCosine similarity with sentence 1:")
for i in range(len(sentences)):
    sim = cosine_sim(embeddings[0], embeddings[i])
    print(f"Similarity(1, {i+1}) = {sim:.4f}")
