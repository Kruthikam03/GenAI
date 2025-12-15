# shared.py
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import ollama
import os

# -- Embedding model (loaded once)
print("shared.py: Loading embedding model (all-MiniLM-L6-v2)...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# -- Chroma Persistent Client and collection name
CHROMA_PATH = "chroma_store_api"   # persistent storage path (same as main earlier)
COLLECTION_NAME = "knowledge_base"

client = chromadb.PersistentClient(path=CHROMA_PATH)

class MyEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __call__(self, input):
        # input is a list[str]
        return embed_model.encode(input).tolist()

embedding_fn = MyEmbeddingFunction()

# Create or get collection (embedding function attached)
try:
    kb_collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )
    print(f"shared.py: Using existing Chroma collection '{COLLECTION_NAME}'.")
except Exception:
    kb_collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )
    print(f"shared.py: Created new Chroma collection '{COLLECTION_NAME}'.")
    # optional seed documents:
    seed_docs = [
        "GenAI uses large language models to generate text, code and more.",
        "Retrieval-Augmented Generation (RAG) combines a retriever and a generator.",
        "Embeddings convert text into numeric vectors that capture semantic meaning."
    ]
    ids = [f"seed_{i}" for i in range(len(seed_docs))]
    kb_collection.add(ids=ids, documents=seed_docs)
    print("shared.py: seeded collection with example docs.")
