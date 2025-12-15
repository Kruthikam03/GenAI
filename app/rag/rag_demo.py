from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
import ollama

# ============================
# 1. Load embedding model
# ============================
print("Loading embedding model (all-MiniLM-L6-v2)...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ============================
# 2. Setup ChromaDB client
# ============================

# In-memory (deleted when program exits)
client = chromadb.Client()

# For persistent storage on disk, you can later use:
# client = chromadb.PersistentClient(path="chroma_store")

# Wrap our sentence-transformer in a Chroma embedding function
class MyEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __call__(self, input):
        # input: list of strings
        return embed_model.encode(input).tolist()

embedding_fn = MyEmbeddingFunction()

# Create or get a collection
collection = client.create_collection(
    name="knowledge_base",
    embedding_function=embedding_fn
)

# ============================
# 3. Add documents to Chroma
# ============================

documents = [
    "GenAI, or Generative AI, uses large language models to generate text, code, images, and more.",
    "Retrieval-Augmented Generation (RAG) combines a retriever, which finds relevant documents, with a generator, which creates an answer using those documents.",
    "Embeddings convert text into numeric vectors that capture semantic meaning. Similar texts have similar embedding vectors.",
    "A vector database like ChromaDB stores embeddings and allows fast similarity search based on cosine similarity.",
    "Mistral is an open-source large language model that can be used locally with tools like Ollama for text generation.",
    "RAG is very useful for question answering over private documents, like PDFs, knowledge bases, or company policies."
]

ids = [f"doc_{i}" for i in range(len(documents))]

collection.add(
    ids=ids,
    documents=documents,
)

print(f"\nAdded {len(documents)} documents to Chroma collection 'knowledge_base'.")


# ============================
# 4. Define a helper for retrieval
# ============================

def retrieve_context(query, top_k=3):
    """Retrieve top_k most relevant documents for a query from Chroma."""
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    docs = results["documents"][0]
    return docs


# ============================
# 5. Define a helper to call Mistral via Ollama
# ============================

def ask_mistral_with_context(question, context_docs):
    """Send question + retrieved context to Mistral (Ollama) and get an answer."""
    # Build a single prompt with context
    context_text = "\n\n".join(context_docs)

    prompt = (
        "You are a helpful AI assistant.\n"
        "Use the following context to answer the user's question.\n"
        "If the answer is not in the context, say 'I am not sure based on the given context.'\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer in clear, simple English:\n"
    )

    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]


# ============================
# 6. RAG loop: ask a question
# ============================

if __name__ == "__main__":
    print("\n=== RAG Demo with Chroma + Mistral (Ollama) ===\n")
    user_query = input("Enter your question about GenAI / RAG / embeddings: ")

    # 1) Retrieve relevant context
    context = retrieve_context(user_query, top_k=3)

    print("\nRetrieved context documents:\n")
    for i, doc in enumerate(context, start=1):
        print(f"{i}. {doc}\n")

    # 2) Ask Mistral with this context
    answer = ask_mistral_with_context(user_query, context)

    print("\n=== Final Answer (Mistral with RAG) ===\n")
    print(answer)
