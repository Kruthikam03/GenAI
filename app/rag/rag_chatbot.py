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
# 2. Setup ChromaDB (persistent)
# ============================

# This will store the DB on disk so you don't lose docs each run
client = chromadb.PersistentClient(path="chroma_store")

class MyEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __call__(self, input):
        return embed_model.encode(input).tolist()

embedding_fn = MyEmbeddingFunction()

# Create or get collection
collection_name = "knowledge_base"
try:
    collection = client.get_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )
    print(f"Using existing Chroma collection '{collection_name}'.")
except:
    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )
    print(f"Created new Chroma collection '{collection_name}'.")

    # Seed it with some starter docs (same as before; you can extend later)
    documents = [
        "GenAI, or Generative AI, uses large language models to generate text, code, images, and more.",
        "Retrieval-Augmented Generation (RAG) combines a retriever, which finds relevant documents, with a generator, which creates an answer using those documents.",
        "Embeddings convert text into numeric vectors that capture semantic meaning. Similar texts have similar embedding vectors.",
        "A vector database like ChromaDB stores embeddings and allows fast similarity search based on cosine similarity.",
        "Mistral is an open-source large language model that can be used locally with tools like Ollama for text generation.",
        "RAG is very useful for question answering over private documents, like PDFs, knowledge bases, or company policies."
    ]
    ids = [f"doc_{i}" for i in range(len(documents))]
    collection.add(ids=ids, documents=documents)
    print(f"Seeded '{collection_name}' with {len(documents)} documents.")


# ============================
# 3. Helpers
# ============================

def retrieve_context(query, top_k=3):
    """Retrieve top_k most relevant documents for a query from Chroma."""
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    return results["documents"][0]


def ask_mistral_with_context(chat_history, context_docs):
    """Build prompt with context + latest question, send to Mistral."""
    context_text = "\n\n".join(context_docs)
    last_user_msg = chat_history[-1]["content"]

    system_prompt = (
        "You are a helpful GenAI assistant.\n"
        "Use the given context to answer the user's question.\n"
        "If the answer is not in the context, say: 'I am not sure based on the given context.'\n"
        "Keep answers short, clear and in simple English.\n"
    )

    full_user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {last_user_msg}\n\n"
        "Answer based only on the context above.\n"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        *chat_history[:-1],  # previous turns (optional; Mistral may or may not use well)
        {"role": "user", "content": full_user_prompt},
    ]

    response = ollama.chat(
        model="mistral",
        messages=messages
    )

    return response["message"]["content"]


# ============================
# 4. Chat loop (RAG chatbot)
# ============================

if __name__ == "__main__":
    print("\n=== RAG Chatbot (Chroma + Mistral) ===")
    print("Ask about GenAI, RAG, embeddings, vector DBs, etc.")
    print("Type 'exit' to quit.\n")

    chat_history = []

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ["exit", "quit"]:
            print("Bye! 👋")
            break

        # Add user message to history
        chat_history.append({"role": "user", "content": user_input})

        # 1) Retrieve context for this user query
        context_docs = retrieve_context(user_input, top_k=3)

        print("\n[Retrieved context snippets:]")
        for i, doc in enumerate(context_docs, start=1):
            print(f"{i}. {doc}\n")

        # 2) Ask Mistral with this context
        answer = ask_mistral_with_context(chat_history, context_docs)

        # 3) Add assistant reply to history and show it
        chat_history.append({"role": "assistant", "content": answer})

        print("Assistant:", answer, "\n")
