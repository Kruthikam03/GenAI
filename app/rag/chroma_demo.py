from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

# 1) Load embedding model (same as before)
print("Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# 2) Setup ChromaDB client (in-memory for now)
client = chromadb.Client()

# You can also use persistent storage:
# client = chromadb.PersistentClient(path="chroma_db")

# 3) Create a collection WITH an embedding function
# We'll use Chroma's wrapper so it calls our sentence transformer internally
class MyEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __call__(self, input):
        # input is a list of strings
        return embed_model.encode(input).tolist()

embedding_fn = MyEmbeddingFunction()

collection = client.create_collection(
    name="notes",
    embedding_function=embedding_fn
)

# 4) Add some sample documents
documents = [
    "GenAI uses large language models to generate human-like text.",
    "RAG stands for Retrieval-Augmented Generation, which combines search with generation.",
    "Binary search is an efficient algorithm to find an element in a sorted array.",
    "Biryani is a popular mixed rice dish made with spices, rice, and usually meat.",
    "Embeddings convert text into numeric vectors that capture semantic meaning."
]

ids = [f"doc_{i}" for i in range(len(documents))]

collection.add(
    ids=ids,
    documents=documents
)

print("\nDocuments added to Chroma collection 'notes'.")

# 5) Ask a query and retrieve most similar docs
query = "How does retrieval-augmented generation work?"
print(f"\nQuery: {query}\n")

results = collection.query(
    query_texts=[query],
    n_results=3
)

print("Most relevant document IDs:", results["ids"][0])
print("\nMost relevant documents:")

for doc in results["documents"][0]:
    print("-", doc)
