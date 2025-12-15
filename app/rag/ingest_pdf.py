import os
from typing import List
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions


# ====== SETTINGS ======
# 1) Path to your PDF file (change this)
PDF_PATH = r"D:\GenAI\docs\Constitution (119th) Bill, 2013. SOR.pdf"

# 2) Must match your FastAPI main.py
CHROMA_PATH = "chroma_store_api"
COLLECTION_NAME = "knowledge_base"


# ====== HELPERS ======

def extract_text_from_pdf(path: str) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """
    Simple character-based chunking with overlap.
    """
    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap  # move back a bit for overlap
        if start < 0:
            start = 0
        if start >= length:
            break
    return chunks


# ====== MAIN INGEST ======

def main():
    if not os.path.exists(PDF_PATH):
        print(f"PDF not found: {PDF_PATH}")
        return

    print(f"Reading PDF: {PDF_PATH}")
    full_text = extract_text_from_pdf(PDF_PATH)
    print(f"Total characters extracted: {len(full_text)}")

    chunks = chunk_text(full_text)
    print(f"Number of chunks: {len(chunks)}")

    # Load embedding model (same as API)
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    class MyEmbeddingFunction(embedding_functions.EmbeddingFunction):
        def __call__(self, input):
            return embed_model.encode(input).tolist()

    embedding_fn = MyEmbeddingFunction()

    # Connect to ChromaDB (same path & collection as main.py)
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
        print(f"Using existing collection '{COLLECTION_NAME}'.")
    except:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
        print(f"Created new collection '{COLLECTION_NAME}'.")

    # Prepare ids and metadatas
    base_name = os.path.basename(PDF_PATH)
    ids = []
    metadatas = []

    for i in range(len(chunks)):
        ids.append(f"{base_name}_chunk_{i}")
        metadatas.append({"source": base_name, "chunk": i})

    print("Adding chunks to Chroma...")
    collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
    )

    print("Done! PDF content is now in Chroma.")
    print("Your /rag and /agent endpoints can now use this PDF as context.")


if __name__ == "__main__":
    main()
