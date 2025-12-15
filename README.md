# Local GenAI Assistant (LLM + RAG + Agents)

This project is a complete local GenAI playground built with free and open-source tools.

It includes:

- Local LLMs (Mistral via Ollama, TinyLlama via HuggingFace)
- Prompt engineering examples
- Dual-model chatbot (compare TinyLlama vs Mistral)
- Embeddings + semantic similarity
- Vector database (ChromaDB)
- Retrieval-Augmented Generation (RAG) demo
- RAG chatbot over a knowledge base
- Multi-tool agent (calculator, RAG search, fake web search, weather)
- FastAPI backend with `/chat`, `/rag`, `/embed`, `/agent`
- Simple web UI (`genai_ui.html`) to use everything

---

## Tech Stack

- Python 3
- FastAPI + Uvicorn
- Ollama (Mistral)
- HuggingFace Transformers (TinyLlama)
- SentenceTransformers (`all-MiniLM-L6-v2`)
- ChromaDB
- pypdf for PDF ingestion

---

## Setup

```bash
git clone <this-repo>
cd GenAI
python -m venv venv
venv\Scripts\activate  # or source venv/bin/activate on Linux/Mac
pip install -r requirements.txt
