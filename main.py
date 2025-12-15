from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from fastapi.middleware.cors import CORSMiddleware


import ollama
import json
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer


# import routers
from routes.rag import router as rag_router
from routes.weather import router as weather_router
from routes.master_agent import router as agent_router


# import shared module so it initializes at startup
import shared

# =========================================
# APP INIT
# =========================================

app = FastAPI(title="GenAI Backend (RAG + Weather Agent)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# include routers
app.include_router(rag_router, prefix="", tags=["RAG"])
app.include_router(weather_router, prefix="", tags=["Weather Agent"])
app.include_router(agent_router)


@app.get("/")
async def root():
    return {"message": "GenAI API running. See /docs"}


# =========================================
# GLOBAL MODELS & DB SETUP (load once)
# =========================================

# 1) Embedding model
print("Loading embedding model (all-MiniLM-L6-v2)...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# 2) ChromaDB persistent client
client = chromadb.PersistentClient(path="chroma_store_api")


class MyEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __call__(self, input):
        return embed_model.encode(input).tolist()


embedding_fn = MyEmbeddingFunction()

# 3) Knowledge base collection for RAG
collection_name = "knowledge_base"

try:
    kb_collection = client.get_collection(
        name=collection_name,
        embedding_function=embedding_fn,
    )
    print(f"Using existing Chroma collection '{collection_name}'.")
except:
    kb_collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
    )
    print(f"Created new Chroma collection '{collection_name}', seeding it...")

    seed_docs = [
        "GenAI, or Generative AI, uses large language models to generate text, code, images, and more.",
        "Retrieval-Augmented Generation (RAG) combines a retriever, which finds relevant documents, with a generator, which creates an answer using those documents.",
        "Embeddings convert text into numeric vectors that capture semantic meaning. Similar texts have similar embedding vectors.",
        "A vector database like ChromaDB stores embeddings and allows fast similarity search based on cosine similarity.",
        "Mistral is an open-source large language model that can be used locally with tools like Ollama for text generation.",
        "RAG is very useful for question answering over private documents, like PDFs, knowledge bases, or company policies.",
        "Agents can use tools like calculators, web search, and vector DB search to solve complex tasks."
    ]
    seed_ids = [f"seed_{i}" for i in range(len(seed_docs))]
    kb_collection.add(ids=seed_ids, documents=seed_docs)
    print(f"Seeded '{collection_name}' with {len(seed_docs)} documents.")


# =========================================
# SCHEMAS (Pydantic models)
# =========================================

class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


class RagRequest(BaseModel):
    question: str
    top_k: int = 3


class RagResponse(BaseModel):
    answer: str
    context: List[str]


class AgentRequest(BaseModel):
    query: str


class AgentResponse(BaseModel):
    answer: str
    tool_used: Optional[str] = None
    tool_details: Optional[Dict[str, Any]] = None


class EmbedRequest(BaseModel):
    texts: List[str]


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]


# =========================================
# BASIC CHAT: /chat (Mistral via Ollama)
# =========================================

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Simple single-turn chat with Mistral via Ollama.
    """
    system_prompt = "You are a friendly AI assistant. Answer in simple English."

    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": req.message},
        ],
    )

    reply = response["message"]["content"]
    return ChatResponse(reply=reply)


# =========================================
# RAG ENDPOINT: /rag
# =========================================

def retrieve_context(question: str, top_k: int = 3) -> List[str]:
    """
    Retrieve top_k most relevant documents from Chroma.
    """
    results = kb_collection.query(
        query_texts=[question],
        n_results=top_k,
    )
    return results["documents"][0]


@app.post("/rag", response_model=RagResponse)
async def rag(req: RagRequest):
    """
    RAG: retrieve relevant context from Chroma and answer with Mistral.
    """
    context_docs = retrieve_context(req.question, top_k=req.top_k)
    context_text = "\n\n".join(context_docs)

    prompt = (
        "You are a helpful assistant. Use the context below to answer the question.\n"
        "If the answer is not in the context, say: 'I am not sure based on the given context.'\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {req.question}\n\n"
        "Answer in clear, simple English:\n"
    )

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}],
    )

    answer = response["message"]["content"]
    return RagResponse(answer=answer, context=context_docs)


# =========================================
# EMBEDDINGS ENDPOINT: /embed
# =========================================

@app.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest):
    """
    Generate embeddings for a list of texts.
    """
    embs = embed_model.encode(req.texts)
    return EmbedResponse(embeddings=[e.tolist() for e in embs])


# =========================================
# MULTI-TOOL AGENT: /agent
# =========================================

# ---- Tools ----

def calculator_tool(operation: str, a: float, b: float) -> float:
    if operation == "add": return a + b
    if operation == "subtract": return a - b
    if operation == "multiply": return a * b
    if operation == "divide": return a / b
    raise ValueError(f"Unsupported operation: {operation}")


def rag_search_tool(query: str) -> List[str]:
    results = kb_collection.query(
        query_texts=[query],
        n_results=2,
    )
    return results["documents"][0]


def web_search_simulator(query: str) -> List[str]:
    return [
        f"Fake web result 1 for '{query}'",
        f"Fake web result 2 for '{query}'",
    ]


AGENT_SYSTEM_PROMPT = """
You are an AI agent with access to 3 tools:

TOOLS:
1. calculator(operation, a, b)
   - Valid operations: add, subtract, multiply, divide

2. rag_search(query)
   - Searches the knowledge base for relevant documents

3. web_search(query)
   - Simulated internet search (returns fake results)

RULES:
- Respond ONLY in valid JSON.
- To call a tool, reply ONLY like this:

{
  "tool": "calculator",
  "operation": "multiply",
  "a": 12,
  "b": 5
}

Or:

{
  "tool": "rag_search",
  "query": "what is RAG?"
}

Or:

{
  "tool": "web_search",
  "query": "latest AI trends"
}

If no tool is needed:

{
  "answer": "your answer here"
}

No extra text. JSON only.
"""


def ask_agent_decision(query: str) -> dict:
    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
    )
    content = response["message"]["content"].strip()

    # Try to handle ```json blocks if any
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    try:
        return json.loads(content)
    except Exception:
        return {"answer": content}


@app.post("/agent", response_model=AgentResponse)
async def agent(req: AgentRequest):
    """
    Multi-tool agent: calculator + rag_search + web_search.
    """
    decision = ask_agent_decision(req.query)

    # Direct answer case
    if "answer" in decision:
        return AgentResponse(answer=decision["answer"], tool_used=None, tool_details=None)

    tool_name = decision.get("tool")

    # Calculator tool
    if tool_name == "calculator":
        op = decision.get("operation")
        a = float(decision.get("a"))
        b = float(decision.get("b"))
        result = calculator_tool(op, a, b)

        final_prompt = (
            "The user asked: " + req.query + "\n"
            f"The calculator result is: {result}\n"
            "Answer the user's question directly using this result."
        )

        final_answer = ollama.chat(
            model="mistral",
            messages=[{"role": "user", "content": final_prompt}],
        )["message"]["content"]

        return AgentResponse(
            answer=final_answer,
            tool_used="calculator",
            tool_details={"operation": op, "a": a, "b": b, "result": result},
        )

    # RAG search tool
    if tool_name == "rag_search":
        q = decision.get("query", req.query)
        docs = rag_search_tool(q)
        context_text = "\n\n".join(docs)

        final_answer = ollama.chat(
            model="mistral",
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n{context_text}\n\nUser query: {req.query}\n\nAnswer using only the context.",
                }
            ],
        )["message"]["content"]

        return AgentResponse(
            answer=final_answer,
            tool_used="rag_search",
            tool_details={"query": q, "docs": docs},
        )

    # Web search tool
    if tool_name == "web_search":
        q = decision.get("query", req.query)
        results = web_search_simulator(q)
        combined = "\n".join(results)

        final_answer = ollama.chat(
            model="mistral",
            messages=[
                {
                    "role": "user",
                    "content": f"Fake web search results:\n{combined}\n\nUser query: {req.query}\n\nAnswer using these results.",
                }
            ],
        )["message"]["content"]

        return AgentResponse(
            answer=final_answer,
            tool_used="web_search",
            tool_details={"query": q, "results": results},
        )

    # Fallback
    return AgentResponse(
        answer="I could not choose a proper tool.",
        tool_used=None,
        tool_details={"raw_decision": decision},
    )
