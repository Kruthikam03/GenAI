# routes/rag.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
import ollama
import shared

router = APIRouter()

class RagRequest(BaseModel):
    question: str
    top_k: int = 3

class RagResponse(BaseModel):
    answer: str
    context: List[str]

def retrieve_context(question: str, top_k: int = 3):
    """
    query the shared.kb_collection and return the top_k documents
    """
    try:
        results = shared.kb_collection.query(
            query_texts=[question],
            n_results=top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chroma query failed: {e}")
    # results["documents"][0] is a list of the top docs
    return results["documents"][0]

@router.post("/rag", response_model=RagResponse, tags=["RAG"])
async def rag_endpoint(req: RagRequest):
    """
    RAG endpoint: retrieve top-k context and ask Mistral to answer using only that context.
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

    try:
        response = ollama.chat(
            model="mistral",
            messages=[{"role": "user", "content": prompt}]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama call failed: {e}")

    answer = response["message"]["content"]
    return RagResponse(answer=answer, context=context_docs)
