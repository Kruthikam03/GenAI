# routes/master_agent.py

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
import json
import requests
import ollama
import shared

router = APIRouter()

# ------------------------
# REQUEST / RESPONSE MODELS
# ------------------------

class AgentRequest(BaseModel):
    query: str

class AgentResponse(BaseModel):
    answer: str
    tool_used: Optional[str] = None
    tool_details: Optional[Dict[str, Any]] = None


# ------------------------
# SYSTEM PROMPT FOR AGENT
# ------------------------

SYSTEM_PROMPT = """
You are a Routing Agent with ONLY TWO tools:

1. weather(city)
   - Use this if the user asks about weather, temperature, rain, heat, cold, etc.

Return EXACT JSON:
{
  "tool": "weather",
  "city": "Bengaluru"
}

2. rag(question)
   - Use this for knowledge/explanation questions.
   - You MUST return:
{
  "tool": "rag",
  "question": "What is RAG?"
}

RULES:
- Think carefully.
- Choose EXACTLY ONE tool.
- DO NOT answer directly here.
- DO NOT add extra text.
- Respond ONLY with JSON.
"""


# ------------------------
# WEATHER TOOL
# ------------------------

CITY_COORDS = {
    "bengaluru": (12.9716, 77.5946),
    "bangalore": (12.9716, 77.5946),
    "mysuru": (12.2958, 76.6394),
    "mysore": (12.2958, 76.6394),
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "chennai": (13.0827, 80.2707),
    "hyderabad": (17.3850, 78.4867),
}

def weather_tool(city: str) -> str:
    key = city.lower().strip()
    if key not in CITY_COORDS:
        return f"Supported cities: {', '.join(CITY_COORDS.keys())}."

    lat, lon = CITY_COORDS[key]
    url = "https://api.open-meteo.com/v1/forecast"
    params = {"latitude": lat, "longitude": lon, "current_weather": True}

    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Weather API failed: {e}")

    cw = data.get("current_weather", {})
    temp = cw.get("temperature")
    wind = cw.get("windspeed")
    code = cw.get("weathercode")

    return f"Temperature in {city.title()}: {temp}°C, wind {wind} km/h, code {code}."


# ------------------------
# RAG TOOL
# ------------------------

def rag_tool(question: str):
    try:
        results = shared.kb_collection.query(
            query_texts=[question],
            n_results=3
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chroma error: {e}")

    docs = results["documents"][0]
    context = "\n\n".join(docs)

    prompt = (
        "Use ONLY this context to answer the question.\n"
        "If unsure, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
    )

    resp = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    return resp["message"]["content"], docs


# ------------------------
# DECISION FUNCTION
# ------------------------

def ask_agent_decision(query: str) -> dict:
    try:
        resp = ollama.chat(
            model="mistral",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query}
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM failed: {e}")

    content = resp["message"]["content"].strip()

    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    try:
        return json.loads(content)
    except:
        raise HTTPException(status_code=500, detail=f"Invalid JSON from LLM: {content}")


# ------------------------
# ROUTE: /agent
# ------------------------

@router.post("/agent", response_model=AgentResponse, tags=["Unified Agent"])
async def master_agent(req: AgentRequest):
    decision = ask_agent_decision(req.query)

    # WEATHER
    if decision.get("tool") == "weather":
        city = decision.get("city", "")
        weather_info = weather_tool(city)

        final = ollama.chat(
            model="mistral",
            messages=[{
                "role": "user",
                "content": f"User asked: {req.query}\nWeather info: {weather_info}\nGive a simple final answer."
            }]
        )["message"]["content"]

        return AgentResponse(
            answer=final,
            tool_used="weather",
            tool_details={"city": city, "raw": weather_info}
        )

    # RAG
    if decision.get("tool") == "rag":
        question = decision.get("question", req.query)
        answer, docs = rag_tool(question)

        return AgentResponse(
            answer=answer,
            tool_used="rag",
            tool_details={"context": docs}
        )

    return AgentResponse(answer="Unknown decision.", tool_used=None, tool_details={"raw": decision})
