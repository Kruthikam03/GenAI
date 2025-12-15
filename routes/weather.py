# routes/weather.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
import json
import requests
import ollama

router = APIRouter()

# Request / Response models
class WeatherAgentRequest(BaseModel):
    query: str

class WeatherAgentResponse(BaseModel):
    answer: str
    tool_used: Optional[str] = None
    tool_details: Optional[Dict[str, Any]] = None

# System prompt instructing LLM to use weather tool when needed
AGENT_SYSTEM_PROMPT = """
You are a weather assistant with access to a weather tool.

Tool:
1. weather(city)
   - Returns current weather info for supported cities.

RULES:
- If the user asks about weather, you MUST return JSON exactly like:
  {"tool": "weather", "city": "Bengaluru"}

- If the user does not need the weather tool, return:
  {"answer": "short answer here"}

Return ONLY JSON. No extra text.
"""

# simple mapping of city->lat/lon for demo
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
        return f"Sorry, I only know these locations: {', '.join(CITY_COORDS.keys())}."

    lat, lon = CITY_COORDS[key]
    url = "https://api.open-meteo.com/v1/forecast"
    params = {"latitude": lat, "longitude": lon, "current_weather": True}

    try:
        r = requests.get(url, params=params, timeout=10)
        data = r.json()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Weather API request failed: {e}")

    if "current_weather" not in data:
        raise HTTPException(status_code=502, detail="Weather API returned unexpected data")

    cw = data["current_weather"]
    temp = cw.get("temperature")
    wind = cw.get("windspeed")
    code = cw.get("weathercode")

    return f"Current temperature in {city.title()} is {temp}°C, wind {wind} km/h, code {code}."

def ask_agent_decision(user_query: str) -> dict:
    """
    Ask Mistral whether to call the weather tool (returns JSON).
    """
    try:
        response = ollama.chat(
            model="mistral",
            messages=[
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_query},
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama call failed: {e}")

    content = response["message"]["content"].strip()
    # strip ```json blocks if present
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    try:
        return json.loads(content)
    except Exception:
        # if parsing fails, return an answer fallback
        return {"answer": content}

@router.post("/weather-agent", response_model=WeatherAgentResponse, tags=["Weather Agent"])
async def weather_agent_endpoint(req: WeatherAgentRequest):
    decision = ask_agent_decision(req.query)

    if "answer" in decision:
        return WeatherAgentResponse(answer=decision["answer"], tool_used=None, tool_details=None)

    # tool invocation expected
    if decision.get("tool") == "weather":
        city = decision.get("city", "").strip()
        if not city:
            raise HTTPException(status_code=400, detail="Tool requested but no city provided.")

        # call the real weather API
        info = weather_tool(city)

        # let LLM phrase the final answer using the weather info + user query
        final_prompt = (
            f"User asked: {req.query}\n\n"
            f"Weather tool returned: {info}\n\n"
            "Answer the user in simple English, using this info."
        )

        try:
            final_resp = ollama.chat(model="mistral", messages=[{"role": "user", "content": final_prompt}])
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ollama final-response failed: {e}")

        answer_text = final_resp["message"]["content"]
        return WeatherAgentResponse(
            answer=answer_text,
            tool_used="weather",
            tool_details={"city": city, "raw_tool_output": info}
        )

    # fallback
    return WeatherAgentResponse(
        answer="I could not determine action.",
        tool_used=None,
        tool_details={"decision": decision}
    )
