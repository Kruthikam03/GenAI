import json
import requests
import ollama

# =========================================
# WEATHER TOOL (uses free Open-Meteo API)
# =========================================

def weather_tool(city: str) -> str:
    """
    Simple weather tool using Open-Meteo (no API key needed).
    For demo, we map some city names to fixed lat/long.
    """
    city_coords = {
        "bengaluru": (12.9716, 77.5946),
        "bangalore": (12.9716, 77.5946),
        "mysuru": (12.2958, 76.6394),
        "mysore": (12.2958, 76.6394),
        "mumbai": (19.0760, 72.8777),
        "delhi": (28.6139, 77.2090),
        "chennai": (13.0827, 80.2707),
        "hyderabad": (17.3850, 78.4867),
    }

    key = city.lower().strip()
    if key not in city_coords:
        return (
            "Sorry, I only know these locations for now: "
            + ", ".join(city_coords.keys())
        )

    lat, lon = city_coords[key]

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current_weather": True,
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
    except Exception as e:
        return f"Could not fetch weather data right now. Error: {e}"

    if "current_weather" not in data:
        return "Could not get weather data right now."

    cw = data["current_weather"]
    temp = cw.get("temperature")
    wind = cw.get("windspeed")
    code = cw.get("weathercode")

    return (
        f"Current temperature in {city.title()} is {temp}°C, "
        f"wind speed {wind} km/h, weather code {code}."
    )


# =========================================
# AGENT SYSTEM PROMPT
# =========================================

SYSTEM_PROMPT = """
You are a weather agent.

You have access to ONE TOOL:

1. weather(city)
   - Looks up current weather for supported cities.
   - Supported examples: Bengaluru, Bangalore, Mysuru, Mysore, Mumbai, Delhi, Chennai, Hyderabad.

RULES:

- If the user asks anything about weather, temperature, climate, or conditions
  in a city, you MUST call the weather tool.

- To call the tool, respond ONLY in this JSON format:

{
  "tool": "weather",
  "city": "Bengaluru"
}

- If the user asks something NOT related to weather, you can answer directly
  WITHOUT using the tool, but still respond ONLY as JSON:

{
  "answer": "your answer here"
}

Do NOT add any text outside JSON.
Do NOT explain the JSON.
Just return JSON.
"""


def ask_agent_decision(user_query: str) -> dict:
    """
    Ask Mistral (via Ollama) whether to call the weather tool or answer directly.
    """
    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ],
    )

    content = response["message"]["content"].strip()
    print("\n[Raw model decision]:")
    print(content, "\n")

    # Handle ```json ... ``` format if model uses it
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    try:
        return json.loads(content)
    except Exception as e:
        print("[Warning] Could not parse JSON, returning direct answer.", e)
        return {"answer": content}


# =========================================
# MAIN LOOP
# =========================================

if __name__ == "__main__":
    print("=== Weather Agent (Mistral + Free Open-Meteo) ===")
    print("Ask things like: 'What is the weather in Bengaluru now?'\n")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("You: ")
        if user_query.strip().lower() in ["exit", "quit"]:
            print("Bye! 👋")
            break

        decision = ask_agent_decision(user_query)

        # Case 1: Direct non-weather answer
        if "answer" in decision:
            print("Agent:", decision["answer"], "\n")
            continue

        # Case 2: Weather tool
        if decision.get("tool") == "weather":
            city = decision.get("city", "").strip()
            if not city:
                print("Agent: The model did not provide a city name.\n")
                continue

            weather_info = weather_tool(city)
            print("[Weather tool result]:", weather_info, "\n")

            # Now let LLM turn this into a nice final answer
            final_prompt = (
                "The user asked: " + user_query + "\n\n"
                "The weather tool returned this info:\n"
                + weather_info
                + "\n\nAnswer the user in simple, clear English."
            )

            final_answer = ollama.chat(
                model="mistral",
                messages=[{"role": "user", "content": final_prompt}],
            )["message"]["content"]

            print("Agent:", final_answer.strip(), "\n")
            continue

        # Fallback
        print("Agent: I could not understand which tool to use. Raw decision:", decision, "\n")
