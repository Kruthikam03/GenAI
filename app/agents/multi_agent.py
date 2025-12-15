import json

import ollama
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import requests  # for weather API


# =========================================
# SETUP RAG (ChromaDB + Embeddings)
# =========================================

print("Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="chroma_multi_agent")

class MyEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __call__(self, input):
        return embed_model.encode(input).tolist()

embedding_fn = MyEmbeddingFunction()

# Load or create collection
try:
    rag_collection = client.get_collection(
        name="knowledge_base",
        embedding_function=embedding_fn
    )
    print("Loaded existing knowledge base.")
except:
    rag_collection = client.create_collection(
        name="knowledge_base",
        embedding_function=embedding_fn
    )
    print("Created new knowledge base. Seeding documents...")

    docs = [
        "RAG stands for Retrieval-Augmented Generation. It retrieves relevant documents and uses them to answer queries.",
        "ChromaDB is a vector database used for semantic search using embeddings.",
        "Embeddings convert text into numeric vectors that capture meaning.",
        "Mistral is an open-source LLM that runs locally through Ollama.",
        "Agents can use tools like calculators, web search, and vector DB search to solve tasks."
    ]
    ids = [f"doc_{i}" for i in range(len(docs))]
    rag_collection.add(ids=ids, documents=docs)


# =========================================
# TOOL 1: Calculator
# =========================================

def calculator_tool(operation, a, b):
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        return a / b
    raise ValueError(f"Unsupported operation: {operation}")


# =========================================
# TOOL 2: RAG Search Tool
# =========================================

def rag_search_tool(query):
    """Return top 2 relevant documents."""
    results = rag_collection.query(
        query_texts=[query],
        n_results=2
    )
    return results["documents"][0]


# =========================================
# TOOL 3: Web Search Simulator (fake)
# =========================================

def web_search_simulator(query):
    return [
        f"Fake search result 1 for '{query}'",
        f"Fake search result 2 for '{query}'"
    ]


# =========================================
# TOOL 4: Weather Tool (real free API)
# =========================================

def weather_tool(city: str) -> str:
    """
    Very simple weather tool using the free Open-Meteo API.
    For demo, we map a few city names to fixed coordinates.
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
            f"Sorry, I only know these locations for now: "
            f"{', '.join(city_coords.keys())}."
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
    return (
        f"Current temperature in {city.title()} is {temp}°C "
        f"with wind speed {wind} km/h."
    )


# =========================================
# SYSTEM PROMPT: Agent Reasoning
# =========================================

SYSTEM_PROMPT = """
You are an AI agent with access to 4 tools:

TOOLS:
1. calculator(operation, a, b)
   - Valid operations: add, subtract, multiply, divide

2. rag_search(query)
   - Searches the knowledge base for relevant documents

3. web_search(query)
   - Simulated internet search (returns mock results)

4. weather(city)
   - Looks up current weather for supported cities.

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

Or:

{
  "tool": "weather",
  "city": "Bengaluru"
}

If no tool is needed:

{
  "answer": "your answer here"
}

No extra text. JSON only.
"""


def ask_agent_decision(user_query):
    """Ask Mistral which tool to call."""
    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]
    )
    content = response["message"]["content"].strip()

    print("\n[Raw Model Decision]:")
    print(content)

    # Handle ```json ... ``` cases
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    try:
        return json.loads(content)
    except Exception:
        return {"answer": content}


# =========================================
# MAIN AGENT LOOP
# =========================================

if __name__ == "__main__":
    print("\n=== Multi-Tool Agent (Calc + RAG + WebSearch + Weather) ===")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("You: ")
        if user_query.lower().strip() == "exit":
            break

        decision = ask_agent_decision(user_query)

        # Case 1 — Direct Answer
        if "answer" in decision:
            print("Agent:", decision["answer"], "\n")
            continue

        tool = decision.get("tool")

        # TOOL: calculator
        if tool == "calculator":
            op = decision.get("operation")
            a = float(decision.get("a"))
            b = float(decision.get("b"))
            result = calculator_tool(op, a, b)
            print(f"[Tool result] calculator({op}, {a}, {b}) = {result}")

            final = ollama.chat(
                model="mistral",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"User asked: {user_query}\n"
                            f"Calculator result: {result}\n"
                            "Answer the user's question directly using this result."
                        ),
                    }
                ],
            )["message"]["content"]

            print("Agent:", final, "\n")
            continue

        # TOOL: rag_search
        if tool == "rag_search":
            q = decision.get("query", user_query)
            docs = rag_search_tool(q)
            context = "\n\n".join(docs)
            print("[RAG results]:\n", context, "\n")

            final = ollama.chat(
                model="mistral",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Context:\n{context}\n\n"
                            f"User asked: {user_query}\n\n"
                            "Answer using only the context."
                        ),
                    }
                ],
            )["message"]["content"]

            print("Agent:", final, "\n")
            continue

        # TOOL: web_search
        if tool == "web_search":
            q = decision.get("query", user_query)
            results = web_search_simulator(q)
            joined = "\n".join(results)
            print("[Web Search results]:\n", joined, "\n")

            final = ollama.chat(
                model="mistral",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Fake web search results:\n{joined}\n\n"
                            f"User asked: {user_query}\n\n"
                            "Answer using these results."
                        ),
                    }
                ],
            )["message"]["content"]

            print("Agent:", final, "\n")
            continue

        # TOOL: weather
        if tool == "weather":
            city = decision.get("city", "")
            weather_info = weather_tool(city)
            print("[Weather tool result]:", weather_info, "\n")

            final = ollama.chat(
                model="mistral",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"User asked: {user_query}\n\n"
                            f"Weather info: {weather_info}\n\n"
                            "Answer the user in simple words."
                        ),
                    }
                ],
            )["message"]["content"]

            print("Agent:", final, "\n")
            continue

        # Fallback if something weird
        print("Agent: I could not choose a proper tool. Raw decision:", decision, "\n")
