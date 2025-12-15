import ollama
import json

# -------------------------
# Simple calculator tool
# -------------------------
def calculator_tool(operation: str, a: float, b: float):
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        return a / b
    return None


# -------------------------
# System prompt for tool decision
# -------------------------
SYSTEM_PROMPT = """
You are an AI agent with access to tools.

TOOLS AVAILABLE:
1. calculator(operation, a, b)

Valid operations: add, subtract, multiply, divide.

If the user's question involves any arithmetic or numeric calculation,
you MUST respond ONLY in JSON in this exact format:

{
  "tool": "calculator",
  "operation": "multiply",
  "a": 90,
  "b": 77
}

Use one of: "add", "subtract", "multiply", "divide" for operation.
a and b must be numbers.

If no tool is needed, respond ONLY in this format:

{
  "answer": "your direct answer here"
}

Do not add any extra text outside JSON. Do not explain. Just return JSON.
"""


def ask_agent(user_query: str):
    """Ask the LLM whether to use the tool or answer directly."""
    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ],
    )
    content = response["message"]["content"].strip()
    print("\n[Raw model decision (should be JSON)]:")
    print(content, "\n")

    # Try to parse JSON safely
    # Sometimes model may wrap it in ```json ... ```
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    try:
        data = json.loads(content)
        return data
    except Exception as e:
        print("[Warning] Failed to parse JSON, returning as plain answer. Error:", e)
        return {"answer": content}


# -------------------------
# Main loop
# -------------------------
if __name__ == "__main__":
    print("=== Simple Agent with Calculator Tool (Mistral + Python) ===")
    print("Type 'exit' to stop.\n")

    while True:
        user_query = input("You: ")
        if user_query.lower().strip() == "exit":
            break

        agent_response = ask_agent(user_query)

        # Case 1: LLM gave a direct answer
        if "answer" in agent_response:
            print("Agent:", agent_response["answer"], "\n")
            continue

        # Case 2: LLM wants to use calculator tool
        if agent_response.get("tool") == "calculator":
            op = agent_response.get("operation")
            a = agent_response.get("a")
            b = agent_response.get("b")

            print(f"[Tool call] calculator({op}, {a}, {b})")

            try:
                result = calculator_tool(op, float(a), float(b))
            except Exception as e:
                print("Error running calculator tool:", e)
                continue

            # Now call LLM again with both question + result
            final_prompt = (
                "You are a precise math assistant.\n"
                "The user asked the following question:\n"
                f"'{user_query}'\n\n"
                f"The calculator tool returned the numeric result: {result}\n\n"
                "Answer the user's question directly using this result.\n"
                "Example: 'The result of 90 * 77 is 6930.'\n"
                "Do not add any extra explanation.\n"
            )

            final_answer = ollama.chat(
                model="mistral",
                messages=[
                    {"role": "user", "content": final_prompt}
                ],
            )["message"]["content"]

            print("Agent:", final_answer.strip(), "\n")

        else:
            # Fallback if tool name is wrong
            print("Agent: I could not decide a proper tool. Raw response:", agent_response, "\n")
