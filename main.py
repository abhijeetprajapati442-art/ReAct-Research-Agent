import ast
import operator
import os

import serpapi
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 8  # safety cap so the loop can never run forever

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
search_client = serpapi.Client(api_key=os.getenv("SERPAPI_KEY"))


# ---------------------------------------------------------------- tools
def web_search(query: str) -> str:
    """Search Google and return the top results (title, snippet, link).

    Use this for current events, facts, prices, news, or anything that may
    have changed recently.

    Args:
        query: The search query.
    """
    try:
        results = search_client.search({"q": query, "hl": "en", "gl": "us"})
        organic = results.get("organic_results", [])
        if not organic:
            return "No web results found."
        return "\n".join(
            f"- {r.get('title', '')}: {r.get('snippet', '')} ({r.get('link', '')})"
            for r in organic[:5]
        )
    except Exception as e:
        return f"Search failed: {e}"


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression and return the result.

    Always use this for maths instead of calculating in your head.

    Args:
        expression: For example "(17.5 / 100) * 2480". Supports + - * / % **
            and parentheses.
    """
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Calculator error: {e}"


TOOLS = {"web_search": web_search, "calculator": calculator}

# ---------------------------------------------------------------- agent loop
SYSTEM = (
    "You are a research assistant. Use web_search for current or factual "
    "information and calculator for any arithmetic. When you have enough "
    "information, give a clear answer and mention your sources."
)

config = types.GenerateContentConfig(
    system_instruction=SYSTEM,
    tools=list(TOOLS.values()),
    # We run the loop ourselves, so turn off the SDK's automatic tool calling.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def run_agent(question: str) -> str:
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]

    for step in range(1, MAX_STEPS + 1):
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )

        calls = response.function_calls
        if not calls:  # the model has no more tools to call: this is the answer
            return response.text

        # Keep the model's turn exactly as it came back.
        contents.append(response.candidates[0].content)

        parts = []
        for call in calls:
            args = dict(call.args or {})
            print(f"  [step {step}] {call.name}({args})")
            tool = TOOLS.get(call.name)
            try:
                result = tool(**args) if tool else f"Unknown tool: {call.name}"
            except Exception as e:
                result = f"Tool error: {e}"
            parts.append(
                types.Part.from_function_response(
                    name=call.name, response={"result": result}
                )
            )
        contents.append(types.Content(role="user", parts=parts))

    return "Stopped: reached the step limit without a final answer."


if __name__ == "__main__":
    print("Research agent ready. Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        try:
            print(f"\nAgent: {run_agent(question)}")
        except Exception as e:
            print(f"Error: {e}")