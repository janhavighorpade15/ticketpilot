import json
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-20b"

# Our fake "database" of orders
ORDERS = {
    "ORD1001": {"status": "shipped", "item": "Wireless Mouse", "eta": "2026-12-08"},
    "ORD1002": {"status": "processing", "item": "USB-C Cable", "eta": "2026-12-10"},
    "ORD1003": {"status": "delivered", "item": "Laptop Stand", "eta": "2026-12-01"},
    "ORD1004": {"status": "cancelled", "item": "Keyboard", "eta": None},
    "ORD1005": {"status": "out for delivery", "item": "Webcam", "eta": "2026-12-05"},
    "ORD1006": {"status": "returned", "item": "Headphones", "eta": None},
}


# The tool: a normal Python function that checks the order book
def lookup_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"found": False, "order_id": order_id, "message": "Order not found"}
    return {"found": True, "order_id": order_id, **order}

# Map tool names to real Python functions
AVAILABLE_TOOLS = {"lookup_order_status": lookup_order_status}

# The description card the AI reads
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the current status, item and delivery date of a customer order by its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, for example ORD1001",
                    }
                },
                "required": ["order_id"],
            },
        },
    }
]

# Instructions for the AI's behaviour
SYSTEM_PROMPT = (
    "You are a customer support assistant. "
    "Always use the lookup_order_status tool to check an order. Never guess order details. "
    "If the tool says the order was not found, tell the customer honestly."
)

def ask(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    # 1. Ask the AI. It can either reply or ask to use a tool.
    response = client.chat.completions.create(
        model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
    )
    msg = response.choices[0].message

    print("\n--- RAW MODEL RESPONSE (step 1) ---")
    print(msg)

    # If the AI didn't ask for a tool, just return its reply
    if not msg.tool_calls:
        return msg.content

    # 2. Save the AI's tool request in the conversation
    messages.append(
        {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        }
    )

    # 3. Run the real Python function and give the result back
    for tc in msg.tool_calls:
        func = AVAILABLE_TOOLS[tc.function.name]
        args = json.loads(tc.function.arguments)
        result = func(**args)
        print(f"\n--- TOOL CALLED: {tc.function.name}({args}) -> {result}")
        messages.append(
            {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}
        )

    # 4. Ask the AI again, now it has the real data
    final = client.chat.completions.create(model=MODEL, messages=messages)
    return final.choices[0].message.content

# Quick test of the function by itself (no AI yet)
if __name__ == "__main__":
    # Test 1: real order -> correct answer from the tool
    print("\nFINAL ANSWER:", ask("Hi, where is my order ORD1001?"))

    # Test 2: fake order -> AI should honestly say it can't find it
    print("\nFINAL ANSWER:", ask("Can you check order ORD9999 for me?"))