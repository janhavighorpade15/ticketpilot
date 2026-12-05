import json
import os

from dotenv import load_dotenv
from groq import Groq
from main import ORDERS, lookup_order_status

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-20b"

# Load all tickets from the file
with open("tickets.json", "r") as f:
    TICKETS = json.load(f)


# ---------- Tool 2: classify the ticket ----------
def classify_ticket_category(text: str) -> dict:
    text = text.lower()

    billing_words = ["refund", "charged", "payment", "money", "invoice", "bill"]
    shipping_words = ["where is", "shipped", "delivery", "deliver", "arrive", "tracking", "not here"]
    bug_words = ["crash", "error", "broken app", "not loading", "blank", "bug", "app is broken", "closes"]

    if any(word in text for word in billing_words):
        category = "billing"
    elif any(word in text for word in shipping_words):
        category = "shipping"
    elif any(word in text for word in bug_words):
        category = "bug"
    else:
        category = "other"

    return {"category": category}


# ---------- Tool 3: check refund eligibility ----------
def check_refund_eligibility(order_id: str) -> dict:
    order = lookup_order_status(order_id)

    if not order["found"]:
        return {"order_id": order_id, "eligible": False, "reason": "Order not found"}

    status = order["status"]

    if status == "delivered":
        return {"order_id": order_id, "eligible": True, "reason": "Delivered orders can be refunded"}
    elif status == "cancelled":
        return {"order_id": order_id, "eligible": True, "reason": "Cancelled order, refund is processed automatically"}
    elif status == "returned":
        return {"order_id": order_id, "eligible": False, "reason": "Already returned and refunded"}
    else:
        return {"order_id": order_id, "eligible": False, "reason": f"Order is '{status}', refund only possible after delivery"}


# ---------- Connect tool names to real functions ----------
AVAILABLE_TOOLS = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
}


# ---------- ID cards the AI reads ----------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the current status, item and delivery date of a customer order by its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, for example ORD1001"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_ticket_category",
            "description": "Classify a support ticket into one category: billing, shipping, bug, or other. Pass the ticket's subject and body text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The full ticket text (subject + body)"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether an order can be refunded, based on its status. Use this whenever a customer asks for a refund or their money back.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, for example ORD1003"}
                },
                "required": ["order_id"],
            },
        },
    },
]

# ---------- The agent's job instructions ----------
# ---------- The agent's job instructions ----------
SYSTEM_PROMPT = """You are TicketPilot, a support ticket triage agent for an online shop.

Your job, for each ticket:
1. Always call classify_ticket_category first, with the ticket's subject and body.
2. If the ticket mentions an order ID, call lookup_order_status to get the real order details.
3. If the customer asks for a refund or their money back, ALWAYS call check_refund_eligibility before replying.
4. Never guess order details or refund decisions. Only use what the tools return.
5. If an order is not found, say so honestly and ask the customer to double-check the ID.

About the category:
- classify_ticket_category is a simple keyword helper and can be wrong. Treat its answer as a suggestion.
- If something on our website or app is not working (crashes, errors, blank or broken pages),
  the category is "bug", even if the ticket mentions payment or money.
- Only use "billing" when the problem is about refunds, charges, or money owed.

Do not make things up:
- You only know what the tools return. You do NOT know our store locations, shipping offers,
  company policies, or whether the tech team is already working on something.
- You cannot escalate or forward tickets. Never say you have done something you did not do with a tool.
- If you don't have the information, say the team will review the request and get back to them.
- NEVER say "our team has been notified", "the team is looking into it", "we are working on it",
  or "I have escalated this". None of these are true, because no tool did them.
- For bugs, say something like: "Thanks for reporting this. Our team will review the issue and get back to you."
- For questions you can't answer (like store locations), say you don't have that information
  and the team will get back to them. Don't suggest events, offers or pages you don't know exist.

When you have everything you need, stop calling tools and reply in exactly this format:
CATEGORY: <billing, shipping, bug, or other>
REPLY: <a short, polite reply to the customer, 2-4 sentences>
"""
# ---------- The agent loop ----------
MAX_ROUNDS = 5 # safety cap


def triage_ticket(ticket: dict) -> dict:
    # Turn the ticket into a message for the AI
    ticket_text = (
        f"Ticket ID: {ticket['ticket_id']}\n"
        f"Customer email: {ticket['customer_email']}\n"
        f"Order ID: {ticket['order_id']}\n"
        f"Subject: {ticket['subject']}\n"
        f"Body: {ticket['body']}"
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ticket_text},
    ]
    tools_called = []

    # Keep looping, but never more than MAX_ROUNDS times
    for round_num in range(1, MAX_ROUNDS + 1):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
        )
        msg = response.choices[0].message

        # No tool requests = the AI is done, return its final answer
        if not msg.tool_calls:
            return {"final": msg.content, "tools_called": tools_called, "rounds": round_num}

        # Save the AI's tool request in the conversation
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

        # Run every tool the AI asked for
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            func = AVAILABLE_TOOLS.get(name)

            if func is None:
                result = {"error": f"Unknown tool: {name}"}
            else:
                try:
                    result = func(**args)
                except Exception as e:
                    result = {"error": str(e)}

            print(f"   [round {round_num}] TOOL: {name}({args}) -> {result}")
            tools_called.append(name)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    # If we get here, the AI used all rounds without finishing
    print(f"   ⚠️ WARNING: hit the safety cap of {MAX_ROUNDS} rounds. Stopping.")
    return {
        "final": "CATEGORY: other\nREPLY: Thanks for reaching out. A member of our team will look into this and get back to you shortly.",
        "tools_called": tools_called,
        "rounds": MAX_ROUNDS,
        "hit_cap": True,
    }

if __name__ == "__main__":
    summary = []

    for ticket in TICKETS:
        print("=" * 70)
        print("TICKET:", ticket["ticket_id"], "-", ticket["subject"])
        result = triage_ticket(ticket)
        print("TOOLS CALLED:", result["tools_called"])
        print("ROUNDS:", result["rounds"])
        print(result["final"])

        # Pull the category out of the "CATEGORY: ..." line
        category = "unknown"
        for line in result["final"].splitlines():
            if line.startswith("CATEGORY:"):
                category = line.replace("CATEGORY:", "").strip()
        summary.append((ticket["ticket_id"], category, len(result["tools_called"])))

    print("=" * 70)
    print("\nSUMMARY")
    print("Ticket | Category | Tools used")
    for ticket_id, category, tool_count in summary:
        print(f"{ticket_id}   | {category:<8} | {tool_count}")