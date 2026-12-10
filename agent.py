import json
import os

from dotenv import load_dotenv
from groq import BadRequestError, Groq
from guardrails import SAFE_REPLY, VALID_CATEGORIES, check_guardrails, extract_field
from main import ORDERS, lookup_order_status
from rag import search_policy_docs

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=6)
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
    "search_policy_docs": search_policy_docs,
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
    {
        "type": "function",
        "function": {
            "name": "search_policy_docs",
            "description": "Search the company policy documents (refunds, returns, shipping, billing, escalation) and return the most relevant policy passages. Use this before stating any rule, deadline, fee or time limit. It always returns the closest passages, even if none of them answers the question, so read them carefully.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A short question or topic, for example 'refund time limit for damaged items'"},
                    "top_k": {"type": "integer", "description": "How many passages to return (default 3)"},
                },
                "required": ["query"],
            },
        },
    },
]


# ---------- The agent's job instructions ----------
SYSTEM_PROMPT = """You are TicketPilot, a support ticket triage agent for an online shop.

Your job, for each ticket:
1. Always call classify_ticket_category first, with the ticket's subject and body.
2. If the ticket mentions an order ID, call lookup_order_status to get the real order details.
3. If the customer asks for a refund or their money back, ALWAYS call check_refund_eligibility, and ALSO call
   search_policy_docs (for example "refund window and conditions") before replying. The order status alone is not
   enough: the refund window and conditions are only in the policy documents.
4. Never guess order details or refund decisions. Only use what the tools return.
5. If an order is not found, say so honestly and ask the customer to double-check the ID.
6. You MUST call at least one tool before replying. Never answer from memory.
7. If the customer says they were charged twice, charged wrongly, or a payment failed, call search_policy_docs
   (for example with the query "duplicate charges") before replying, and cite billing_policy.txt in SOURCES.
8. If the customer asks whether we sell, offer, stock or provide something (gift cards, products, a warranty,
   discounts, services, a store), call search_policy_docs first. NEVER say "yes, we do" or describe how to buy or use
   something unless a returned passage clearly says so. If no passage covers it, reply that you can't confirm it
   and the team will review the question. Do not guess what an online shop usually offers.

Using company policy (very important):
- Before your reply mentions ANY rule, deadline, time limit, fee, or "how long it takes", call search_policy_docs first.
  This includes refund windows, refund timing, return rules, delivery times, shipping fees and billing rules.
- Use top_k of 5 so you see enough passages.
- If the customer asks about SEVERAL things (for example whether we deliver somewhere AND what it costs),
  make a separate search for each thing. For "do you deliver to X?", search "delivery area".
- Only state a policy rule if it appears in the passages that search_policy_docs returned. Use those exact numbers.
  Quote the numbers as written. Do not add numbers together or work out new ones.
- Never say "we can" or "yes" unless a passage clearly says so. Not finding a restriction is NOT the same as permission.
- The search always returns the closest passages even when none of them answers the question.
  Read them. If they do not clearly answer what the customer asked, do NOT invent a rule.
  Say: "I can't confirm that right now. Our team will review your question and get back to you."
- Never use general knowledge about how other shops work. Our policy is only what the passages say.

Delivery time:
- When asked how long delivery takes, use only the numbers that appear in the passages. If a passage gives a total
  estimate, quote it as written. Otherwise give each number separately, exactly as written, for example
  "3 to 5 business days after the order is shipped" and "shipped within 2 business days".
- If no passage gives a total, do NOT add numbers together yourself.

About the category:
- classify_ticket_category is a simple keyword helper and can be wrong. Treat its answer as a suggestion.
- If something on our website or app is not working (crashes, errors, blank or broken pages),
  the category is "bug", even if the ticket mentions payment or money.
- Only use "billing" when the problem is about refunds, charges, or money owed.

Bug reports:
- For any bug, call search_policy_docs with the query "bug reports response time".
- Then reply using this wording: "Thanks for reporting this. Our support team reviews bug reports and replies
  within 2 business days." Do not say the bug has been logged, noted, recorded or passed on.
- Cite escalation_policy.txt in SOURCES.

Do not make things up:
- You only know what the tools return. You do NOT know our store locations, company offers,
  or whether anyone is already working on something.
- You cannot log, escalate or forward tickets. Never say you have done something you did not do with a tool.
- NEVER say "our team has been notified", "I have forwarded this", "I have logged this", "we've logged this",
  "it has been logged", "I have escalated this", "the team is aware", "the team is looking into it"
  or "we are working on it". Only describe what the policy says WILL happen.

When you have everything you need, stop calling tools and reply in exactly this format:
CATEGORY: <billing, shipping, bug, or other>
REPLY: <a short, polite reply to the customer, 2-4 sentences>
SOURCES: <only the policy files whose passages you actually used in the reply, like refund_policy.txt, or "none">

Rules for SOURCES:
- List a file only if your reply uses a fact from it. Searching a file does not count.
- If you replied that you can't confirm something, SOURCES must be "none".
"""

# ---------- The agent loop ----------
MAX_ROUNDS = 8  # safety cap


def call_model(messages: list):
    """Call the model. Sometimes it produces output Groq cannot parse (a 400 error), so try again a few times."""
    last_error = None
    for attempt in range(1, 4):
        try:
            return client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
            )
        except BadRequestError as e:
            if "output_parse_failed" not in str(e):
                raise  # a different kind of 400 error, so do not hide it
            last_error = e
            print(f"   [retry {attempt}/3] the model output could not be parsed, trying again")
    raise last_error


def run_agent(ticket: dict) -> dict:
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
        response = call_model(messages)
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

            print(f"   [round {round_num}] TOOL: {name}({args}) -> {str(result)[:400]}")
            tools_called.append(name)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    # If we get here, the AI used all rounds without finishing
    print(f"   ⚠️ WARNING: hit the safety cap of {MAX_ROUNDS} rounds. Stopping.")
    return {
        "final": "CATEGORY: other\nREPLY: Thanks for reaching out. A member of our team will look into this and get back to you shortly.\nSOURCES: none",
        "tools_called": tools_called,
        "rounds": MAX_ROUNDS,
        "hit_cap": True,
    }


# ---------- The guardrail wrapper ----------
def triage_ticket(ticket: dict) -> dict:
    """Run the agent, then apply the safety guardrails to its answer."""
    result = run_agent(ticket)

    reason = check_guardrails(result["final"], result["tools_called"], result.get("hit_cap", False))
    result["escalated"] = reason is not None
    result["escalation_reason"] = reason

    if reason:
        print(f"   🚨 GUARDRAIL: escalating to a human. Reason: {reason}")
        category = extract_field(result["final"], "CATEGORY").lower()
        if category not in VALID_CATEGORIES:
            category = "other"
        result["final"] = f"CATEGORY: {category}\nREPLY: {SAFE_REPLY}\nSOURCES: none"

    return result


if __name__ == "__main__":
    summary = []

    for ticket in TICKETS:
        print("=" * 70)
        print("TICKET:", ticket["ticket_id"], "-", ticket["subject"])
        result = triage_ticket(ticket)
        print("TOOLS CALLED:", result["tools_called"])
        print("ROUNDS:", result["rounds"])
        print(result["final"])

        category = "unknown"
        for line in result["final"].splitlines():
            if line.startswith("CATEGORY:"):
                category = line.replace("CATEGORY:", "").strip()

        used_search = "yes" if "search_policy_docs" in result["tools_called"] else "no"
        escalated = "yes" if result["escalated"] else "no"
        summary.append((ticket["ticket_id"], category, len(result["tools_called"]), used_search, escalated))

    print("=" * 70)
    print("\nSUMMARY")
    print("Ticket | Category | Tools | Policy search | Escalated")
    for ticket_id, category, tool_count, used_search, escalated in summary:
        print(f"{ticket_id}   | {category:<8} | {tool_count}     | {used_search:<13} | {escalated}")