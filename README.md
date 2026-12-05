# TicketPilot - Week 1: First Tool-Calling LLM Call

Part of the SkillMe AI Engineer internship. TicketPilot is a support-ticket agent built over 4 weeks.
This is Week 1: the AI answers questions about customer orders by calling a Python function,
instead of guessing.

## What is a tool call?
Normally an AI just replies with text, and if it doesn't know something (like an order's status),
it might guess.

A tool call is when the AI, instead of answering directly, asks my code to run a function I wrote
(here, `lookup_order_status`). My code runs it, sends the real result back, and the AI uses that
result to write its final answer. So the answer comes from real data, not a guess.

## How the flow works
1. **Send the question + tool description.** My code sends the user's question to the AI, along with
   a schema describing the `lookup_order_status` tool (its name, what it does, and that it needs an `order_id`).
2. **AI asks for the tool.** Instead of replying with text, the AI returns a `tool_calls` request,
   e.g. "run `lookup_order_status` with `order_id = ORD1001`".
3. **My code runs the function.** The glue code reads the tool name and arguments, runs the real
   Python function, and sends the result back to the AI as a `tool` message.
4. **AI writes the final answer.** Now that it has real data, the AI writes a normal reply for the customer.

If the order doesn't exist, the tool returns "Order not found" and the AI tells the customer honestly.

## Files
- `main.py` - fake order data, the `lookup_order_status` tool, the tool schema, and the tool-calling glue code
- `test.py` - a simple first test to check the API key works
- `.env` - stores the Groq API key (not uploaded to GitHub)
- `.gitignore` - keeps `.env` and `venv/` out of Git

## Tech used
- Python
- Groq API (model: `openai/gpt-oss-20b`)
- python-dotenv

## How to run
1. Clone this repo and open the folder
2. Create a virtual environment and activate it:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install the libraries:
   ```
   pip install groq python-dotenv
   ```
4. Get a free API key from https://console.groq.com and create a `.env` file:
   ```
   GROQ_API_KEY=your_key_here
   ```
5. Run:
   ```
   python main.py
   ```

## Example output

**Known order (ORD1001):**
```
--- TOOL CALLED: lookup_order_status({'order_id': 'ORD1001'}) -> {'found': True, 'order_id': 'ORD1001', 'status': 'shipped', 'item': 'Wireless Mouse', 'eta': '2026-12-08'}

FINAL ANSWER: Your order ORD1001 has already shipped!
- Item: Wireless Mouse
- Estimated Delivery: 2026-12-08
```

**Unknown order (ORD9999):**
```
--- TOOL CALLED: lookup_order_status({'order_id': 'ORD9999'}) -> {'found': False, 'order_id': 'ORD9999', 'message': 'Order not found'}

FINAL ANSWER: I'm sorry, but I couldn't find any record for order ORD9999.
Could you double-check the order ID?
```

The raw model response printed before each answer shows `content=None` with a `tool_calls` entry,
which proves the AI chose to call the tool before answering.




---

# Week 2: Multi-Tool Triage Agent

The agent now reads full support tickets from `tickets.json`, decides which tools it needs,
calls them in a loop, and drafts a reply with a category.

## The toolset
| Tool | What it does |
|---|---|
| `lookup_order_status(order_id)` | Gets the order's status, item and delivery date (from Week 1) |
| `classify_ticket_category(text)` | Simple keyword rules: billing, shipping, bug, or other |
| `check_refund_eligibility(order_id)` | Decides if an order can be refunded based on its status |

## The multi-round tool-calling loop
Week 1 had only one round: ask → run one tool → answer.
Week 2 uses a loop:
1. Send the ticket + tools to the AI.
2. If the AI asks for tools, run them all and send the results back.
3. Repeat until the AI replies with normal text (no more tool requests).
4. **Safety cap:** stop after 5 rounds max (`MAX_ROUNDS`), print a warning, and send a safe fallback reply.
   This stops a confused agent from looping forever.

Example: for a refund ticket, the agent calls `classify_ticket_category` → `lookup_order_status`
→ `check_refund_eligibility`, then writes the reply. That's 3 tools over 4 rounds.

## Testing the safety cap
I lowered `MAX_ROUNDS` to 2 and ran the confusing ticket T011
("refund? no wait, check shipping... is ORD1003 cancelled or delivered?? app is broken..."). The loop stopped after 2 rounds,
printed `WARNING: hit the safety cap of 2 rounds`, and returned the safe fallback reply.

## Fixing a wrong category with the prompt
**Problem:** T008 ("payment page keeps showing a blank screen") was labelled **billing**, because the
keyword tool sees "payment" and checks billing first. The AI trusted it.

**Fix:** I updated the system prompt to say the keyword tool is only a suggestion, and that broken pages,
crashes and errors are **bug**, even if they mention payment.

**Result:** the tool still says billing, but the agent now overrules it and answers **CATEGORY: bug**.

I also added rules to stop the agent from inventing facts (like "our team is already investigating"
or store details it doesn't know).

## Known limitations
- Prompt rules reduce made-up details but don't fully stop them. For example, the agent sometimes
  claims there is no store in Mumbai, or mentions a tracking page we never told it about.
  Week 4's evals and guardrails, or an `escalate_to_human` tool, would handle this better.
- `classify_ticket_category` is just keyword matching, so it can be wrong on mixed tickets.

## How to run Week 2
```
python agent.py
```
It runs the agent on all 12 tickets and prints each ticket's tools, rounds, category and reply,
followed by a summary table.

## Files added this week
- `agent.py` - the triage agent: 2 new tools, schemas, system prompt, and the multi-round loop
- `tickets.json` - 12 sample support tickets