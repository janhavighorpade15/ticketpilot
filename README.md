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