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



---

# Week 3: RAG for Policy-Grounded Replies

The agent now answers from a real policy knowledge base instead of guessing.
Retrieval is a tool the agent chooses to call, inside the same multi-round tool-calling loop from Week 2.

## The policy knowledge base
5 short policy files in `policies/`: refunds, returns, shipping, billing and escalation.
Each file has concrete rules (7 day refund window, 100 rupee return fee, 3 to 5 day delivery, India only, and so on).

## How retrieval works (`rag.py`)
1. **Chunk:** each policy file is split into paragraphs, and every chunk keeps its file title for context (22 chunks in total).
2. **Embed:** each chunk is turned into a 768-number vector with Gemini's `gemini-embedding-001`.
3. **Cache:** vectors are saved in `embeddings_cache.json`, keyed by a SHA-256 hash of the chunk text.
   On later runs only new or edited chunks are embedded (`embedded 0 new chunks, reused 22 from cache`).
4. **Search:** `search_policy_docs(query, top_k)` embeds the question and returns the closest chunks by cosine similarity,
   each with its source file and score.

## How it fits the agent loop
`search_policy_docs` is the 4th tool next to `lookup_order_status`, `classify_ticket_category` and `check_refund_eligibility`.
The system prompt tells the agent to call it before stating any rule, deadline, fee or time limit,
and to reply in this format:
```
CATEGORY: ...
REPLY: ...
SOURCES: refund_policy.txt   (or "none")
```
So every policy claim is traceable to a file.

## Handling policies that don't exist
Search always returns the closest chunks, even when nothing is relevant (a "warranty" question scored 0.59, close to real matches at 0.67),
so a score cutoff doesn't work. Instead the prompt tells the agent to read the passages and say
"I can't confirm that right now" if they don't clearly answer the question.
Tested with a warranty ticket (T013) and a physical store ticket (T009): neither invented a rule.

## Bug found and fixed: T014 (shipping to Dubai)
**Problem:** the agent said "We can ship to Dubai". My search "shipping cost Dubai" matched the shipping *fees* chunk,
and the *delivery area* chunk ("We deliver only within India") was not retrieved. The model then assumed the answer.
Both retrieval and generation were at fault.

**Fix:** I updated the prompt so that the agent makes a separate search for each question
(for example "delivery area"), uses `top_k` 5, and never treats "no restriction found" as permission.

**Result:** the agent now replies that we deliver only within India, citing `shipping_policy.txt`.
I also made the agent look up the real bug-report rule from `escalation_policy.txt` (a reply within 2 business days)
instead of claiming "the team has been notified".

## Known limitations
- The agent sometimes says "I've logged this" or "I will initiate the refund", but it has no tool that does these things.
  A real `escalate_to_human` tool or Week 4 guardrails would fix this.
- In one run T011 said a refund can be requested "at any time", which contradicts the 7 day window. Prompts reduce but don't remove mistakes.
- Retrieval can miss the key chunk, and results vary a little between runs. Week 4's eval set should measure this.
- `classify_ticket_category` is still simple keyword matching.

## How to run Week 3
1. Install: `pip install groq python-dotenv google-genai numpy`
2. Add both keys to `.env`:
   ```
   GROQ_API_KEY=your_groq_key
   GEMINI_API_KEY=your_gemini_key
   ```
3. Run:
   ```
   python rag.py      # tests retrieval
   python agent.py    # runs the agent on all 14 tickets
   ```

## Files added this week
- `rag.py` - chunking, embeddings, cache and `search_policy_docs`
- `policies/` - the 5 policy documents
- `embeddings_cache.json` - cached vectors
- `agent.py` - updated with the 4th tool, new prompt and the `SOURCES:` line
- `tickets.json` - now 14 tickets (T013 and T014 test missing policies)



---

# Week 4: API, Evals and Guardrails

The triage agent is now a small HTTP service with input validation, safe error handling, request logging,
an evaluation suite and a guardrail that escalates answers that look ungrounded.

## The API (`api.py`, FastAPI)
- `POST /triage` takes a ticket (`subject` and `body` required, plus optional `ticket_id`, `customer_email`, `order_id`)
  and returns `category`, `reply`, `sources`, `tools_called`, `rounds`, `escalated` and `escalation_reason`.
- `GET /health` returns `{"status": "ok"}`.
- **Validation:** an empty or whitespace-only subject/body, a missing field, or text over 2000 characters returns a clean `422`.
- **Safe failure:** if the agent or the model API fails, the endpoint returns a `502` with a plain message. The real error goes to the log only.
- **Logging:** every request writes one line (time, ticket ID, category, tools, rounds, escalated) to `triage.log`.
- The API calls the same `triage_ticket()` function that `evaluate.py` uses, so the eval tests the real code path.

## Guardrails (`guardrails.py`)
The agent's answer is replaced by a safe reply ("our support team will review your ticket and reply within 24 hours",
taken from `escalation_policy.txt`) and marked `escalated: true` when:
1. it hit the round cap
2. it returned an empty answer
3. it called no tool at all
4. its category is not billing, shipping, bug or other
5. it answered an "other" question without searching the policy documents
6. it made a refund decision without searching the refund policy
7. it cited a policy, or stated a rule or number (days, hours, rupees), without searching the policy documents

Tested without any model calls in `test_guardrails.py` (9 cases), and end to end by lowering `MAX_ROUNDS` to 2:
the confusing ticket came back with `escalated: true, escalation_reason: "the agent hit the safety cap"`.
In the final eval run the guardrail also caught a real mistake: for E06 the agent answered without calling any tool,
and the customer got the safe reply instead.

## Evaluation (`evaluate.py`, `eval_tickets.json`)
12 tickets, 5 checks each (60 checks): correct category, correct policy file cited (or none when no policy exists),
required tools called, reply contains the expected facts and avoids forbidden ones,
and no false claims that the agent logged or escalated something.
It reports an overall percentage and saves every reply to `eval_results.json` so failures can be read by hand.
Run one ticket with `python evaluate.py E07`.

### Results
| Run | Checks | Tickets | What failed |
|---|---|---|---|
| First version of the eval (3 checks per ticket) | 36/36 (100%) | 12/12 | nothing flagged, but reading the replies showed an invented "yes, we sell gift cards" |
| Strict eval, first run | 56/60 (93.3%) | 10/12 | E02 skipped the policy search, E08 added numbers itself |
| Strict eval, middle run | 55/60 (91.7%) | 10/12 | E02 hit a model output parse error, E08 added numbers |
| Strict eval, latest run | 57/60 (95.0%) | 11/12 | E06 answered with no tools, so the guardrail escalated it |

Scores move by a check or two between runs because the model is not deterministic.

### Failures found and fixed
- **Rate limits (429):** the eval crashed on one ticket. Fixed with client retries and a pause between tickets.
- **Zero-tool answers (E07):** the agent answered a billing question from memory. Added a prompt rule that a tool must be called, plus a guardrail.
- **Invented offers (gift cards):** the reply said "yes, we sell gift cards". Added a prompt rule for "do you sell/offer X" questions and a guardrail for "other" tickets answered without a policy search. A 100% score had hidden this until I added checks on the reply text.
- **Refund decision without the policy (E02):** the reply never mentioned the 7 day window. The refund rule now also requires a policy search, and the guardrail enforces it.
- **Made-up totals (E08):** the model added "2 days to ship" and "3 to 5 days delivery" into "5 to 7 days". Added a prompt section on delivery time and a check that the reply does not contain the invented number.
- **Model output parse error (400):** the model API sometimes rejects its own output. `call_model()` retries up to 3 times.

## Known limitations
- The eval set is small (12 tickets) and I tuned the prompt after reading these same tickets, so the scores are optimistic for unseen tickets.
- The eval checks keywords and tool use, not meaning. A reply can pass and still be subtly wrong.
- The guardrail checks the process (did it search?) and not the truth of the reply.
- Escalation returns a generic safe reply. There is no real human handoff tool, ticket queue or notification.
- No authentication or rate limiting on the API, and logging is a plain text file.
- `classify_ticket_category` is still simple keyword matching.

## How to run Week 4
1. Install: `pip install groq python-dotenv google-genai numpy fastapi uvicorn`
2. `.env` needs `GROQ_API_KEY` and `GEMINI_API_KEY`
3. Start the API: `uvicorn api:app --reload`, then open http://127.0.0.1:8000/docs to try `POST /triage`
4. Run the eval: `python evaluate.py` (takes a few minutes because of rate limits)
5. Run the guardrail tests: `python test_guardrails.py`

## Files added this week
- `api.py` - FastAPI service, validation, error handling, logging
- `guardrails.py` - rules that escalate ungrounded answers
- `evaluate.py`, `eval_tickets.json` - evaluation suite
- `test_guardrails.py` - tests for the guardrail rules
- `agent.py` - now has `call_model` retries, `run_agent` and the `triage_ticket` guardrail wrapper