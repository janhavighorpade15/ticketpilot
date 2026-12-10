import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from agent import triage_ticket

app = FastAPI(title="TicketPilot")

MAX_TEXT_LENGTH = 2000

# ---------- Logging: one line per request, written to triage.log ----------
logger = logging.getLogger("ticketpilot")
logger.setLevel(logging.INFO)
if not logger.handlers:
    file_handler = logging.FileHandler("triage.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    logger.addHandler(file_handler)


class Ticket(BaseModel):
    ticket_id: str = "UNKNOWN"
    customer_email: str = "unknown@mail.com"
    subject: str
    body: str
    order_id: str | None = None

    @field_validator("subject", "body")
    @classmethod
    def check_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        if len(value) > MAX_TEXT_LENGTH:
            raise ValueError(f"must be at most {MAX_TEXT_LENGTH} characters")
        return value.strip()


def parse_final(text: str) -> dict:
    """Turn the agent's 'CATEGORY / REPLY / SOURCES' text into separate fields."""
    category = "other"
    sources = "none"
    reply_lines = []
    in_reply = False

    for line in (text or "").splitlines():
        if line.startswith("CATEGORY:"):
            category = line.replace("CATEGORY:", "").strip()
            in_reply = False
        elif line.startswith("REPLY:"):
            reply_lines.append(line.replace("REPLY:", "").strip())
            in_reply = True
        elif line.startswith("SOURCES:"):
            sources = line.replace("SOURCES:", "").strip()
            in_reply = False
        elif in_reply:
            reply_lines.append(line.strip())

    return {"category": category, "reply": " ".join(reply_lines).strip(), "sources": sources}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/triage")
def triage(ticket: Ticket):
    try:
        result = triage_ticket(ticket.model_dump())
    except Exception as e:
        # Log the real error, but send the customer a clean message
        logger.info(f"ticket={ticket.ticket_id} | status=ERROR | error={e}")
        print(f"[error] triage failed for {ticket.ticket_id}: {e}")
        raise HTTPException(
            status_code=502,
            detail="The triage agent could not process this ticket right now. Please try again later.",
        )

    parsed = parse_final(result["final"])

    logger.info(
        f"ticket={ticket.ticket_id} | category={parsed['category']} | "
        f"tools={result['tools_called']} | rounds={result['rounds']} | "
        f"escalated={result.get('escalated', False)} | reason={result.get('escalation_reason')}"
    )

    return {
        "ticket_id": ticket.ticket_id,
        "category": parsed["category"],
        "reply": parsed["reply"],
        "sources": parsed["sources"],
        "tools_called": result["tools_called"],
        "rounds": result["rounds"],
        "escalated": result.get("escalated", False),
        "escalation_reason": result.get("escalation_reason"),
    }