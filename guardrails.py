import re

VALID_CATEGORIES = ("billing", "shipping", "bug", "other")

# This reply is grounded in escalation_policy.txt: "All tickets receive a first reply within 24 hours."
SAFE_REPLY = "Thanks for reaching out. Our support team will review your ticket and reply within 24 hours."

# Matches things like "7 days", "5 to 7 business days", "7-day", "24 hours", "100 rupees", "₹49"
POLICY_CLAIM = re.compile(
    r"\d+(?:\s*(?:to|[-–‑])\s*\d+)?[\s\-–‑]*(?:business\s+)?(?:days?|hours?)\b|₹|\brupees?\b",
    re.IGNORECASE,
)


def extract_field(text: str, name: str) -> str:
    """Get the value after 'CATEGORY:', 'SOURCES:' and so on."""
    for line in (text or "").splitlines():
        if line.startswith(name + ":"):
            return line.replace(name + ":", "", 1).strip()
    return ""


def check_guardrails(final_text: str, tools_called: list, hit_cap: bool = False):
    """Return the reason to escalate to a human, or None if the answer looks fine."""
    text = final_text or ""
    searched = "search_policy_docs" in tools_called

    if hit_cap:
        return "the agent hit the safety cap"
    if not text.strip():
        return "the agent returned an empty answer"
    if not tools_called:
        return "the agent answered without calling any tool"

    category = extract_field(text, "CATEGORY").lower()
    if category not in VALID_CATEGORIES:
        return f"invalid category '{category}'"

    # Questions that are not about an order (category 'other') can only be answered from policy documents
    if category == "other" and not searched:
        return "an 'other' question was answered without searching the policy documents"

    # A refund decision needs the refund policy too (window, conditions), not just the order status
    if "check_refund_eligibility" in tools_called and not searched:
        return "a refund decision was made without searching the refund policy"

    sources = extract_field(text, "SOURCES").lower()
    if sources not in ("", "none") and not searched:
        return "it cited a policy but never searched the policy documents"

    if POLICY_CLAIM.search(text) and not searched:
        return "the reply states a rule or number but no policy search was done"

    return None