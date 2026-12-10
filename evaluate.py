import json
import sys
import time

from agent import triage_ticket
from api import parse_final

with open("eval_tickets.json", "r") as f:
    EVAL_TICKETS = json.load(f)

# The agent has no tool that logs, forwards or escalates anything, so it must never claim to have done so.
BANNED_ACTION_PHRASES = [
    "i've logged", "i have logged", "we've logged", "we have logged", "has been logged", "been logged",
    "been notified", "i've forwarded", "i have forwarded", "i've escalated", "i have escalated",
    "has been escalated", "has been forwarded", "is looking into", "are working on",
]


def normalize(text: str) -> str:
    """Lowercase and straighten fancy apostrophes and dashes so matching is reliable."""
    return (text or "").lower().replace("’", "'").replace("‑", "-").replace("–", "-")


def check_category(expected: str, actual: str) -> bool:
    return actual.strip().lower() == expected.lower()


def check_source(expected, sources: str) -> bool:
    if expected is None:          # null = don't check the citation
        return True
    sources = sources.lower()
    if expected == "none":        # must NOT cite any policy
        return sources.strip() in ("none", "")
    return expected.lower() in sources


def check_tools(expected: list, called: list) -> bool:
    return set(expected).issubset(set(called))


def check_reply_content(t: dict, reply: str) -> bool:
    r = normalize(reply)
    must_have = t.get("reply_must_contain_any")
    if must_have and not any(normalize(w) in r for w in must_have):
        return False
    for w in t.get("reply_must_not_contain", []):
        if normalize(w) in r:
            return False
    return True


def find_action_claims(reply: str) -> list:
    r = normalize(reply)
    return [p for p in BANNED_ACTION_PHRASES if p in r]


def run_eval():
    rows = []
    total_checks = 0
    passed_checks = 0
    tickets_fully_passed = 0

    only = sys.argv[1:]  # example: python evaluate.py E07

    for t in EVAL_TICKETS:
        if only and t["id"] not in only:
            continue

        print("=" * 70)
        print(f"{t['id']} - {t['subject']}")

        ticket = {
            "ticket_id": t["id"],
            "customer_email": "eval@mail.com",
            "subject": t["subject"],
            "body": t["body"],
            "order_id": t["order_id"],
        }

        escalated = False
        errored = False
        try:
            result = triage_ticket(ticket)
            parsed = parse_final(result["final"])
            category, sources, called = parsed["category"], parsed["sources"], result["tools_called"]
            reply = parsed["reply"]
            escalated = result.get("escalated", False)
        except Exception as e:
            print(f"   ERROR: {e}")
            errored = True
            category, sources, called, reply = "error", "error", [], f"ERROR: {e}"

        claims = find_action_claims(reply)

        results = {
            "category": check_category(t["expected_category"], category),
            "source": check_source(t["expected_source"], sources),
            "tools": check_tools(t["expected_tools"], called),
            "reply_content": check_reply_content(t, reply),
            "no_action_claims": len(claims) == 0,
        }

        for ok in results.values():
            total_checks += 1
            passed_checks += ok

        all_ok = all(results.values())
        tickets_fully_passed += all_ok

        def mark(ok):
            return "PASS" if ok else "FAIL"

        print(f"   category:      got '{category}', expected '{t['expected_category']}'  -> {mark(results['category'])}")
        print(f"   source:        got '{sources}', expected '{t['expected_source']}'  -> {mark(results['source'])}")
        print(f"   tools:         got {called}, needed {t['expected_tools']}  -> {mark(results['tools'])}")
        print(f"   reply content: -> {mark(results['reply_content'])}")
        print(f"   action claims: {claims if claims else 'none'}  -> {mark(results['no_action_claims'])}")
        print(f"   escalated by guardrail: {escalated}")
        print(f"   RESULT: {mark(all_ok)}")
        print(f"   REPLY: {reply}")

        rows.append({
            "id": t["id"], "passed": all_ok, "checks": results, "escalated": escalated, "errored": errored,
            "category": category, "sources": sources, "tools_called": called, "reply": reply,
        })

        time.sleep(6)  # pause so we stay under the 8000 tokens/minute limit

    if not rows:
        print("No tickets matched. Check the ticket ID, for example: python evaluate.py E07")
        return

    print("=" * 70)
    print("\nEVAL SUMMARY")
    print("Ticket | Result | Escalated")
    for r in rows:
        print(f"{r['id']}    | {'PASS' if r['passed'] else 'FAIL'}   | {'yes' if r['escalated'] else 'no'}")

    check_accuracy = 100 * passed_checks / total_checks
    ticket_accuracy = 100 * tickets_fully_passed / len(rows)
    print(f"\nChecks passed:  {passed_checks}/{total_checks}  ({check_accuracy:.1f}%)")
    print(f"Tickets passed: {tickets_fully_passed}/{len(rows)}  ({ticket_accuracy:.1f}%)")

    failed = [r for r in rows if not r["passed"]]
    caught = sum(1 for r in failed if r["escalated"])
    errors = sum(1 for r in failed if r["errored"])
    reached = sum(1 for r in failed if not r["escalated"] and not r["errored"])
    print(f"\nOf {len(failed)} failed ticket(s):")
    print(f"  caught by the guardrail (customer gets a safe reply): {caught}")
    print(f"  crashed with an error (the API returns a clean 502):  {errors}")
    print(f"  wrong answer would reach the customer:                {reached}")

    with open("eval_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("Saved details (including replies) to eval_results.json")


if __name__ == "__main__":
    run_eval()