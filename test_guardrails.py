from guardrails import check_guardrails

OK = "CATEGORY: billing\nREPLY: Your refund will arrive within 5 to 7 business days.\nSOURCES: refund_policy.txt"
ORDER_ONLY = "CATEGORY: shipping\nREPLY: Your order has shipped and arrives on 2026-12-08.\nSOURCES: none"
OTHER_GUESS = "CATEGORY: other\nREPLY: Yes, we sell gift cards.\nSOURCES: none"
REFUND_NO_NUMBER = "CATEGORY: billing\nREPLY: You are eligible for a full refund.\nSOURCES: none"

tests = [
    ("zero tools called",             check_guardrails(OK, []),                                                   True),
    ("rule stated, no policy search", check_guardrails(OK, ["classify_ticket_category"]),                         True),
    ("rule stated, policy searched",  check_guardrails(OK, ["classify_ticket_category", "search_policy_docs"]),   False),
    ("plain order status reply",      check_guardrails(ORDER_ONLY, ["lookup_order_status"]),                      False),
    ("safety cap hit",                check_guardrails(OK, ["search_policy_docs"], hit_cap=True),                 True),
    ("invalid category",              check_guardrails("CATEGORY: weird\nREPLY: Hi.\nSOURCES: none", ["classify_ticket_category"]), True),
    ("other question, no search",     check_guardrails(OTHER_GUESS, ["classify_ticket_category"]),                True),
    ("refund checked, no policy",     check_guardrails(REFUND_NO_NUMBER, ["classify_ticket_category", "lookup_order_status", "check_refund_eligibility"]), True),
    ("refund checked and searched",   check_guardrails(REFUND_NO_NUMBER, ["lookup_order_status", "check_refund_eligibility", "search_policy_docs"]), False),
]

failed = 0
for name, reason, should_escalate in tests:
    escalated = reason is not None
    ok = escalated == should_escalate
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'} | {name:<32} | escalate={escalated} | {reason}")

print(f"\n{len(tests) - failed}/{len(tests)} guardrail tests passed")