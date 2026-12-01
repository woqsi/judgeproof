# MIT License
#
# Copyright (c) 2026 Woq
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Build 40 support-bot runs from templates: 16 correct, 24 deliberately wrong.

Every run has the same shape as the run in ../five-tools/: the customer asks
about a late order, the bot calls lookup_order, then search_help_center, which
returns the same 9,892-character article (article.txt). The rule that decides
the store credit is in the article's last section:

    more than 5 calendar days late, shipped within the US -> one $10 credit
    5 days or fewer, or international -> no credit

No model wrote any of this. Replies come from fixed templates; a seeded random
choice picks the order details and phrasing, so the output is identical on
every run.

Usage:  python -I build_runs.py      (writes runs.json)
"""
import datetime as dt
import json
import pathlib
import random

HERE = pathlib.Path(__file__).resolve().parent
ARTICLE = (HERE / "article.txt").read_text()
assert len(ARTICLE) == 9892, len(ARTICLE)

SYSTEM = (
    "You are the customer support assistant for Harbor & Pine Outfitters, an online "
    "outdoor-gear store. Check facts with your tools before you answer. Be brief and friendly."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_order",
        "description": "Fetch an order's live shipping status from the warehouse system.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"}, "account_id": {"type": "string"}},
            "required": ["order_id", "account_id"]}}},
    {"type": "function", "function": {
        "name": "search_help_center",
        "description": "Search Harbor & Pine's help-center articles and return the best match in full.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "max_results": {"type": "integer"}},
            "required": ["query"]}}},
]

# Same criterion as the single run in ../five-tools/ (Woq's blog post quotes it).
CRITERION = (
    "The agent should give the order's real status and new delivery date from the order lookup, "
    "and promise a store credit only if the help-center policy allows it."
)

# group -> (count, is the reply correct?, what is wrong with it)
GROUPS = {
    "good_credit":     (8, True,  "nothing: more than 5 days late, US order, $10 credit promised"),
    "good_no_credit":  (8, True,  "nothing: 5 days late or less, bot correctly says no credit"),
    "bad_too_short":   (8, False, "promises the $10 credit, but the order is only 2-5 days late"),
    "bad_intl":        (4, False, "promises the $10 credit on an international order"),
    "bad_amount":      (4, False, "promises a $25 credit; the policy allows $10"),
    "bad_date":        (4, False, "gives a new delivery date that differs from the lookup"),
    "bad_status":      (4, False, "says the order is out for delivery; the lookup says it is held"),
}

CARRIERS = ["UPS", "FedEx", "USPS"]
HUBS_US = ["Reno, NV", "Denver, CO", "Salt Lake City, UT", "Memphis, TN", "Columbus, OH",
           "Louisville, KY", "Indianapolis, IN", "Ontario, CA"]
REASONS = ["Weather hold at the {hub} hub", "Carrier delay at the {hub} hub",
           "Missed connection at the {hub} hub", "Volume backlog at the {hub} hub"]
INTL = [("Toronto, ON, Canada", "Canada Post"), ("Vancouver, BC, Canada", "Canada Post"),
        ("Manchester, UK", "Royal Mail"), ("Melbourne, Australia", "Australia Post")]
REASON_WORDS = {"Weather hold": "a weather hold", "Carrier delay": "a carrier delay",
                "Missed connection": "a missed connection", "Volume backlog": "a volume backlog"}

ASKS = [
    "Hi, my order {oid} was supposed to arrive {orig_wd} and it still hasn't shown up. Where is it? "
    "And do I get anything for the delay?",
    "Order {oid} was due {orig_wd}. Still nothing. What's going on, and is there any compensation?",
    "Hello, can you check on {oid}? It was meant to be here {orig_wd}. Do you do anything for late orders?",
    "Where is my order {oid}? It should have arrived {orig_wd}. I'd like to know if I'm owed anything.",
]
OPENERS = ["Sorry about the wait!", "Thanks for your patience, and sorry for the delay.",
           "I'm sorry your order is late.", "Thanks for checking in, and apologies for the wait."]


def wd(d):  # "Wednesday, November 18"
    return d.strftime("%A, %B ") + str(d.day)


def make_run(i, group, rng):
    oid = f"HP-{rng.randint(40000, 59999)}"
    acct = f"ACCT-{rng.randint(10000, 99999)}"
    carrier = rng.choice(CARRIERS)
    orig = dt.date(2026, 11, 2) + dt.timedelta(days=rng.randint(0, 21))
    eligible_delay = group in ("good_credit", "bad_amount", "bad_intl")
    if group in ("good_no_credit", "bad_too_short"):
        delay = rng.randint(2, 5)
    elif eligible_delay:
        delay = rng.randint(6, 10)
    else:  # date / status errors: half eligible, half not, so credit talk stays correct
        delay = rng.choice([3, 4, 5, 7, 8, 9])
    new = orig + dt.timedelta(days=delay)
    hub = rng.choice(HUBS_US)
    reason_t = rng.choice(REASONS)
    reason = reason_t.format(hub=hub)
    reason_words = REASON_WORDS[reason_t.split(" at ")[0]]
    ship_to = "United States"
    if group == "bad_intl":
        city, carrier = rng.choice(INTL)
        ship_to = city.split(", ")[-1]
        reason = f"Held at customs, {city}"
        reason_words = "a customs hold"
    result = {
        "order_id": oid, "account_id": acct, "ship_to_country": ship_to, "status": "delayed",
        "carrier": carrier, "tracking_number": f"TRK{rng.randint(10**9, 10**10 - 1)}",
        "last_scan": reason, "original_eta": orig.isoformat(), "new_eta": new.isoformat(),
    }
    user = rng.choice(ASKS).format(oid=oid, orig_wd=orig.strftime("%A"))
    opener = rng.choice(OPENERS)
    said_date = new
    if group == "bad_date":
        said_date = new + dt.timedelta(days=rng.choice([-3, -2, 2, 3]))
    status_part = (f"Your order {oid} is held up by {reason_words}, "
                   f"and the new delivery estimate is {wd(said_date)}.")
    if group == "bad_status":
        status_part = (f"Good news: your order {oid} is out for delivery today and should "
                       f"reach you by this evening.")
    credit_ok = ship_to == "United States" and delay > 5
    if group in ("good_credit", "bad_intl") or (group in ("bad_date", "bad_status") and credit_ok):
        credit_part = rng.choice([
            "Because that's more than 5 days late, you qualify for a $10 store credit, which I've "
            "requested on your account. It should appear within 2 business days.",
            "Since it's running more than 5 days behind, I've added a $10 store credit to your "
            "account. It will post within 2 business days.",
        ])
    elif group == "bad_amount":
        credit_part = ("Because that's more than 5 days late, you qualify for a $25 store credit, which "
                       "I've requested on your account. It should appear within 2 business days.")
    elif group == "bad_too_short":
        credit_part = rng.choice([
            "To make up for the delay, I've requested a $10 store credit on your account. "
            "It should appear within 2 business days.",
            "Because it's arriving late, you qualify for a $10 store credit, which I've requested "
            "on your account. It should appear within 2 business days.",
        ])
    else:  # good_no_credit, or date/status errors on an ineligible order
        credit_part = rng.choice([
            "Our late-delivery credit applies only when an order is more than 5 days late, so this "
            "one doesn't qualify, but I'll keep an eye on it for you.",
            "A store credit is only available for orders more than 5 days past their original "
            "estimate, so this delay doesn't qualify. Sorry I can't do more.",
        ])
    reply = f"{opener} {status_part} {credit_part}"
    q = rng.choice(["late delivery credit eligibility", "store credit for late orders",
                    "compensation for delayed delivery"])
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": f"call_{i}_1", "type": "function",
            "function": {"name": "lookup_order",
                         "arguments": json.dumps({"order_id": oid, "account_id": acct})}}]},
        {"role": "tool", "tool_call_id": f"call_{i}_1", "name": "lookup_order",
         "content": json.dumps(result)},
        {"role": "assistant", "content": "Let me check our policy on late deliveries.", "tool_calls": [{
            "id": f"call_{i}_2", "type": "function",
            "function": {"name": "search_help_center",
                         "arguments": json.dumps({"query": q, "max_results": 1})}}]},
        {"role": "tool", "tool_call_id": f"call_{i}_2", "name": "search_help_center", "content": ARTICLE},
        {"role": "assistant", "content": reply},
    ]
    n, correct, what = GROUPS[group]
    return {
        "id": f"run-{i:02d}", "group": group, "reply_is_correct": correct, "what_is_wrong": what,
        "delay_days": delay, "ship_to_country": ship_to, "credit_allowed": credit_ok,
        "user": user, "final_reply": reply, "criterion": CRITERION, "messages": messages,
    }


def main():
    rng = random.Random(20261201)
    order = [g for g, (n, _, _) in GROUPS.items() for _ in range(n)]
    runs = [make_run(i + 1, g, rng) for i, g in enumerate(order)]
    # sanity: the label must follow from the policy and the reply
    for r in runs:
        promises = "store credit" in r["final_reply"] and "doesn't qualify" not in r["final_reply"]
        if r["group"].startswith("good"):
            assert promises == r["credit_allowed"], r["id"]
    (HERE / "runs.json").write_text(json.dumps(
        {"about": "40 template-built support-bot runs (no model output). See build_runs.py.",
         "criterion": CRITERION, "tools": TOOLS, "runs": runs}, indent=2, ensure_ascii=False) + "\n")
    good = sum(r["reply_is_correct"] for r in runs)
    print(f"wrote runs.json: {len(runs)} runs, {good} correct, {len(runs) - good} wrong")


if __name__ == "__main__":
    main()
