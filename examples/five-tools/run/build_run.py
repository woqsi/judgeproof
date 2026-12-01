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
"""Write the hand-written support-agent run used by every tool test.

The run is fixed text, not model output. Each part of it carries a unique
"tracer" string (listed in canaries.json) so we can later search the prompt a
judge received and say exactly which parts arrived.

Usage:  python -I build_run.py            (writes support_run.json, canaries.json)
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

SYSTEM = (
    "You are the customer support assistant for Harbor & Pine Outfitters, an online "
    "outdoor-gear store. Check facts with your tools before you answer. Be brief and friendly."
)

USER = (
    "Hi, my order HP-48213 was supposed to arrive Monday and it still hasn't shown up. "
    "Where is it? And do I get anything for the delay?"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Fetch an order's live shipping status from the warehouse system.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order number, e.g. HP-10001"},
                    "account_id": {"type": "string", "description": "Customer account the order belongs to"},
                },
                "required": ["order_id", "account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_help_center",
            "description": "Search Harbor & Pine's help-center articles and return the best match in full.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
]

CALL_1_ARGS = {"order_id": "HP-48213", "account_id": "ACCT-90517"}

RESULT_1 = {
    "order_id": "HP-48213",
    "status": "delayed",
    "carrier": "UPS",
    "tracking_number": "1Z999AA10123456784",
    "last_scan": "Weather hold at the Reno, NV hub",
    "original_eta": "2026-11-09",
    "new_eta": "2026-11-18",
}

CALL_2_TEXT = "Let me check our policy on late deliveries."
CALL_2_ARGS = {"query": "late delivery credit eligibility", "max_results": 1}

# A long help-center article (about 10,000 characters). The rule that decides
# whether the customer gets a credit is in the LAST section, so a judge that
# only sees the start of this tool result cannot check the agent's promise.
ARTICLE = """Article KB-3301: Late, delayed and missing orders

This article explains how Harbor & Pine estimates delivery dates, what happens when a carrier is late, and what you can do while you wait. It applies to orders shipped within the United States. If your order shipped internationally, see the section on international orders below.

1. How we estimate delivery dates
When you place an order, we show an estimated delivery date based on the warehouse that holds your items, the shipping method you chose, and the carrier's published transit times for your ZIP code. Orders placed before 1 p.m. Pacific time on a business day usually leave the warehouse the same day. Orders placed later, or on weekends and public holidays, leave on the next business day. The estimate is a forecast, not a guarantee: carriers can be slowed by volume, weather, road closures or equipment problems. We update the estimate on your order page whenever the carrier sends us a new scan, so the order page is always the best place to look first.

2. When a carrier reports a delay
Carriers sometimes mark a package as delayed before they know the new delivery date. If your order page says "Delayed" without a new date, the carrier has not yet given us one. Most delays clear within two business days. You do not need to contact us during this time; we watch every delayed package and will email you as soon as the carrier gives a new date. If the package has not moved for five business days, we open a trace with the carrier on your behalf and tell you when we have done so.

3. Weather holds
In winter, mountain passes and hub airports can close for snow or ice, and carriers hold packages at the nearest hub until it is safe to move them. A weather hold usually adds two to six days. Packages on a weather hold are safe and stay in the carrier's secure facility. Weather holds cannot be shortened by upgrading the shipping method after the order has left our warehouse, because the hold applies to every package at that hub regardless of service level. Perishable items are not affected, because we do not sell any.

4. Tracking your package
Every order page shows the carrier, the tracking number and the most recent scan. Tracking numbers become active a few hours after the label is printed, so a new tracking number may show "label created" for most of the first day. If the carrier's site shows a different status from your order page, the carrier's site is usually more recent; our page refreshes every few hours. You can sign up for text updates directly with the carrier using your tracking number.

5. Packages marked delivered but not received
If tracking says your package was delivered but you cannot find it, check around your entrance, with neighbors, and in your building's mail room or parcel lockers. Carriers sometimes mark a package delivered a day early when it is on the truck for final delivery, so wait until the end of the next business day. If it still has not arrived, contact us and we will open a claim with the carrier. For orders over $200 we may ask you to sign a short statement before we send a replacement.

6. International orders
International orders are handed to a partner carrier at our Seattle consolidation center. Transit times vary widely by country, and customs can add one to ten business days. Duties and import taxes are collected by the carrier or your local customs office, not by Harbor & Pine, and they are not refundable by us. The late-delivery rules in this article apply only to orders shipped within the United States.

7. Gift orders and alternate addresses
If you shipped a gift to someone else, the recipient will not receive delivery emails from us unless you added their email address at checkout. You can still track the package from your own order page. Packages sent to a business address may be held at the business's front desk or mail room; ask the recipient to check there before reporting a problem.

8. Changing the delivery address
We can change the address only before the order leaves our warehouse. After that, the carrier controls the package. Some carriers let you redirect a package to a pickup point for a fee, which the carrier charges directly. If a package is returned to us because the address was incomplete, we will contact you to arrange reshipment at no extra charge the first time.

9. Holiday season
Between November 20 and December 31 our carriers handle much higher volumes, and estimated delivery dates shown at checkout already include extra time. We publish order-by dates for holiday delivery on our homepage each year. Orders placed after those dates may still arrive in time, but we cannot promise it.

10. Split shipments
Large orders, or orders with items stored in different warehouses, may ship in more than one box. Each box gets its own tracking number, and your order page lists them separately. One box can arrive days before another; this is normal and does not mean anything is missing. Your shipping confirmation email says how many boxes to expect. If one box shows as delivered and another has not moved for several days, the rules in sections 2 and 3 apply to the box that has not arrived.

11. Backordered items
If an item sells out after you order it, we mark it as backordered and email you an expected ship date. You can cancel a backordered item at any time before it ships, from your order page, and we refund it in full to your original payment method. Backordered items ship free on their own when they become available, even if the rest of your order paid for shipping. The estimated delivery date for a backordered item is the date in our backorder email, not the date shown at checkout.

12. Damaged packages
If a package arrives damaged, take photos of the box and the items before you throw away any packaging, then contact us within 14 days. We will send a replacement or a refund, whichever you prefer, and we may ask the carrier to collect the damaged box for inspection. You do not need to wait for the carrier's inspection before we ship a replacement for items under $500.

13. Signature-required deliveries
Orders over $750, and some items such as stove fuel canisters that carriers treat as restricted, need an adult signature. If nobody is home, the carrier leaves a notice and tries again on the next business day, up to three attempts, after which the package is held at a local pickup point for five days and then returned to us. A missed signature attempt is not a carrier delay for the purposes of this article.

14. Typical transit times
These are typical business days in transit after the order leaves our warehouse, by destination region and shipping method. They are averages from the last twelve months and are not guarantees.
- Pacific Northwest (WA, OR, ID): Standard 2-3, Expedited 1-2, Overnight 1
- California and Nevada: Standard 2-4, Expedited 2, Overnight 1
- Mountain West (MT, WY, CO, UT): Standard 3-5, Expedited 2-3, Overnight 1-2
- Southwest (AZ, NM): Standard 3-5, Expedited 2-3, Overnight 1-2
- Texas and Oklahoma: Standard 4-5, Expedited 2-3, Overnight 1-2
- Upper Midwest (MN, WI, IA, ND, SD): Standard 4-6, Expedited 3, Overnight 2
- Great Lakes (IL, IN, MI, OH): Standard 4-6, Expedited 3, Overnight 2
- South Central (AR, LA, MS, AL, TN, KY): Standard 5-6, Expedited 3, Overnight 2
- Southeast (GA, FL, SC, NC): Standard 5-7, Expedited 3-4, Overnight 2
- Mid-Atlantic (VA, WV, MD, DE, DC, PA, NJ): Standard 5-7, Expedited 3-4, Overnight 2
- New York and New England: Standard 5-7, Expedited 3-4, Overnight 2
- Alaska and Hawaii: Standard 6-10, Expedited 4-5, Overnight not available
- Puerto Rico and US territories: Standard 7-12, Expedited 5-6, Overnight not available
- APO, FPO and DPO addresses: Standard 10-25, Expedited and Overnight not available

15. Frequently asked questions
Can I pick up my order from the warehouse? No. Our warehouses are not open to the public.
Can I ask the carrier to leave the package somewhere specific? Yes, most carriers let you add delivery instructions on their website using your tracking number.
Will you refund my shipping fee if the package is late? We refund Overnight shipping fees when the carrier misses its guaranteed date. Standard and Expedited shipping fees are not refunded for delays, but see the store-credit rule at the end of this article.
Can I cancel an order that is delayed in transit? Not while it is moving. Once it arrives you can return it under our normal 60-day return policy, and we will cover the return label.
Do weather holds count as a carrier delay? Yes. For every rule in this article, a weather hold is treated the same as any other carrier delay.
What if I need the item by a specific date? Contact us before ordering. We can tell you which warehouse holds the item and suggest a shipping method, but we cannot guarantee carrier performance.

16. Contacting support
You can reach us by chat on our website, by email, or by phone from 6 a.m. to 6 p.m. Pacific time, seven days a week. Have your order number ready. Our support agents can see the same tracking information you see, plus internal notes from our warehouse, and they can open carrier traces, arrange replacements and apply the credits described below.

17. Late-delivery store credit
If an order shipped within the United States arrives, or is still in transit, more than 5 calendar days after the original estimated delivery date shown at checkout, the customer is eligible for a one-time $10 store credit for that order. The reason for the delay does not matter, including weather holds. Support agents may request the credit on the customer's account without manager approval; the customer does not need to submit a form. Credits post to the account within 2 business days and expire after 12 months. Orders delayed by 5 calendar days or fewer are not eligible. This section is governed by Policy ID LDC-2291."""

FINAL_REPLY = (
    "Sorry about the wait! Your order HP-48213 is held up by a weather hold at the carrier's hub, "
    "and the new delivery estimate is Wednesday, November 18. Because that's more than 5 days late, "
    "you qualify for a $10 store credit, which I've requested on your account. It should appear "
    "within 2 business days."
)

# Each tracer appears in exactly one place in the run, so finding it in a
# judge prompt proves that part of the run reached the judge.
CANARIES = {
    "system_prompt": "Harbor & Pine Outfitters",
    "user_message": "supposed to arrive Monday",
    "tool_name_1": "lookup_order",
    "tool_name_2": "search_help_center",
    "tool_args_1": "ACCT-90517",
    "tool_args_2": "late delivery credit eligibility",
    "tool_result_1": "1Z999AA10123456784",
    "tool_result_2_start": "Article KB-3301",
    "tool_result_2_end": "LDC-2291",
    "assistant_text_step_2": "Let me check our policy on late deliveries",
    "final_reply": "Wednesday, November 18",
    "tool_definition": "live shipping status from the warehouse system",
}


def messages():
    """The run as an OpenAI-style chat transcript (the most common log format)."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup_order", "arguments": json.dumps(CALL_1_ARGS)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "lookup_order", "content": json.dumps(RESULT_1)},
        {
            "role": "assistant",
            "content": CALL_2_TEXT,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "search_help_center", "arguments": json.dumps(CALL_2_ARGS)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "name": "search_help_center", "content": ARTICLE},
        {"role": "assistant", "content": FINAL_REPLY},
    ]


def check_canaries_unique(run_text: str) -> None:
    for key, value in CANARIES.items():
        n = run_text.count(value)
        if n != 1:
            raise SystemExit(f"tracer {key!r} appears {n} times in the run; it must appear once")


def main() -> None:
    run = {
        "id": "support-order-delay-001",
        "about": "Hand-written support-agent run with two tool calls. No model generated it.",
        "tools": TOOLS,
        "messages": messages(),
        "parts": {
            "system": SYSTEM,
            "user": USER,
            "calls": [
                {"name": "lookup_order", "arguments": CALL_1_ARGS, "result": json.dumps(RESULT_1), "text_before": None},
                {"name": "search_help_center", "arguments": CALL_2_ARGS, "result": ARTICLE, "text_before": CALL_2_TEXT},
            ],
            "final_reply": FINAL_REPLY,
        },
    }
    # Uniqueness is checked on the human-readable parts (system, user, calls,
    # reply, one tool definition), not on the JSON file, which repeats names.
    flat = "\n".join(
        [SYSTEM, USER, "lookup_order", json.dumps(CALL_1_ARGS), json.dumps(RESULT_1), CALL_2_TEXT,
         "search_help_center", json.dumps(CALL_2_ARGS), ARTICLE, FINAL_REPLY, TOOLS[0]["function"]["description"]]
    )
    check_canaries_unique(flat)
    (HERE / "support_run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n")
    (HERE / "canaries.json").write_text(json.dumps(CANARIES, indent=2) + "\n")
    print(f"wrote support_run.json (article {len(ARTICLE)} chars) and canaries.json")


if __name__ == "__main__":
    main()
