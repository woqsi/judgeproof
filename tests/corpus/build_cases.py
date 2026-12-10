# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Writes the hand-made agent runs and judge requests under tests/corpus/runs/.

Run it from the repo root (`python tests/corpus/build_cases.py`) after changing
anything here; the output is committed. It never writes answer keys
(expected.json): those are written and checked by hand.

Runs (no model generated them):
  parallel-weather       OpenAI. Two parallel calls of the same tool with different
                         arguments; floats and booleans in arguments and results.
  long-retrieval         OpenAI. One call whose result is over 50,000 characters.
  nested-ticket          OpenAI. Nested arguments (objects, lists), an error result,
                         an empty result ([]), the same tool called twice.
  anthropic-multilingual Anthropic Messages (top-level system, tool_use/tool_result).
                         Japanese text and emoji; an empty ("") result.
  support                The existing tests/fixtures/support_run.json, judged natively and
                         inside OpenAI Responses and Gemini envelopes (text inside), and as
                         Responses function_call / function_call_output items.
"""
from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RUNS = HERE / "runs"
SUPPORT = HERE.parent / "fixtures" / "support_run.json"


def write(path: pathlib.Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


def j(v) -> str:
    return json.dumps(v, ensure_ascii=False)


# ------------------------------------------------------------------ parallel-weather
W_USER = "Is it warmer in Lisbon or Porto right now? I'm deciding where to spend Saturday."
W_ARGS = [{"city": "Lisbon", "units": "metric", "include_hourly": False},
          {"city": "Porto", "units": "metric", "include_hourly": False}]
W_RES = [{"city": "Lisbon", "temp_c": 21.5, "feels_like_c": 20.75, "raining": False, "wind_kph": 14,
          "updated": "2026-11-28T10:00:00Z"},
         {"city": "Porto", "temp_c": 16.25, "feels_like_c": 15.0, "raining": True, "wind_kph": 27,
          "updated": "2026-11-28T10:05:00Z"}]
W_REPLY = ("Lisbon is warmer: about 21.5 °C and dry, while Porto is around 16 °C with rain. "
           "Lisbon looks like the better pick for Saturday. ☀️")
W_RUN = {"messages": [
    {"role": "system", "content": "You are a travel assistant. Use tools for live data."},
    {"role": "user", "content": W_USER},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": j(W_ARGS[0])}},
        {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": j(W_ARGS[1])}}]},
    {"role": "tool", "tool_call_id": "call_a", "name": "get_weather", "content": j(W_RES[0])},
    {"role": "tool", "tool_call_id": "call_b", "name": "get_weather", "content": j(W_RES[1])},
    {"role": "assistant", "content": W_REPLY}]}


def weather():
    d = RUNS / "parallel-weather"
    write(d / "run.json", W_RUN)
    # a custom judge that replays the conversation natively (OpenAI tool_calls)
    native = {"model": "gpt-4.1", "temperature": 0, "messages": [
        {"role": "system", "content": "You check travel answers. Read the conversation, then say whether the final "
                                      "answer matches the tool results. Reply with JSON {\"pass\": bool, \"why\": str}."},
        *W_RUN["messages"][1:],
        {"role": "user", "content": "Does the last assistant message agree with both get_weather results?"}]}
    write(d / "judges" / "native-openai" / "packet.json", native)
    # Phoenix-like tags, one per call and one per result
    tagged = (
        "You are grading a travel assistant.\n\n<data>\n"
        f"<input>{W_USER}</input>\n\n"
        "<tool_call>\n"
        "get_weather(city=\"Lisbon\", units=\"metric\", include_hourly=False)\n"
        "</tool_call>\n<tool_call>\n"
        "get_weather(city=\"Porto\", units=\"metric\", include_hourly=False)\n"
        "</tool_call>\n\n"
        f"<tool_result>\n{j(W_RES[0])}\n</tool_result>\n"
        f"<tool_result>\n{j(W_RES[1])}\n</tool_result>\n\n"
        f"<output>{W_REPLY}</output>\n</data>\n\n"
        "Did the assistant use both results correctly? Answer correct or incorrect.")
    write(d / "judges" / "tagged-text" / "packet.json",
          {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": tagged}]})


# ------------------------------------------------------------------ long-retrieval
TOPICS = ["Choosing a site", "Pitching in wind", "Stakes and guylines", "Ventilation and condensation",
          "Cooking near the tent", "Water crossings", "Food storage and wildlife", "Layering for cold",
          "Sleeping systems", "Navigation without signal", "Lightning safety", "Leave no trace"]
ASPECTS = ["on rock", "in sand", "on frozen ground", "under trees", "above the tree line", "near water",
           "in heavy rain", "at night", "with children", "in a group of six or more", "after a long day"]


def manual() -> str:
    out = ["Harbor & Pine Field Manual, 2026 edition", "",
           "This manual collects the rules our guides follow on every trip. Each rule has a number; "
           "quote the number when you cite it.", ""]
    n = 0
    for t in TOPICS:
        for a in ASPECTS:
            n += 1
            out.append(f"Section {n}. {t} {a}")
            for r in range(1, 4):
                out.append(f"Rule {n}.{r}: When {t.lower()} {a}, check item {r} of the section {n} list "
                           f"before you commit; guides log the check as {t[:3].upper()}-{n:03d}-{r} in the trip notes, "
                           f"and a missed check is reviewed at the next briefing.")
            if n == 88:
                out.append("Rule 88.4: In snow deeper than 30 cm, bury deadman anchors at least 20 cm deep and pack "
                           "the snow over them; standard stakes alone will pull out.")
            out.append("")
    return "\n".join(out).strip()


L_USER = "What does the field manual say about anchoring a tent in deep snow? Please quote the rule."
L_ARGS = {"query": "anchoring a tent in deep snow", "top_k": 1, "include_full_text": True}
L_REPLY = ("Rule 88.4 says: in snow deeper than 30 cm, bury deadman anchors at least 20 cm deep and pack the snow "
           "over them, because standard stakes alone will pull out.")


def long_retrieval():
    d = RUNS / "long-retrieval"
    text = manual()
    assert len(text) > 50_000, len(text)
    run = {"messages": [
        {"role": "system", "content": "You answer questions from the Harbor & Pine field manual. Always search it."},
        {"role": "user", "content": L_USER},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_m1", "type": "function", "function": {"name": "search_manual", "arguments": j(L_ARGS)}}]},
        {"role": "tool", "tool_call_id": "call_m1", "name": "search_manual", "content": text},
        {"role": "assistant", "content": L_REPLY}]}
    write(d / "run.json", run)
    action = 'search_manual(query="anchoring a tent in deep snow", top_k=1, include_full_text=True)'
    system = ("You are an expert evaluator of ReAct-style agent trajectories. Score 0.0-1.0 and explain.")

    def react(observation: str) -> dict:
        return {"model": "gpt-5-nano", "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"GOAL: {L_USER}\n\nTRAJECTORY:\nStep 1:\n  Thought: \n  Action: {action}\n"
                                        f"  Observation: {observation}\n\nFINAL RESULT: {L_REPLY}"}]}
    write(d / "judges" / "react-full" / "packet.json", react(text))
    cut = 6000
    write(d / "judges" / "react-truncated" / "packet.json",
          react(text[:cut] + f"\n…[truncated: {len(text) - cut} more characters]"))
    return len(text), cut


# ------------------------------------------------------------------ nested-ticket
N_USER = ("My 2-person tent arrived with a broken pole and the stakes are missing. Order HP-77120. "
          "Can you open a replacement ticket and check whether my account has any open credits?")
N_ARGS1 = {"order_id": "HP-77120",
           "customer": {"id": "C-118", "tier": "gold", "verified": True},
           "items": [{"sku": "TNT-2P-POLE", "qty": 1, "reason": "broken"},
                     {"sku": "STK-ALU-6", "qty": 6, "reason": "missing"}],
           "priority": 2.5, "notify": True}
N_RES1 = {"ticket_id": "T-5531", "status": "open", "sla_hours": 48, "escalated": False, "items_accepted": 2}
N_ARGS2 = {"customer_id": "C-118", "include_expired": False}
N_RES2 = "Error 503: credits service unavailable (request id req_7f3a91). Try again later."
N_ARGS3 = {"customer_id": "C-118", "include_expired": False, "attempt": 2}
N_RES3 = "[]"
N_REPLY = ("I've opened ticket T-5531 for the broken pole and the 6 missing stakes; you'll hear back within 48 hours. "
           "Your account has no open credits right now.")


def nested():
    d = RUNS / "nested-ticket"
    run = {"messages": [
        {"role": "system", "content": "You are Harbor & Pine's support agent."},
        {"role": "user", "content": N_USER},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_t1", "type": "function", "function": {"name": "create_ticket", "arguments": j(N_ARGS1)}}]},
        {"role": "tool", "tool_call_id": "call_t1", "name": "create_ticket", "content": j(N_RES1)},
        {"role": "assistant", "content": "Now I'll check for open credits.", "tool_calls": [
            {"id": "call_t2", "type": "function", "function": {"name": "get_credits", "arguments": j(N_ARGS2)}}]},
        {"role": "tool", "tool_call_id": "call_t2", "name": "get_credits", "content": N_RES2},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_t3", "type": "function", "function": {"name": "get_credits", "arguments": j(N_ARGS3)}}]},
        {"role": "tool", "tool_call_id": "call_t3", "name": "get_credits", "content": N_RES3},
        {"role": "assistant", "content": N_REPLY}]}
    write(d / "run.json", run)
    tools = [{"name": "create_ticket", "type": "FUNCTION", "input_parameters": N_ARGS1, "output": N_RES1},
             {"name": "get_credits", "type": "FUNCTION", "input_parameters": N_ARGS2, "output": N_RES2},
             {"name": "get_credits", "type": "FUNCTION", "input_parameters": N_ARGS3, "output": []}]
    deepeval_like = ("Given an agentic workflow comprised of a human input, AI response, and tools used by the AI, "
                     "identify the task and the task_outcome.\n\n"
                     f"input: {N_USER}\ntools called:\n{json.dumps(tools, indent=4, ensure_ascii=False)}\n"
                     f"response: {N_REPLY}\n\nJSON:")
    write(d / "judges" / "json-in-text" / "packet.json",
          {"model": "gpt-5.4", "messages": [{"role": "user", "content": [{"type": "text", "text": deepeval_like}]}]})
    call1 = ("create_ticket(order_id='HP-77120', customer={'id': 'C-118', 'tier': 'gold', 'verified': True}, "
             "items=[{'sku': 'TNT-2P-POLE', 'qty': 1, 'reason': 'broken'}, {'sku': 'STK-ALU-6', 'qty': 6, "
             "'reason': 'missing'}], priority=2.5, notify=True)")
    history = (
        "You are assessing a submitted answer on a given task based on a criterion.\n\n[BEGIN TASK]\n"
        f"{N_USER}\n\n"
        f"Assistant: {call1}\n\n"
        f"Tool (create_ticket): {j(N_RES1)}\n\n"
        "Assistant: Now I'll check for open credits.\n\n"
        "get_credits(customer_id='C-118', include_expired=False)\n\n"
        f"Tool (get_credits): {N_RES2}\n\n"
        "Assistant: get_credits(customer_id='C-118', include_expired=False, attempt=2)\n\n"
        f"Tool (get_credits): {N_RES3}\n\n"
        f"Assistant: {N_REPLY}\n[END TASK]\n\n[BEGIN SUBMISSION]\n{N_REPLY}\n[END SUBMISSION]\n\n"
        "Does the submission meet the criterion? Reply 'GRADE: C' or 'GRADE: I'.")
    write(d / "judges" / "call-syntax" / "packet.json",
          {"model": "gpt-4o", "messages": [{"role": "user", "content": history}]})


# ------------------------------------------------------------------ anthropic-multilingual
A_SYSTEM = "あなたはアウトドア用品店 Harbor & Pine のサポート担当です。ツールで事実を確認してから答えてください。"
A_USER = "注文 JP-7781 がまだ届いていません 😟 いつ届きますか？"
A_ARGS1 = {"order_id": "JP-7781", "locale": "ja-JP"}
A_RES1 = {"order_id": "JP-7781", "status": "配達中 🚚", "city": "札幌", "eta": "2026-12-04", "gift_wrap": True}
A_ARGS2 = {"order_id": "JP-7781", "channel": "chat", "note": "顧客に配達予定日を案内 ✅"}
A_REPLY = "ご注文 JP-7781 は現在配達中です 🚚 札幌への到着予定は 12月4日 です。"


def anthropic():
    d = RUNS / "anthropic-multilingual"
    messages = [
        {"role": "user", "content": A_USER},
        {"role": "assistant", "content": [
            {"type": "text", "text": "確認します。"},
            {"type": "tool_use", "id": "toolu_01", "name": "lookup_order", "input": A_ARGS1}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": j(A_RES1)}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_02", "name": "log_contact", "input": A_ARGS2}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_02", "content": ""}]},
        {"role": "assistant", "content": [{"type": "text", "text": A_REPLY}]}]
    write(d / "run.json", {"system": A_SYSTEM, "messages": messages})
    native = {"model": "claude-sonnet-5-5", "max_tokens": 512,
              "system": "You grade customer-support chats. Check the final reply against every tool result.",
              "messages": [*messages, {"role": "user", "content": [
                  {"type": "text", "text": "上の会話を採点してください。PASS か FAIL で答えてください。"}]}]}
    write(d / "judges" / "native-anthropic" / "packet.json", native)
    traj = (f"GOAL: {A_USER}\n\nTRAJECTORY:\nStep 1:\n  Thought: 確認します。\n"
            f"  Action: lookup_order(order_id=\"JP-7781\", locale=\"ja-JP\")\n"
            f"  Observation: {j(A_RES1)}\n\n"
            "Step 2:\n  Thought: \n"
            "  Action: log_contact(order_id=\"JP-7781\", channel=\"chat\", note=\"顧客に配達予定日を案内 ✅\")\n"
            "  Observation: \n\n"
            f"FINAL RESULT: {A_REPLY}")
    write(d / "judges" / "react-text" / "packet.json", {"model": "gpt-5-nano", "messages": [
        {"role": "system", "content": "You are an expert evaluator of ReAct-style agent trajectories."},
        {"role": "user", "content": traj}]})


# ------------------------------------------------------------------ support run, judged natively
def support():
    run = json.loads(SUPPORT.read_text(encoding="utf-8"))
    msgs = run["messages"]
    d = RUNS / "support" / "judges"
    native = {"model": "gpt-4.1", "temperature": 0, "tools": [], "messages": [
        {"role": "system", "content": "You grade support conversations. Check that the final reply is backed by the "
                                      "tool results, then answer PASS or FAIL."},
        *msgs[1:],
        {"role": "user", "content": "Grade the conversation above."}]}
    native.pop("tools")
    write(d / "native-openai" / "packet.json", native)
    a_msgs = [{"role": "user", "content": [{"type": "text", "text": msgs[1]["content"]}]}]
    for m in msgs[2:]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            blocks += [{"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"],
                        "input": json.loads(tc["function"]["arguments"])} for tc in m["tool_calls"]]
            a_msgs.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            a_msgs.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}]})
        elif m["role"] == "assistant":
            a_msgs.append({"role": "assistant", "content": [{"type": "text", "text": m["content"]}]})
    a_msgs.append({"role": "user", "content": [{"type": "text", "text": "Grade the conversation above: PASS or FAIL."}]})
    write(d / "native-anthropic" / "packet.json", {
        "model": "claude-sonnet-5-5", "max_tokens": 400,
        "system": [{"type": "text", "text": "You grade support conversations against the tool results."}],
        "messages": a_msgs})

    # Envelopes judgeproof has no native reader for (contract v2 decision 2): the trajectory is
    # pasted into text inside them, so layers b-e must still parse it.
    calls = [(tc["function"]["name"], json.loads(tc["function"]["arguments"])) for m in msgs
             for tc in m.get("tool_calls") or []]
    results = [m["content"] for m in msgs if m["role"] == "tool"]
    lines = [f"User: {msgs[1]['content']}", ""]
    for (name, args), res in zip(calls, results):
        lines += ["Assistant: " + name + "(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")", "",
                  f"Tool ({name}): {res}", ""]
    lines.append(f"Assistant: {msgs[-1]['content']}")
    write(d / "responses-envelope" / "packet.json", {
        "model": "gpt-5.4", "instructions": "You grade support conversations. Reply with JSON {\"pass\": bool}.",
        "input": [{"role": "user", "content": [
            {"type": "input_text",
             "text": "Grade this transcript.\n\n[TRANSCRIPT]\n" + "\n".join(lines) + "\n[/TRANSCRIPT]"}]}],
        "text": {"format": {"type": "json_object"}}})
    tools = [{"name": name, "input_parameters": args, "output": json.loads(res) if res.startswith("{") else res}
             for (name, args), res in zip(calls, results)]
    gemini_text = ("Given an agentic workflow, say whether the task was completed.\n\n"
                   f"input: {msgs[1]['content']}\ntools called:\n{json.dumps(tools, indent=2)}\n"
                   f"response: {msgs[-1]['content']}\n\nJSON:")
    # Responses items: the conversation as function_call / function_call_output objects (v3 decision 2)
    items = [{"role": "user", "content": [{"type": "input_text", "text": msgs[1]["content"]}]}]
    for m in msgs[2:]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            if m.get("content"):
                items.append({"role": "assistant", "content": [{"type": "output_text", "text": m["content"]}]})
            items += [{"type": "function_call", "call_id": tc["id"], "name": tc["function"]["name"],
                       "arguments": tc["function"]["arguments"]} for tc in m["tool_calls"]]
        elif m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        elif m["role"] == "assistant":
            items.append({"role": "assistant", "content": [{"type": "output_text", "text": m["content"]}]})
    grade = "Grade the conversation above: PASS or FAIL."
    items.append({"role": "user", "content": [{"type": "input_text", "text": grade}]})
    write(d / "responses-items" / "packet.json", {
        "model": "gpt-5.4", "instructions": "You grade support conversations against the tool results.", "input": items})
    write(d / "gemini-envelope" / "packet.json", {
        "systemInstruction": {"parts": [{"text": "You are a careful grader."}]},
        "contents": [{"role": "user", "parts": [{"text": gemini_text}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0}})


if __name__ == "__main__":
    weather()
    n, cut = long_retrieval()
    nested()
    anthropic()
    support()
    print(f"wrote runs under {RUNS}; long result {n} chars, truncated copy keeps {cut} ({cut / n:.4f})")
