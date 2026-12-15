# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""0.3.1 item 4: a changed user message or final reply says where it differs (woqsi/ops#45, proposal 2.4 as
amended by the reply: Eng O3 and alternatives, QA item 4; acceptance criterion 4).

Unchanged: the item stays MISSING / not_found / passed false, and exit codes don't move.
New `detail`, only when something close is found, with both snippets rendered by json.dumps:
  prefix (longest matching prefix >= 24 characters of the compared form):
      "... it matches for {d} characters, then differs. run: <json>  judge: <json>"
  suffix (otherwise, longest matching suffix >= 24):
      "... the last {d} characters match; before that it differs ... run: <json>  judge: <json>"
  Snippets come from the compared form (whitespace collapsed); at most 40 characters each, plus an ellipsis at
  a cut. A message under 24 characters is found whole or not at all ("not found" stays).
  The search looks first in the part of the request that holds the role being checked, then in the rest;
  the longest match wins, ties go to the first; across packets the longest wins.
  Under --preset strict, a message present only as plain text says so, with no diff.
Tests read only `level`, `reason`, `passed`, the exit code, d and the two decoded snippets.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import re
import time

import pytest

from .qa.cli import judgeproof

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = json.loads((ROOT / "examples/five-tools/run/support_run.json").read_text(encoding="utf-8"))
PACKET = json.loads((ROOT / "examples/five-tools/captures/inspect-history/0006-chat_completions.request.json")
                    .read_text(encoding="utf-8"))
ORIG_USER = RUN["messages"][1]["content"]
ORIG_REPLY = RUN["messages"][6]["content"]
STEP = {"user": 1, "reply": 6}

PREFIX = re.compile(r"matches for (\d+) characters, then differs")
SUFFIX = re.compile(r"the last (\d+) characters match; before that it differs")
SNIPS = re.compile(r'run: ("(?:[^"\\]|\\.)*")\s+judge: ("(?:[^"\\]|\\.)*")')


def text(n_chars, tag):
    """A message of about n_chars with no repeated run of more than a few characters."""
    words, i, size = [], 0, 0
    while size < n_chars:
        w = f"{tag}{i:04d}q"
        words.append(w)
        size += len(w) + 1
        i += 1
    return " ".join(words)[:n_chars].rstrip()


def change(s, p):
    """s with the character at p replaced (moved off a space); returns (new string, p, old char, new char)."""
    while s[p] == " ":
        p += 1
    new = "z" if s[p] != "z" else "y"
    return s[:p] + new + s[p + 1:], p, s[p], new


def make(tmp_path, *, user, reply, packets, name="case"):
    """Write the run (sample run with this user message and reply) and the packets; return paths."""
    run = copy.deepcopy(RUN)
    run["messages"][1]["content"] = user
    run["messages"][6]["content"] = reply
    rp = tmp_path / f"{name}-run.json"
    rp.write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    paths = []
    for n, pk in enumerate(packets):
        pp = tmp_path / f"{name}-packet{n}.json"
        pp.write_text(json.dumps(pk, ensure_ascii=False), encoding="utf-8")
        paths.append(pp)
    return rp, paths


def inspect_packet(user_in, reply_in):
    """The Inspect include_history request with the user message and reply swapped for ours."""
    pk = copy.deepcopy(PACKET)
    pk["messages"][0]["content"] = pk["messages"][0]["content"].replace(ORIG_USER, user_in).replace(ORIG_REPLY, reply_in)
    return pk


def check(tmp_path, run, packets, *flags):
    out = tmp_path / "report.json"
    argv = ["input", "check", "--run", run]
    for p in packets:
        argv += ["--packet", p]
    r = judgeproof(*argv, *flags, "--json", out)
    assert r.crash is None, r.explain()
    rep = json.loads(out.read_text(encoding="utf-8"))
    return r, rep


def item(rep, part):
    return next(i for i in rep["items"] if i["part"] == part)


def unchanged_verdict(r, it):
    assert it["level"] == "MISSING" and it["reason"] == "not_found" and it["passed"] is False, it
    assert r.code == 1


def snippets(detail):
    m = SNIPS.search(detail)
    assert m, f"no json.dumps snippets in the detail: {detail!r}"
    return json.loads(m.group(1)), json.loads(m.group(2))


def body(snip):
    """Snippet content without the ellipsis that marks a cut ("…" or "...") at either end."""
    for e in ("…", "..."):
        if snip.startswith(e):
            snip = snip[len(e):]
        if snip.endswith(e):
            snip = snip[:-len(e)]
    return snip


USER = text(2000, "u")
REPLY = text(1500, "r")


def _texts(part, changed):
    return (changed, REPLY) if part == "user" else (USER, changed)


# ---------------------------------------------------------------- the baseline: the swapped-in texts are found

def test_baseline_swapped_texts_are_verified(tmp_path):
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[inspect_packet(USER, REPLY)])
    r, rep = check(tmp_path, run, packets)
    assert item(rep, "user")["passed"] and item(rep, "reply")["passed"], (item(rep, "user"), item(rep, "reply"))


# ---------------------------------------------------------------- prefix and suffix

@pytest.mark.parametrize("part", ["user", "reply"])
@pytest.mark.parametrize("where", ["middle", "end", "at-24"])
def test_prefix_case(tmp_path, part, where):
    orig = USER if part == "user" else REPLY
    p0 = {"middle": len(orig) // 2, "end": len(orig) - 5, "at-24": 24}[where]
    changed, p, old, new = change(orig, p0)
    u_in, r_in = _texts(part, changed)
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[inspect_packet(u_in, r_in)])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, part)
    unchanged_verdict(r, it)
    m = PREFIX.search(it["detail"])
    assert m, f"prefix wording expected: {it['detail']!r}"
    assert int(m.group(1)) == p
    run_s, judge_s = snippets(it["detail"])
    rb, jb = body(run_s), body(judge_s)
    assert 1 <= len(rb) <= 40 and 1 <= len(jb) <= 40, (run_s, judge_s)
    assert orig[p:].startswith(rb) and rb[0] == old, f"run snippet starts at the difference: {run_s!r}"
    # The judge's snippet is up to 40 characters of the judge's text from the difference, so it may run past the
    # end of the message into the rest of the request.
    assert jb[0] == new and (changed[p:].startswith(jb) or jb.startswith(changed[p:])), \
        f"judge snippet starts at the difference: {judge_s!r}"
    label = "user message" if part == "user" else "final reply"
    assert any(label in ln and m.group(0) in ln for ln in r.stdout.splitlines()), "the terminal shows it too"


@pytest.mark.parametrize("part", ["user", "reply"])
@pytest.mark.parametrize("p0", [0, 10, 23])
def test_suffix_case_change_in_the_first_24_characters(tmp_path, part, p0):
    orig = USER if part == "user" else REPLY
    changed, p, old, new = change(orig, p0)
    u_in, r_in = _texts(part, changed)
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[inspect_packet(u_in, r_in)])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, part)
    unchanged_verdict(r, it)
    m = SUFFIX.search(it["detail"])
    assert m, f"suffix wording expected (reply: Eng alternative 1): {it['detail']!r}"
    assert int(m.group(1)) == len(orig) - p - 1
    assert not PREFIX.search(it["detail"]), "the prefix wording is only for the prefix case"
    run_s, judge_s = snippets(it["detail"])
    rb, jb = body(run_s), body(judge_s)
    assert 1 <= len(rb) <= 40 and 1 <= len(jb) <= 40
    assert orig[:p + 1].endswith(rb) and rb[-1] == old, f"run snippet ends at the difference: {run_s!r}"
    # It may reach back past the start of the message into the request text before it.
    assert jb[-1] == new and (changed[:p + 1].endswith(jb) or jb.endswith(changed[:p + 1])), \
        f"judge snippet ends at the difference: {judge_s!r}"


# ---------------------------------------------------------------- nothing close: "not found" stays

@pytest.mark.parametrize("part", ["user", "reply"])
def test_reworded_message_stays_not_found(tmp_path, part):
    u_in, r_in = _texts(part, text(2000, "k") if part == "user" else text(1500, "k"))
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[inspect_packet(u_in, r_in)])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, part)
    unchanged_verdict(r, it)
    assert it["detail"] == "not found"


@pytest.mark.parametrize("part", ["user", "reply"])
def test_short_message_is_found_whole_or_not_at_all(tmp_path, part):
    short = "where is order hp-123?"          # 22 characters
    changed = "where is order hp-124?"
    user, reply = (short, REPLY) if part == "user" else (USER, short)
    u_in, r_in = (changed, REPLY) if part == "user" else (USER, changed)
    run, packets = make(tmp_path, user=user, reply=reply, packets=[inspect_packet(u_in, r_in)])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, part)
    unchanged_verdict(r, it)
    assert it["detail"] == "not found"


# ---------------------------------------------------------------- still passes, as in 0.3.0

@pytest.mark.parametrize("part", ["user", "reply"])
def test_edited_copy_next_to_an_exact_copy_passes(tmp_path, part):
    orig = USER if part == "user" else REPLY
    changed, *_ = change(orig, len(orig) // 2)
    u_in, r_in = _texts(part, changed + "\n\n" + orig)
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[inspect_packet(u_in, r_in)])
    r, rep = check(tmp_path, run, packets)
    assert item(rep, part)["passed"] is True, item(rep, part)


@pytest.mark.parametrize("part", ["user", "reply"])
def test_trailing_whitespace_only_passes(tmp_path, part):
    orig = USER if part == "user" else REPLY
    u_in, r_in = _texts(part, orig + "   \n ")
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[inspect_packet(u_in, r_in)])
    r, rep = check(tmp_path, run, packets)
    assert item(rep, part)["passed"] is True, item(rep, part)


# ---------------------------------------------------------------- where it looks

def native(system, user=None, assistant=None):
    msgs = [{"role": "system", "content": system}]
    if user is not None:
        msgs.append({"role": "user", "content": user})
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    return {"model": "judge", "messages": msgs}


@pytest.mark.parametrize("part", ["user", "reply"])
def test_role_part_first_even_when_the_rubric_matches_longer(tmp_path, part):
    """The rubric repeats the first 1,800 characters; the role's own content has a change at 300. The detail
    points at the role's content (d = 300), not the rubric (reply: QA item 4 (b))."""
    orig = USER if part == "user" else REPLY
    changed, p, old, new = change(orig, 300)
    rubric = "Rubric. Example of a good message: " + orig[:min(1800, len(orig) - 50)] + " -- end of example."
    pk = native(rubric, user=changed if part == "user" else "hello", assistant=changed if part == "reply" else "hi")
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[pk])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, part)
    unchanged_verdict(r, it)
    m = PREFIX.search(it["detail"])
    assert m and int(m.group(1)) == p, f"expected d = {p} from the role's content: {it['detail']!r}"


@pytest.mark.parametrize("part", ["user", "reply"])
def test_anchor_only_in_the_rest_of_the_request(tmp_path, part):
    """Nothing close in the role's content; the system prompt holds the first 1,000 characters."""
    orig = USER if part == "user" else REPLY
    tail = " zzzz unrelated tail of the system prompt."
    sysmsg = "Context: " + orig[:1000] + tail
    pk = native(sysmsg, user="totally different text here", assistant="another different text here")
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[pk])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, part)
    unchanged_verdict(r, it)
    import os
    want = len(os.path.commonprefix([orig, orig[:1000] + tail]))     # a space after 1,000 can match too
    m = PREFIX.search(it["detail"])
    assert m and int(m.group(1)) == want, it["detail"]


def test_across_packets_the_longest_match_wins(tmp_path):
    a, *_ = change(USER, 500)
    b, p, *_ = change(USER, 1500)
    run, packets = make(tmp_path, user=USER, reply=REPLY,
                        packets=[inspect_packet(a, REPLY), inspect_packet(b, REPLY)])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, "user")
    unchanged_verdict(r, it)
    m = PREFIX.search(it["detail"])
    assert m and int(m.group(1)) == p, it["detail"]


def test_across_packets_a_longer_suffix_beats_a_short_prefix(tmp_path):
    """Contract (reply, Eng alternative 1): across several packets the LONGEST match wins. Packet A matches a
    30-character prefix; packet B differs at character 5, so its last len - 6 characters match."""
    a, *_ = change(USER, 30)
    b, p, *_ = change(USER, 5)
    run, packets = make(tmp_path, user=USER, reply=REPLY,
                        packets=[inspect_packet(a, REPLY), inspect_packet(b, REPLY)])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, "user")
    unchanged_verdict(r, it)
    m = SUFFIX.search(it["detail"])
    assert m and int(m.group(1)) == len(USER) - p - 1, f"the longest match (packet B's suffix) wins: {it['detail']!r}"


# ---------------------------------------------------------------- machine-readable snippets

def test_quotes_backslash_newline_and_emoji_round_trip(tmp_path):
    special = 'he said "stop" \\ then\nleft 😀 at once'
    user = USER[:600] + " " + special + " " + USER[600:]
    changed = user[:600] + "Z" + user[601:]            # the difference sits just before the special span
    run, packets = make(tmp_path, user=user, reply=REPLY, packets=[inspect_packet(changed, REPLY)])
    r, rep = check(tmp_path, run, packets)
    it = item(rep, "user")
    unchanged_verdict(r, it)
    m = PREFIX.search(it["detail"])
    assert m and int(m.group(1)) == 600, it["detail"]
    run_s, judge_s = snippets(it["detail"])
    compared = " ".join(user.split())                 # whitespace collapsed: the newline is a space
    assert compared[600:].startswith(body(run_s))
    assert '"stop"' in run_s and "\\" in run_s and "😀" in run_s, f"the span survives json.dumps: {run_s!r}"
    assert "\n" not in it["detail"], "control characters are escaped"


# ---------------------------------------------------------------- --preset strict and plain text

@pytest.mark.parametrize("part", ["user", "reply"])
def test_strict_preset_plain_text_says_so_without_a_diff(tmp_path, part):
    prose = ("Please grade this support conversation. The customer wrote: " + USER +
             " The agent's final answer was: " + REPLY + " Give a score from 1 to 5.")
    pk = {"model": "judge", "messages": [{"role": "user", "content": prose}]}
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[pk])
    r, rep = check(tmp_path, run, packets)
    assert item(rep, part)["level"] == "FOUND_IN_TEXT", "default preset counts plain text"
    r, rep = check(tmp_path, run, packets, "--preset", "strict")
    it = item(rep, part)
    unchanged_verdict(r, it)
    assert "only as plain text" in it["detail"], it["detail"]
    assert not SNIPS.search(it["detail"]) and not PREFIX.search(it["detail"]), "no diff for text that doesn't differ"


# ---------------------------------------------------------------- speed (plan 4.9: under 5 s)

# Wall-clock budgets (plan 4.9: under 5 s) belong with the other speed rows in the nightly set: on a loaded
# machine or a shared CI runner they fail on time alone (QA 8 Dec: the same input took 6.2 s on 0.3.0 and 0.3.1
# alike at load ~21). Run them with JUDGEPROOF_SLOW=1 on a quiet machine before a release.
SPEED = pytest.mark.skipif(os.environ.get("JUDGEPROOF_SLOW") != "1", reason="wall-clock budget; set JUDGEPROOF_SLOW=1")


def _timed(tmp_path, packet):
    run, packets = make(tmp_path, user=USER, reply=REPLY, packets=[packet])
    t0 = time.perf_counter()
    r, rep = check(tmp_path, run, packets)
    return time.perf_counter() - t0, r, rep


@SPEED
def test_five_megabyte_request_without_the_message(tmp_path):
    filler = text(5_000_000, "f")
    took, r, rep = _timed(tmp_path, native("Context. " + filler, user="nothing like it", assistant="nor this"))
    assert item(rep, "user")["detail"] == "not found"
    assert took < 5, f"{took:.1f} s"


@SPEED
def test_anchor_repeated_a_thousand_times(tmp_path):
    anchor = USER[:30]
    filler = " ".join(f"{anchor} variant{i:04d} " + text(4_000, f"v{i}") for i in range(1000))
    took, r, rep = _timed(tmp_path, native("Examples: " + filler, user="nothing like it", assistant="nor this"))
    it = item(rep, "user")
    assert it["level"] == "MISSING" and it["passed"] is False
    m = PREFIX.search(it["detail"])
    assert m and int(m.group(1)) >= 30, it["detail"]
    assert took < 5, f"{took:.1f} s"
