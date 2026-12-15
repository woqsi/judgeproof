# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""0.3.1: the rule-of-three text, the few-resamples warning for position-bias,
the README's try-it blocks, and where a changed user message or reply differs."""
import json
import pathlib
import re
import shutil
import time

import pytest

from judgeproof import __version__
from judgeproof.agreement import tail_warning

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "examples/five-tools/run/support_run.json"
INSPECT = ROOT / "examples/five-tools/captures/inspect-default/0005-chat_completions.request.json"


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def warnings_of(cli, tmp_path, *argv):
    out = tmp_path / "r.json"
    code, stdout, _ = cli(*argv, "--json", out)
    data = json.loads(out.read_text())
    return code, data, stdout


# --- item 1: rule of three ------------------------------------------------------

def perfect(tmp_path, n, name="p.csv"):
    return write(tmp_path / name, "id,human,judge\n" + "".join(f"{i},{'ab'[i % 2]},{'ab'[i % 2]}\n" for i in range(n)))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_few_items_get_the_no_number_sentence(cli, tmp_path, n):
    code, d, out = warnings_of(cli, tmp_path, "agreement", perfect(tmp_path, n))
    want = (f"no disagreements at all, but only {n} labeled items: that says almost nothing about how often the "
            "judge and your humans would disagree on more data")
    assert code == 0 and want in d["all"]["warnings"] and f"warning: {want}" in out
    assert not any("rule of three" in w for w in d["all"]["warnings"])


@pytest.mark.parametrize("n,pct", [(7, "43%"), (50, "6%")])
def test_more_items_keep_the_number(cli, tmp_path, n, pct):
    _, d, _ = warnings_of(cli, tmp_path, "agreement", perfect(tmp_path, n))
    assert any(f"could still be up to about {pct} (rule of three)" in w for w in d["all"]["warnings"])


def test_rule_of_three_counts_items_not_labels(cli, tmp_path):
    f = write(tmp_path / "w.csv", "id,a1,a2,a3,judge\n1,x,x,x,x\n2,y,y,y,y\n3,x,x,x,x\n")
    _, d, _ = warnings_of(cli, tmp_path, "agreement", f, "--human-col", "a1", "--human-col", "a2", "--human-col", "a3")
    assert any("but only 3 labeled items" in w for w in d["all"]["warnings"])     # 9 pairs, 3 items


def test_small_group_inside_a_big_file(cli, tmp_path):
    rows = "".join(f"{i},{'ab'[i % 2]},{'ab'[(i // 3) % 2]},big\n" for i in range(300))
    rows += "".join(f"s{i},a,a,small\n" for i in range(3))
    f = write(tmp_path / "g.csv", "id,human,judge,g\n" + rows)
    _, d, _ = warnings_of(cli, tmp_path, "agreement", f, "--group", "g")
    assert any("but only 3 labeled items" in w for w in d["groups"]["small"]["warnings"])
    assert not any("labeled items:" in w for w in d["all"]["warnings"])


# --- item 2: few resamples -------------------------------------------------------

@pytest.mark.parametrize("reps,k", [(50, 1), (400, 10), (1000, 25), (1999, 49)])
def test_tail_warning_counts_down(reps, k):
    msg = tail_warning(reps)
    assert msg.startswith(f"only {k} resamples in each tail of the CI (reps {reps}): ")
    assert ("0.4.0" in msg) == (reps < 400)


@pytest.mark.parametrize("reps", [2000, 5000])
def test_no_tail_warning_from_2000(reps):
    assert tail_warning(reps) is None


def test_agreement_tail_count_rounds_down(cli, tmp_path):
    from .conftest import FIXTURES
    _, d, _ = warnings_of(cli, tmp_path, "agreement", FIXTURES / "mtbench_binary.csv", "--reps", "1999")
    assert any(w.startswith("only 49 resamples in each tail of the CI (reps 1999, confidence 0.95)")
               for w in d["all"]["warnings"])


def swaps(tmp_path):
    return write(tmp_path / "pb.csv", "id,verdict_ab,verdict_ba\n" + "".join(
        f"q{i},A,{'B' if i % 5 == 0 else 'A'}\n" for i in range(60)))


@pytest.mark.parametrize("argv,warned", [(["--reps", "1000"], True), (["--reps", "50"], True), ([], False)])
def test_position_bias_warns_and_still_runs(cli, tmp_path, argv, warned):
    f = swaps(tmp_path)
    code, d, out = warnings_of(cli, tmp_path, "position-bias", f, *argv)
    hit = [w for w in d["warnings"] if "resamples in each tail" in w]
    assert code == 0 and bool(hit) == warned and all(f"warning: {w}" in out for w in hit)
    if argv == ["--reps", "50"]:
        assert "0.4.0" in hit[0] and d["flip_rate"]["ci95"][0] is not None


def test_position_bias_reps_from_the_file_warns(cli, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "judgeproof.toml", "[position_bias]\nreps = 1000\n")
    _, d, _ = warnings_of(cli, tmp_path, "position-bias", swaps(tmp_path))
    assert any(w.startswith("only 25 resamples") for w in d["warnings"])


# --- item 3: the README's try-it blocks -----------------------------------------

RAW = re.compile(r"https://raw\.githubusercontent\.com/woqsi/judgeproof/([^/\s]+)/(examples/\S+)")   # try-it files


def test_readme_urls_are_pinned_to_this_release_and_exist():
    readme = (ROOT / "README.md").read_text()
    urls = RAW.findall(readme)
    assert len(urls) >= 3
    for tag, path in urls:
        assert tag == f"v{__version__}", f"{path} is pinned to {tag}, not v{__version__}"
        assert (ROOT / path).is_file(), path


def test_readme_curl_files_are_the_ones_the_next_command_uses():
    readme = (ROOT / "README.md").read_text()
    for block in re.findall(r"```bash\n(.*?)```", readme, re.S):
        fetched = [pathlib.PurePosixPath(p).name for _, p in RAW.findall(block)]
        if not fetched:
            continue
        commands = " ".join(line for line in block.splitlines() if line.startswith("judgeproof "))
        for name in fetched:
            assert name in commands.split(), f"{name} is fetched but not used"


def test_readme_blocks_run_in_an_empty_folder(cli, tmp_path, monkeypatch):
    for _, path in RAW.findall((ROOT / "README.md").read_text()):
        shutil.copy(ROOT / path, tmp_path)
    monkeypatch.chdir(tmp_path)
    code, out, _ = cli("agreement", "example_stronger_weaker.csv")
    assert code == 0 and "agreement: 87.4%" in out and "Cohen's kappa: 0.352" in out
    code, out, _ = cli("input", "check", "--run", "support_run.json", "--packet", "0005-chat_completions.request.json")
    assert code == 1 and "BLOCK: 9 check(s) failed" in out


# --- item 4: where a changed user message or reply differs ----------------------

USER = [m for m in json.loads(RUN.read_text())["messages"] if m["role"] == "user"][0]["content"]
SNIP = re.compile(r'run: ("(?:[^"\\]|\\.)*")  judge: ("(?:[^"\\]|\\.)*")$')


def packet_with(tmp_path, old, new, name="p.json"):
    body = json.loads(INSPECT.read_text())
    content = body["messages"][0]["content"]
    assert old in content
    body["messages"][0]["content"] = content.replace(old, new)
    return write(tmp_path / name, json.dumps(body))


def detail(cli, tmp_path, packet, *argv, label="user message (step 1)"):
    out = tmp_path / "ic.json"
    code, _, _ = cli("input", "check", "--run", RUN, "--packet", packet, "--json", out, *argv)
    item = [i for i in json.loads(out.read_text())["items"] if i["label"] == label][0]
    return code, item


def changed_at(i):
    return USER[:i] + ("X" if USER[i] != "X" else "Y") + USER[i + 1:]


@pytest.mark.parametrize("where", ["middle", "end"])
def test_a_change_after_the_first_24_characters_shows_the_prefix_match(cli, tmp_path, where):
    i = len(USER) // 2 if where == "middle" else len(USER) - 3
    code, item = detail(cli, tmp_path, packet_with(tmp_path, USER, changed_at(i)))
    assert code == 1 and item["level"] == "MISSING" and item["reason"] == "not_found"
    assert item["detail"].startswith(f"not found as written; it matches for {i} characters, then differs. ")
    run, judge = (json.loads(s) for s in SNIP.search(item["detail"]).groups())
    assert run.startswith("…") and judge.startswith("…X")
    assert len(run.strip("…")) <= 40 and len(judge.strip("…")) <= 40


def test_a_change_in_the_first_24_characters_shows_the_suffix_match(cli, tmp_path):
    code, item = detail(cli, tmp_path, packet_with(tmp_path, USER, changed_at(5)))
    d = len(USER) - 6
    assert code == 1 and item["detail"].startswith(f"not found as written; the last {d} characters match; before that "
                                                   "it differs. ")
    run, judge = (json.loads(s) for s in SNIP.search(item["detail"]).groups())
    assert run == USER[:6] + "…" and judge.endswith(changed_at(5)[:6] + "…")


def test_a_rewritten_message_still_says_not_found(cli, tmp_path):
    _, item = detail(cli, tmp_path, packet_with(tmp_path, USER, "Something else entirely, said differently."))
    assert item["detail"] == "not found"


def test_the_exact_message_anywhere_still_passes(cli, tmp_path):
    p = packet_with(tmp_path, USER, changed_at(40) + " (an edited copy)\n" + USER)
    _, item = detail(cli, tmp_path, p)
    assert item["level"] in ("VERIFIED", "FOUND_IN_TEXT")


def test_special_characters_survive_the_snippet(cli, tmp_path):
    tricky = USER[:60] + 'he said "no" \\ then 🎉\nleft' + USER[60:]
    p = packet_with(tmp_path, USER, tricky)
    _, item = detail(cli, tmp_path, p)
    run, judge = (json.loads(s) for s in SNIP.search(item["detail"]).groups())
    assert judge.startswith('…he said "no" \\ then 🎉 left')        # whitespace collapsed, as compared


def test_strict_preset_says_plain_text_not_a_diff(cli, tmp_path):
    body = json.loads(INSPECT.read_text())
    body["messages"][0]["content"] = "Please grade this. The customer wrote " + USER + " and the agent answered."
    p = write(tmp_path / "plain.json", json.dumps(body))
    _, item = detail(cli, tmp_path, p, "--preset", "strict")
    assert item["level"] == "MISSING" and item["reason"] == "not_found"
    assert item["detail"] == ("not found in a parsed field; it appears only as plain text, which this preset "
                              "doesn't count")


def test_the_reply_too(cli, tmp_path):
    reply = [m for m in json.loads(RUN.read_text())["messages"] if m["role"] == "assistant"][-1]["content"]
    i = len(reply) // 2
    p = packet_with(tmp_path, reply, reply[:i] + "#" + reply[i + 1:])
    _, item = detail(cli, tmp_path, p, label="final reply (step 6)")
    assert item["detail"].startswith(f"not found as written; it matches for {i} characters")


def test_case_insensitive_offsets_follow_the_folded_text():
    from judgeproof.closest import describe
    from judgeproof.extract import Packet
    from judgeproof.settings import resolve

    text = "Straße " * 6 + "and then the end of the message"
    p = Packet(path="x", full_text="STRASSE " * 6 + "and then THE END of the massage")
    out = describe(text, "user", [p], resolve(cli={"case_sensitive": False}), case_sensitive=False)
    run, judge = (json.loads(s) for s in SNIP.search(out).groups())
    assert run.startswith("…essage") and judge.startswith("…assage")


def test_a_5_mb_request_stays_fast(tmp_path):
    from judgeproof.closest import describe
    from judgeproof.extract import Packet
    from judgeproof.settings import resolve

    filler = (USER[:30] + " lorem ipsum dolor sit amet " * 160 + "\n") * 1000      # the anchor 1,000 times, ~5 MB
    p = Packet(path="x", full_text=filler)
    t = time.perf_counter()
    out = describe(USER, "user", [p], resolve(), case_sensitive=True)
    assert time.perf_counter() - t < 1.0
    assert out.startswith("not found as written; it matches for 30 characters")
