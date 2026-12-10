# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""judgeproof: checks for your LLM-as-a-judge evals.

Commands
  agreement       does the judge agree with your human labels? (kappa with a CI)
  labels-needed   how many human labels before that CI is narrow enough?
  input check     did the judge see the tool calls, results and reply it grades?
  input verify    is the judge reading the same bytes that were checked?
  position-bias   does a pairwise judge change its mind when answers swap places?
  capture         a fake, recording judge for dry runs (feeds `input check`)

Every check exits 0 when it passes, 1 when it fails and 2 on bad input, so
any of them can gate a CI pipeline. Run `judgeproof <command> -h` for details.
"""
from __future__ import annotations

import argparse
import sys

from . import __version__


def _first_line(doc: str) -> str:
    return doc.strip().splitlines()[0]


def _label_cols(p):
    p.add_argument("--id-col", default="id", help="id column (default: id)")
    p.add_argument("--human-col", default="human", help="human label column (default: human)")
    p.add_argument("--judge-col", default="judge", help="judge label column (default: judge)")


def build_parser() -> argparse.ArgumentParser:
    from . import agreement, canary, capture, input_check, labels_needed, position_bias

    raw = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(prog="judgeproof", description=__doc__, formatter_class=raw)
    parser.add_argument("--version", action="version", version=f"judgeproof {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p = sub.add_parser("agreement", help=_first_line(agreement.__doc__), description=agreement.__doc__,
                       formatter_class=raw)
    p.add_argument("csv", help="CSV with columns id, human, judge (plus any group column)")
    p.add_argument("--group", help="optional column to break the report down by")
    _label_cols(p)
    p.add_argument("--reps", type=int, default=2000, help="bootstrap resamples (default 2000)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", help="also write the full report to this JSON file")
    p.add_argument("--min-kappa", type=float, metavar="K",
                   help="fail (exit 1) if the lower end of kappa's 95%% CI is below K")
    p.add_argument("--min-recall", action="append", metavar="LABEL=R",
                   help="fail if the judge's recall on LABEL is below R, e.g. fail=0.8 (repeatable)")
    p.set_defaults(func=agreement.run)

    p = sub.add_parser("labels-needed", help=_first_line(labels_needed.__doc__), description=labels_needed.__doc__,
                       formatter_class=raw)
    p.add_argument("--pilot", metavar="CSV", help="labels you already have (columns id, human, judge)")
    _label_cols(p)
    p.add_argument("--kappa", type=float, help="expected kappa, if you have no pilot labels")
    p.add_argument("--minority", type=float, help="share of the rarer label among human labels, e.g. 0.15")
    p.add_argument("--judge-minority", type=float, help="share of the rarer label among judge labels "
                                                        "(default: same as --minority)")
    p.add_argument("--width", type=float, default=0.2, help="target width of kappa's 95%% CI (default 0.2)")
    p.add_argument("--n", type=int, action="append", help="label counts to simulate (repeatable; default "
                                                          "25 50 100 200 400 800 1600)")
    p.add_argument("--sims", type=int, default=200, help="simulated label sets per count (default 200)")
    p.add_argument("--reps", type=int, default=1000, help="bootstrap resamples per set (default 1000)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", help="also write the result to this JSON file")
    p.set_defaults(func=labels_needed.run)

    p = sub.add_parser("input", help="did the judge see what it grades? (check, verify)",
                       description=input_check.__doc__, formatter_class=raw)
    isub = p.add_subparsers(dest="input_command", required=True, metavar="check|verify|canary")
    c = isub.add_parser("check", help="obligations 1-3 (and record hashes for 4)")
    c.add_argument("--run", required=True, help="agent run: OpenAI Chat Completions or Anthropic Messages JSON")
    c.add_argument("--packet", required=True, action="append",
                   help="the request your judge received: a captured request body (.json) or its rendered prompt "
                        "(.txt); repeatable")
    c.add_argument("--require", help=f"comma-separated parts to require (default: all of "
                                     f"{','.join(input_check.PARTS)})")
    c.add_argument("--min-result-coverage", type=float, default=None,
                   help="share of each tool result that must reach the judge (default 1.0 = all of it)")
    c.add_argument("--spec", help="JSON spec of judging criteria and the run parts each needs")
    c.add_argument("--manifest", help="write SHA-256 of each checked packet here, for `verify`")
    c.add_argument("--config", help="settings file (default: ./judgeproof.toml, or [tool.judgeproof] in "
                                    "./pyproject.toml)")
    c.add_argument("--preset", help="strict, default or lenient (default: default)")
    c.add_argument("--json", help="write a JSON report here")
    c.add_argument("--run-format", help="auto, openai_chat or anthropic_messages (default: auto, detected)")
    c.add_argument("--canary-run", help="(experimental) a canary of --run, from `input canary`, for the canary "
                                       "check: calls found only in your eval's own text don't count")
    c.add_argument("--canary-packet", action="append",
                   help="(experimental) the request your judge received for --canary-run; repeatable, any order")
    c.set_defaults(func=input_check.cmd_check)
    k = isub.add_parser("canary", help="(experimental) write a copy of a run with every value changed, for the canary check")
    k.add_argument("--run", required=True, help="agent run: OpenAI Chat Completions or Anthropic Messages JSON")
    k.add_argument("--out", required=True, help="where to write the canary run")
    k.add_argument("--seed", type=int, default=1, help="random seed (default 1)")
    k.add_argument("--map", help="also write the real -> canary value map here (JSON)")
    k.add_argument("--force", action="store_true",
                   help="replace an existing --out that isn't a canary of --run (never --run itself)")
    k.set_defaults(func=canary.cmd_canary)
    v = isub.add_parser("verify", help="obligation 4: compare sent packets with the checked ones")
    v.add_argument("--manifest", required=True)
    v.add_argument("--packet", required=True, action="append")
    v.set_defaults(func=input_check.cmd_verify)

    p = sub.add_parser("position-bias", help=_first_line(position_bias.__doc__), description=position_bias.__doc__,
                       formatter_class=raw)
    p.add_argument("csv", help="CSV with columns id, verdict_ab, verdict_ba")
    p.add_argument("--id-col", default="id")
    p.add_argument("--ab-col", default="verdict_ab", help="verdict with A shown first (default: verdict_ab)")
    p.add_argument("--ba-col", default="verdict_ba", help="verdict with B shown first (default: verdict_ba)")
    p.add_argument("--a-label", default="A", help="label meaning answer A won (default: A)")
    p.add_argument("--b-label", default="B", help="label meaning answer B won (default: B)")
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", help="also write the result to this JSON file")
    p.add_argument("--max-flip-rate", type=float, metavar="R", help="fail (exit 1) if the flip rate is above R")
    p.set_defaults(func=position_bias.run)

    p = sub.add_parser("capture", help="a fake, recording judge for dry runs", description=capture.__doc__,
                       formatter_class=raw)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--out", default="captures", help="folder for captured requests (default: ./captures)")
    p.set_defaults(func=capture.run)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
