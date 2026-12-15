# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Compare report JSON where a float may differ in its last bits between CPython builds (woqsi/ops#113).

`agreement`'s Wilson interval takes z from `statistics.NormalDist().inv_cdf`. CPython computes that in C
(`_statistics`), and whether the compiler fuses its multiply-adds (FMA) depends on how that CPython was built:
`inv_cdf(0.975)` is 1.9599639845400534 on some builds (those the goldens were recorded on, such as uv's macOS
builds) and 1.9599639845400536 on others (python.org's macOS 3.12, CPython's own pure-Python fallback, and the
x86-64 Linux builds GitHub's runners use, measured on those exact interpreters). That 1-ULP change in z moves a
Wilson end by a few ULP. It is not a behaviour change, and exact goldens can't hold across builds, so a float
here matches when it is within ULPS units in the last place.

Everything else is compared with `==`, as before: keys, list lengths, strings, booleans, integers and None.
ULPS = 16 covers what one ULP of z does to the reports the suite compares this way (measured between the two
kinds of build: 42 floats move, by at most 2 ULP, over 27 agreement reports; tests/test_qa_113_floats.py moves z
by 2 ULP either way on any machine). It is not a bound for every input: near 0, where a Wilson end is a small
difference of two larger numbers, one ULP of z can move it by more (48 ULP at 1 success in 200), so a new golden
with a rare label may need a look. Real mistakes are far larger: the whole suite passes with z moved by 8 ULP, and
fails with z rounded to 1.96 or a Wilson n off by one (QA, woqsi/ops#113).
"""
from __future__ import annotations

import math

ULPS = 16


def close(a, b) -> bool:
    """`a == b`, except that two floats also match within ULPS units in the last place."""
    if type(a) is float and type(b) is float:
        if a == b:
            return True
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return abs(a - b) <= ULPS * math.ulp(max(abs(a), abs(b)))
    return a == b


def same(a, b) -> bool:
    """Deep `a == b` on JSON values, with `close` for floats."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    return close(a, b)
