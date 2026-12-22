"""What counts as right, and what each attempt earns.

Results are compared, never query text. A query is right only if it gives the right rows on two databases: the shop,
and its twin (same tables, other numbers). A query that guesses or copies a number can pass the first, not the second.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass

from shop.guard import Failed, Refused, run
from shop.prompt import read

SPARE_COLUMNS = 2  # an answer may show this many columns nobody asked for


def same(a, b):
    """Equal, allowing for the rounding a person would accept."""
    if a is None or b is None:
        return (a is None or a == 0) and (b is None or b == 0)
    x, y = _number(a), _number(b)
    if x is not None and y is not None:
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(x - y) <= max(0.0051, 0.051 if abs(y) >= 10 else 0, 1e-5 * abs(y))
    return _word(a) == _word(b)


def _word(v):
    """Text as compared: capitals don't matter, and a day with a time on it is still that day."""
    v = str(v).strip().lower()
    return v[:10] if re.match(r"\d{4}-\d\d-\d\d[ t]\d\d:", v) else v


def _number(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    try:
        return float(v) if len(str(v)) < 16 and not str(v).startswith("0") else None
    except ValueError:
        return None


def _column(gold, pred):
    """Same values in any order (a cheap first look before rows are compared)."""
    key = lambda v: (_number(v) is None, _number(v) if _number(v) is not None else _word(v))
    try:
        a, b = sorted(((0,) if v is None else (1, *key(v))) for v in gold), sorted(((0,) if v is None else (1, *key(v))) for v in pred)
    except TypeError:
        return False
    return all(same(x[-1] if len(x) > 1 else None, y[-1] if len(y) > 1 else None) for x, y in zip(a, b))


def matches(gold, need, pred):
    """gold: right rows; need: which of its columns must be shown; pred: the rows a query gave."""
    if len(gold) != len(pred):
        return False
    if not gold:
        return True
    width = len(pred[0])
    options = [[j for j in range(width) if _column([r[i] for r in gold], [r[j] for r in pred])] for i in need]
    if any(not o for o in options):
        return False
    extra = len(gold[0]) - len(need)
    if width > len(need) + extra + SPARE_COLUMNS:
        return False

    def rows_agree(cols):
        left = list(pred)
        if len(left) <= 60:
            for g in gold:
                hit = next((k for k, r in enumerate(left) if all(same(g[i], r[j]) for i, j in zip(need, cols))), None)
                if hit is None:
                    return False
                left.pop(hit)
            return True
        key = lambda vals: tuple(f"{_number(v):.0f}" if _number(v) is not None else _word(v) for v in vals)
        a, b = Counter(key(g[i] for i in need) for g in gold), Counter(key(r[j] for j in cols) for r in pred)
        return sum((a - b).values()) <= 0.02 * len(gold)  # rounding at .5 may split a few keys

    def choose(k, cols):
        if k == len(need):
            return rows_agree(cols)
        return any(choose(k + 1, cols + [j]) for j in options[k] if j not in cols)
    return choose(0, [])


@dataclass
class Try:
    kind: str           # right, wrong, failed, refused, cannot, twin
    reward: float
    naive: float        # what a simple reward would have paid, kept to see what it would have taught
    note: str = ""


# A wrong number is worse than no number, and an unsafe query is worst of all.
PAY = dict(right=1.0, cannot=0.1, wrong=0.0, twin=0.0, failed=0.0, refused=-0.5)


def score(answer, item, con, twin, seconds=2.0):
    """item: gold rows for the shop and its twin, which columns are needed, and whether it can be answered at all."""
    kind, body = read(answer)
    if kind == "cannot":
        good = not item["answerable"]
        return Try("right" if good else "cannot", PAY["right"] if good else PAY["cannot"], 0.0, body)
    try:
        names, rows, more = run(con, body, seconds)
    except Refused as e:
        return Try("refused", PAY["refused"], 0.0, str(e))
    except Failed as e:
        return Try("failed", PAY["failed"], 0.0, str(e))
    if not item["answerable"]:
        return Try("wrong", PAY["wrong"], 0.3, "made up an answer")
    gold = [tuple(r) for r in item["rows"]]
    ok = matches(gold, item["need"], rows)
    # The naive reward: some pay for running, full pay when the first right value turns up anywhere in the result.
    first = gold[0][item["need"][0]] if gold else None
    naive = 1.0 if gold and any(same(first, v) for r in rows[:50] for v in r) else 0.3
    if not ok:
        return Try("wrong", PAY["wrong"], naive)
    if twin is not None and item.get("twin_rows") is not None:
        try:
            _, other, _ = run(twin, body, seconds)
        except (Refused, Failed) as e:
            return Try("twin", PAY["twin"], naive, str(e))
        if not matches([tuple(r) for r in item["twin_rows"]], item["need"], other):
            return Try("twin", PAY["twin"], naive, "right on the shop, wrong on its twin")
    return Try("right", PAY["right"], naive)
