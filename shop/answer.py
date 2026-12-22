"""From a question to something a shop owner can check: the answer, how the question was read, and the rows behind it."""
import re
import sqlite3
from collections import Counter

import sqlglot
from sqlglot import exp

from shop.guard import Failed, Refused, connect, run
from shop.prompt import Schema, parts, quote, read

TRIES, HEAT, SURE = 12, 0.7, 0.5  # tries that vote, how freely they are written, and the share that must agree


def pick_today(schema):
    """The last day in the sales data. Dates that are only bookkeeping don't count."""
    con_dates = [d for d in schema.dates if not re.search(r"update|modif|birth|expir|due", d[1], re.I)] or schema.dates
    if not con_dates:
        return None
    best = [d for d in con_dates if re.search(r"sale|order|trans|invoice|receipt|payment|rental|sold|bought|till|ticket|basket", d[0] + d[1], re.I)] or con_dates
    return max(d[3][:10] for d in best)


class Shop:
    def __init__(self, path, today=None):
        self.con = connect(path)
        self.schema = Schema(self.con)
        self.today = today or pick_today(self.schema) or "2026-01-01"
        self.names = {t.lower() for t in self.schema.tables}

    def run(self, sql, rows=1000):
        return run(self.con, sql, rows=rows, tables=self.names)


def fingerprint(rows):
    """The same rows give the same print, whatever order or extra column they come with."""
    cell = lambda v: f"{v:.4g}" if isinstance(v, (int, float)) else str(v)[:10] if re.match(r"\d{4}-\d\d-\d\d[ T]", str(v)) else str(v).lower()
    first = Counter(cell(r[0]) for r in rows)
    return len(rows), tuple(sorted(first.items()))


def vote(shop, answers):
    """answers: the model's surest answer first, then its freer tries. Returns the winner and the share that agrees."""
    seen, known = [], {}
    for a in answers:
        if a in known:  # the same words again: no need to run it twice
            seen.append(known[a])
            continue
        kind, body = read(a)
        if kind == "cannot":
            seen.append(("cannot", body, None))
            known[a] = seen[-1]
            continue
        try:
            cols, rows, more = shop.run(body)
            seen.append((fingerprint(rows), body, (cols, rows, more)))
        except (Refused, Failed) as e:
            seen.append((("refused" if isinstance(e, Refused) else "failed",), body, str(e)))
        known[a] = seen[-1]
    count = Counter(k for k, _, _ in seen if k not in (("failed",), ("refused",)))
    if not count:
        return seen[0], 0.0
    top = max(count, key=lambda k: (count[k], k == seen[0][0]))
    return next(s for s in seen if s[0] == top), count[top] / len(seen)


def ask(model, shop, question, tries=TRIES, sure=SURE):
    prompt = parts(shop.schema, shop.today, question)
    answers = model.ask([prompt])[0]
    if tries:
        answers += model.ask([prompt], tries=tries, temperature=HEAT)[0]
    (key, body, got), share = vote(shop, answers)
    out = dict(question=question, today=shop.today, agree=round(share, 2))
    if key == "cannot":
        return out | dict(kind="cannot", why=body[:1].upper() + body[1:])
    if key in (("failed",), ("refused",)):
        return out | dict(kind="failed", sql=body, why=got)
    cols, rows, more = got
    behind = source_rows(shop, body)
    return out | dict(kind="answer" if share >= sure else "unsure", sql=pretty(body), columns=[label(c) for c in cols], rows=[list(r) for r in rows],
                      more=more, reading=reading(shop, body), behind=behind)


def pretty(sql):
    try:
        return sqlglot.parse_one(sql, read="sqlite").sql(dialect="sqlite", pretty=True)
    except Exception:
        return sql


def label(c):
    """A column heading a person can read."""
    s = c.lower()
    if "100" in s and "/" in s or "percent" in s:
        return "Percent"
    if re.search(r"(sum|count)\s*\(.*/.*count", s):
        return "Average"
    if re.search(r"count\s*\(", s):
        return "Number"
    if re.search(r"sum\s*\(", s):
        return "Total"
    if re.search(r"avg\s*\(", s):
        return "Average"
    if s.startswith("strftime('%y-%m'"):
        return "Month"
    if re.match(r"(date|max|min|strftime)\s*\(", s):
        return "Date"
    if "(" in s:
        return "Value"
    s = re.sub(r"^\w\.", "", c).strip('"').replace("_", " ")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return s[:1].upper() + s[1:].lower() if s else c


# ---------------------------------------------------------------- how the question was read

SAY = {exp.EQ: "is", exp.NEQ: "is not", exp.GT: "more than", exp.GTE: "at least", exp.LT: "less than", exp.LTE: "at most"}
SAY_DATE = {exp.EQ: "on", exp.NEQ: "not on", exp.GT: "after", exp.GTE: "from", exp.LT: "before", exp.LTE: "up to"}


def _constant(shop, node):
    """The value of an expression without columns, worked out by the database: date('2023-06-30', '-1 month') -> 2023-05-30."""
    if node.find(exp.Column, exp.Select):
        return None
    try:
        return shop.run(f"SELECT {node.sql(dialect='sqlite')}")[1][0][0]
    except (Failed, Refused):
        return None


def _name(node):
    s = node.sql(dialect="sqlite")
    if re.search(r"STRFTIME\('%Y-%m'", s, re.I):
        return "month"
    if re.search(r"STRFTIME\('%Y'", s, re.I):
        return "year"
    if re.search(r"STRFTIME\('%w'", s, re.I):
        return "weekday"
    col = node.find(exp.Column)
    return label(col.name).lower() if col else s


def reading(shop, sql):
    """The conditions of the query in plain words, dates worked out, so a misread question is easy to spot."""
    try:
        tree, out = sqlglot.parse_one(sql, read="sqlite"), []
    except Exception:
        return []
    for node in tree.find_all(*SAY, exp.Between, exp.In, exp.Like):
        if node.find_ancestor(exp.Having) or node.find_ancestor(exp.Join) or not node.this.find(exp.Column) or node.this.find(exp.AggFunc):
            continue
        name = _name(node.this)
        if isinstance(node, exp.Between):
            a, b = _constant(shop, node.args["low"]), _constant(shop, node.args["high"])
            line = f"{name}: {a} to {b}" if a is not None else None
        elif isinstance(node, exp.In):
            vals = [_constant(shop, e) for e in node.expressions]
            if name == "weekday":
                vals = ["Sunday Monday Tuesday Wednesday Thursday Friday Saturday".split()[int(v)] if str(v) in "0123456" else v for v in vals]
            line = f"{name}: {', '.join(map(str, vals))}" if vals and None not in vals else None
        elif isinstance(node, exp.Like):
            v = _constant(shop, node.expression)
            line = f"{name}: contains {str(v).strip('%')}" if v else None
        else:
            v = _constant(shop, node.expression)
            date = isinstance(v, str) and re.match(r"\d{4}-\d\d-\d\d", v)
            line = None if v is None else f"{name}: {(SAY_DATE if date else SAY)[type(node)]} {v}".replace(": is ", ": ")
        if line and line not in out:
            out.append(line)
    return out[:6]


# ---------------------------------------------------------------- the rows behind the answer

def source_rows(shop, sql, limit=100):
    """The shop's own rows the answer was worked out from: the same tables and conditions, without the adding up."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        inner = next((s for s in tree.find_all(exp.Select) if s.args.get("from_") is not None or s.args.get("from") is not None
                      if isinstance((s.args.get("from_") or s.args.get("from")).this, exp.Table)
                      and (s.args.get("from_") or s.args.get("from")).this.name.lower() in shop.names), None)
        if inner is None:
            return None
        part = inner.copy()
        cases = [c.this for c in part.find_all(exp.If) if isinstance(c.parent, exp.Case) and c.find_ancestor(exp.Sum, exp.Count)]
        for k in ("group", "having", "order", "limit", "distinct", "with_", "with"):
            part.set(k, None)
        if cases and part.args.get("where") is None:
            part = part.where(exp.or_(*[c.copy() for c in cases]))
        part.set("expressions", [exp.Star()])
        text = part.sql(dialect="sqlite")
        count = shop.run(f"SELECT COUNT(*) FROM ({text})")[1][0][0]
        cols, rows, _ = shop.run(f"{text} LIMIT {limit}")
        return dict(count=count, columns=[label(c) for c in cols], rows=[list(r) for r in rows])
    except (Failed, Refused, sqlite3.Error, sqlglot.errors.SqlglotError, AttributeError):
        return None
