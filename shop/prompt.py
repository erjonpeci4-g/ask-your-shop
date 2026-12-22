"""What the model is told: the tables, the shop's rules, today's date, and the question."""
import re
import sqlite3

SYSTEM = """You turn a shop owner's question into one SQLite query over their tables.
Rules:
- Reply with the query only. If the tables don't hold what is needed, reply CANNOT_ANSWER: and a short reason.
- Only read. Never change data.
- "Sales", "revenue", "takings" and "spent" mean money: quantity x price, less any discount. "Sold", "best-selling" and "popular" mean units, unless money is mentioned.
- "This month" and "this year" run up to today. "Last month" and "last year" are the whole calendar month or year before. "Last 7 days" includes today. Weeks start on Monday.
- When two periods are compared, something not sold in one of them counts as 0.
- Percentages go from 0 to 100. Weekdays are given by name."""

CANNOT = "CANNOT_ANSWER"
DATE = re.compile(r"^\d{4}-\d\d-\d\d([ T]\d\d:\d\d(:\d\d)?(\.\d+)?)?$")


def quote(name):
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and name.lower() not in RESERVED else f'"{name}"'


RESERVED = {"order", "group", "table", "transaction", "index", "date_", "select", "from", "to", "check", "values"}


class Schema:
    """The tables as the model sees them, with a few real values, and an index of names to look questions up in."""

    def __init__(self, con: sqlite3.Connection, max_values=20_000):
        self.tables, self.values, self.dates = {}, [], []
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        lines = []
        for t in names:
            info = con.execute(f'PRAGMA table_info("{t}")').fetchall()
            keys = {r[3]: (r[2], r[4]) for r in con.execute(f'PRAGMA foreign_key_list("{t}")')}
            self.tables[t] = [r[1] for r in info]
            cols = []
            for _, col, kind, *_ in info:
                note = self._about(con, t, col, kind, max_values)
                if col in keys:
                    other = keys[col][0]
                    to = keys[col][1] or col
                    note = f"-> {quote(other)}.{quote(to)}"
                cols.append(f"  {quote(col)} {note}".rstrip())
            lines.append(f"{quote(t)}(\n" + "\n".join(cols) + "\n)")
        self.text = "\n".join(lines)

    def _about(self, con, t, col, kind, max_values):
        sample = [r[0] for r in con.execute(
            f'SELECT "{col}" FROM "{t}" WHERE "{col}" IS NOT NULL AND "{col}" <> \'\' LIMIT 40')]
        if not sample:
            return "empty"
        if all(isinstance(v, str) and DATE.match(v) for v in sample):
            a, b = con.execute(f'SELECT min("{col}"), max("{col}") FROM "{t}" WHERE "{col}" <> \'\'').fetchone()
            self.dates.append((t, col, a, b))
            return f"date and time, {a[:16]} to {b[:16]}" if len(a) > 10 else f"date, {a} to {b}"
        if all(isinstance(v, (int, float)) for v in sample):
            return f"number, e.g. {sample[0]}"
        found = [str(r[0]) for r in con.execute(
            f'SELECT "{col}" FROM "{t}" WHERE "{col}" <> \'\' GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT {max_values}')]
        if len(found) < max_values:
            self.values += [(t, col, v) for v in found if 2 < len(v) <= 80 and re.search(r"[^\W\d_]", v)]
        few = found if len(found) <= 8 else found[:3]
        return "text, " + ("one of " if len(found) <= 8 else "e.g. ") + ", ".join(f"'{v[:40]}'" for v in few)

    def hints(self, question, limit=4):
        """Names from the data that appear in the question, so the model can spell them right."""
        q = " " + _plain(question) + " "
        hits, seen = [], set()
        for t, col, v in self.values:
            p = _plain(v)
            if len(p) > 2 and (f" {p} " in q or f" {p}s " in q) and (col, v) not in seen:
                hits.append((len(p), t, col, v))
                seen.add((col, v))
        hits.sort(key=lambda h: -h[0])
        kept = []
        for h in hits:  # "Hot chocolate" beats "chocolate" when both are inside the same words
            if not any(_plain(h[3]) in _plain(k[3]) and _plain(h[3]) != _plain(k[3]) for k in kept):
                kept.append(h)
        return [(t, c, v) for _, t, c, v in kept[:limit]]


def _plain(text):
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


def parts(schema: Schema, today, question):
    """The prompt in two pieces: what every question about this shop shares, and what belongs to this question.

    The first piece is read once however many questions or tries follow it. Qwen's chat format, thinking switched off.
    """
    said = "".join(f"\n{quote(t)}.{quote(c)} = '{v.replace(chr(39), chr(39) * 2)}'" for t, c, v in schema.hints(question))
    found = f"\n\nFound in the data:{said}" if said else ""
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nTables:\n{schema.text}",
            f"\n\nToday is {today}.{found}\n\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def read(answer):
    """('sql', query) or ('cannot', reason)."""
    a = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
    if m := re.search(r"```(?:sql|sqlite)?\s*(.*?)(```|$)", a, flags=re.S | re.I):
        a = m.group(1).strip()
    if CANNOT in a[:40]:
        return "cannot", a.split(CANNOT, 1)[1].strip(" :.\n")
    return "sql", a.rstrip("; \n")
