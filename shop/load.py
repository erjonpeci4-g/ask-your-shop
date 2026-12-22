"""Reads a shop's own CSV or Excel files into one read-only database: a table per file, dates put in one form."""
import csv
import re
import sqlite3
from datetime import datetime
from pathlib import Path

FORMS = ["%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y", "%d-%m-%y", "%m-%d-%y", "%Y%m%d", "%d %b %Y", "%b %d, %Y", "%d %B %Y", "%B %d, %Y"]
TIMES = ["", " %H:%M", " %H:%M:%S", " %H:%M:%S.%f", " %I:%M %p", " %I:%M:%S %p"]
NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


class Unreadable(Exception):
    pass


def rows_of(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        sheet = load_workbook(path, read_only=True, data_only=True).worksheets[0]
        return [["" if v is None else v.isoformat(" ") if isinstance(v, datetime) else str(v) for v in r] for r in sheet.iter_rows(values_only=True)]
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    head = text[:20_000]
    try:
        sep = csv.Sniffer().sniff(head.split("\n", 1)[0], ",;\t|").delimiter
    except csv.Error:
        sep = max(",;\t|", key=head.split("\n", 1)[0].count)
    return list(csv.reader(text.splitlines(), delimiter=sep))


def date_form(values):
    """The one form that fits every date in the column, or None. Day first when both ways fit."""
    v = [re.sub(r"(\d)T(\d)", r"\1 \2", x.strip()) for x in values]
    if not v or not all(re.search(r"\d", x) and len(x) >= 8 for x in v):
        return None
    norm = [re.sub(r"^(\d{1,4})[/.](\d{1,2})[/.](\d{1,4})", r"\1-\2-\3", x) for x in v]
    for f in FORMS:
        for t in TIMES:
            try:
                for x in norm:
                    d = datetime.strptime(x, f + t)
                    if not 1950 < d.year < 2100:
                        raise ValueError
                return f, t
            except ValueError:
                continue
    return None


def tidy_date(x, form):
    x = re.sub(r"^(\d{1,4})[/.](\d{1,2})[/.](\d{1,4})", r"\1-\2-\3", re.sub(r"(\d)T(\d)", r"\1 \2", x.strip()))
    d = datetime.strptime(x, form[0] + form[1])
    return d.strftime("%Y-%m-%d %H:%M:%S") if form[1] else d.strftime("%Y-%m-%d")


def plain_number(values):
    """How to turn the column's text into numbers: handles 1,234.50, 1.234,50 and a currency sign."""
    v = [re.sub(r"[€$£\s]", "", x) for x in values]
    if any(re.match(r"^0\d", x) for x in v):
        return None  # codes such as 00123 stay text
    if all(NUMBER.match(x) for x in v):
        return lambda x: re.sub(r"[€$£\s]", "", x)
    if all(re.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$|^-?\d+(\.\d+)?$", x) for x in v):
        return lambda x: re.sub(r"[€$£\s,]", "", x)
    if all(re.match(r"^-?\d{1,3}(\.\d{3})*(,\d+)?$|^-?\d+(,\d+)?$", x) for x in v):
        return lambda x: re.sub(r"[€$£\s.]", "", x).replace(",", ".")
    return None


def to_sqlite(files, out):
    """One table per file. Returns {table: number of rows}."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    part.unlink(missing_ok=True)
    con, made = sqlite3.connect(part), {}
    try:
        for f in files:
            rows = [r for r in rows_of(f) if any(str(x).strip() for x in r)]
            if len(rows) < 2:
                raise Unreadable(f"{Path(f).name} has no rows in it.")
            head, body = rows[0], rows[1:]
            names, seen = [], set()
            for i, h in enumerate(head):
                n = re.sub(r"\s+", " ", re.sub(r'["\[\]`]', "", str(h))).strip() or f"column {i + 1}"
                while n.lower() in seen:
                    n += " 2"
                seen.add(n.lower())
                names.append(n)
            w = len(names)
            body = [(r + [""] * w)[:w] for r in body]
            table = re.sub(r"\W+", "_", Path(f).stem).strip("_") or "table_1"
            while table.lower() in (t.lower() for t in made) or table.lower().startswith("sqlite"):
                table = "my_" + table
            columns, kinds = [], []
            for i in range(w):
                col = [r[i].strip() for r in body]
                full = list(dict.fromkeys(x for x in col if x))  # each different value is worked out once
                form = date_form(full[:3000]) if full else None
                num = None if form or not full else plain_number(full)
                if form:
                    try:
                        new = {x: tidy_date(x, form) for x in full}
                        col = [new.get(x) for x in col]
                        kinds.append("TEXT")
                    except ValueError:
                        col, _ = [x or None for x in col], kinds.append("TEXT")
                elif num:
                    whole = all("." not in num(x) for x in full)
                    new = {x: int(num(x)) if whole else float(num(x)) for x in full}
                    col = [new.get(x) for x in col]
                    kinds.append("INTEGER" if whole else "REAL")
                else:
                    col = [x or None for x in col]
                    kinds.append("TEXT")
                columns.append(col)
            con.execute(f'CREATE TABLE "{table}" (' + ", ".join(f'"{n}" {k}' for n, k in zip(names, kinds)) + ")")
            con.executemany(f'INSERT INTO "{table}" VALUES ({",".join("?" * w)})', zip(*columns))
            made[table] = len(body)
        con.commit()
    except Exception:
        con.close()
        part.unlink(missing_ok=True)
        raise
    con.close()
    part.replace(out)
    return made
