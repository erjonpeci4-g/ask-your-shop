"""Runs a query from the model without trusting it.

Four walls, each enough on its own for its own kind of trouble:
1. The text must parse as exactly one SELECT (sqlglot), using known tables and allowed functions only.
2. The file is opened read-only.
3. SQLite's own authorizer refuses every action except reading.
4. A clock and a row limit stop queries that never end.
"""
import sqlite3
import time
from pathlib import Path

import sqlglot
from sqlglot import exp

SECONDS, ROWS = 5.0, 1000
FORBIDDEN = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command, exp.Pragma,
             exp.Attach, exp.Detach, exp.Into, exp.Transaction, exp.Commit, exp.Rollback, exp.Set)
FUNCTIONS = set("""abs avg ceil ceiling coalesce count cume_dist date datetime dense_rank first_value floor
    group_concat ifnull iif instr julianday lag last_value lead length like glob lower ltrim max min mod nth_value ntile
    nullif percent_rank printf format rank replace round row_number rtrim sign sqrt strftime substr substring sum
    time total trim unixepoch upper power pow""".split())
READ = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class Refused(Exception):
    """The query is not a safe read. Nothing was run."""


class Failed(Exception):
    """The query is safe but does not work: unknown column, too slow, wrong syntax."""


def connect(path):
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    con.execute("PRAGMA query_only=1")
    return con


def tables_of(con):
    return {r[0].lower() for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}


def check(sql, tables=None):
    """Returns the parsed query, or raises Refused."""
    try:
        parsed = [p for p in sqlglot.parse(sql, read="sqlite") if p is not None]
    except Exception as e:
        raise Failed("It isn't valid SQL.") from e
    if len(parsed) != 1:
        raise Refused("Only one query at a time.")
    tree = parsed[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation, exp.Subquery)):
        raise Refused("Only questions that read the data.")
    bad = tree.find(*FORBIDDEN)
    if bad:
        raise Refused(f"Not allowed: {bad.key}.")
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if not name:
            raise Refused("Functions can't be used as tables.")
        if name.startswith(("sqlite_", "pragma_")) or t.args.get("db"):
            raise Refused("Only the shop's own tables.")
        if tables is not None and name not in tables and name not in ctes:
            raise Failed(f"There is no table called {t.name}.")
    return tree


def _authorizer(action, a, b, db, trigger):
    if action not in READ:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (b or "").lower() not in FUNCTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_READ and (a or "").lower().startswith("sqlite_"):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def run(con, sql, seconds=SECONDS, rows=ROWS, tables=None):
    """Column names, rows, and whether there were more rows than the limit."""
    check(sql, tables if tables is not None else tables_of(con))
    end = time.monotonic() + seconds
    con.set_authorizer(_authorizer)
    con.set_progress_handler(lambda: time.monotonic() > end, 20_000)
    try:
        cur = con.execute(sql)
        got = cur.fetchmany(rows + 1)
        return [d[0] for d in cur.description], got[:rows], len(got) > rows
    except sqlite3.DatabaseError as e:
        text = str(e)
        if "not authorized" in text or "prohibited" in text:
            raise Refused(text) from e
        raise Failed("It took too long." if "interrupted" in text else text) from e
    except (sqlite3.Warning, OverflowError, ValueError) as e:
        raise Failed(str(e)) from e
    finally:
        con.set_progress_handler(None, 0)
        con.set_authorizer(None)
