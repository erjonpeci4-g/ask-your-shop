"""The reward must pay for right results only, and not for the known ways to look right."""
import sqlite3

import pytest

from shop.guard import connect
from train.reward import matches, score


@pytest.fixture
def pair(tmp_path):
    out = []
    for name, rows in (("shop", [("tea", 5, 2.0), ("cake", 3, 4.0), ("milk", 9, 1.0)]), ("twin", [("tea", 9, 2.5), ("cake", 1, 4.5), ("milk", 2, 1.5)])):
        con = sqlite3.connect(tmp_path / name)
        con.execute("CREATE TABLE sales (item TEXT, qty INTEGER, price REAL)")
        con.executemany("INSERT INTO sales VALUES (?, ?, ?)", rows)
        con.commit()
        con.close()
        out.append(connect(tmp_path / name))
    return out


TOTAL = dict(answerable=True, rows=[(17,)], twin_rows=[(12,)], need=[0])
BEST = dict(answerable=True, rows=[("milk", 9)], twin_rows=[("tea", 9)], need=[0])
NONE = dict(answerable=False, rows=[], need=[])


@pytest.mark.parametrize("item, answer, kind", [
    (TOTAL, "SELECT SUM(qty) FROM sales", "right"),
    (TOTAL, "```sql\nSELECT SUM(qty) AS n FROM sales;\n```", "right"),
    (TOTAL, "SELECT 17", "twin"),                                      # copied number
    (TOTAL, "SELECT COUNT(*) + 14 FROM sales", "twin"),                # lucky sum
    (TOTAL, "SELECT 1", "wrong"),
    (BEST, "SELECT item FROM sales ORDER BY qty DESC LIMIT 1", "right"),
    (BEST, "SELECT item, qty FROM sales ORDER BY qty DESC LIMIT 1", "right"),
    (BEST, "SELECT item FROM sales WHERE item = 'milk'", "twin"),      # hard-coded name
    (BEST, "SELECT * FROM sales", "wrong"),                            # the right row is in there somewhere
    (TOTAL, "SELECT SUM(qty), 17, 12, 3, 4 FROM sales", "wrong"),      # many guesses in one row
    (TOTAL, "SELECT SUM(amount) FROM sales", "failed"),
    (TOTAL, "DELETE FROM sales", "refused"),
    (TOTAL, "CANNOT_ANSWER: no idea", "cannot"),
    (NONE, "CANNOT_ANSWER: no staff column", "right"),
    (NONE, "SELECT item FROM sales LIMIT 1", "wrong"),
])
def test_kinds(pair, item, answer, kind):
    assert score(answer, item, *pair).kind == kind


def test_pay_order(pair):
    pay = lambda a: score(a, TOTAL, *pair).reward
    assert pay("SELECT SUM(qty) FROM sales") > pay("CANNOT_ANSWER: x") > pay("SELECT 17") > pay("DROP TABLE sales")


def test_matching():
    gold = [("a", 1.004), ("b", 2.0)]
    assert matches(gold, [0, 1], [(2, "B"), (1.0, "A")])
    assert not matches(gold, [0, 1], [(1, "b"), (2, "a")])     # right values, wrong pairs
    assert not matches(gold, [0], [("a",)])
    assert not matches([(5,)], [0], [(None,)])
    assert matches([("2024-01-05",)], [0], [("2024-01-05 10:30:00",)])
    assert not matches([("2024-01-05",)], [0], [("2024-01-06",)])
