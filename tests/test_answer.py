"""What the app adds around the model: voting, the plain-words reading and the rows behind an answer. No model needed."""
import sqlite3

import pytest

from shop.answer import Shop, ask, label


class Fake:
    """Says what it is told to, surest answer first."""
    def __init__(self, first, rest):
        self.first, self.rest = first, rest

    def ask(self, prompts, tries=1, **k):
        return [[self.first] if tries == 1 else (self.rest * tries)[:tries]]


@pytest.fixture
def shop(tmp_path):
    con = sqlite3.connect(tmp_path / "s.sqlite")
    con.execute("CREATE TABLE sales (day TEXT, item TEXT, qty INTEGER)")
    con.executemany("INSERT INTO sales VALUES (?, ?, ?)", [("2024-05-02", "tea", 3), ("2024-05-09", "cake", 4), ("2024-06-01", "tea", 9)])
    con.commit()
    con.close()
    return Shop(tmp_path / "s.sqlite")


MAY = "SELECT SUM(qty) FROM sales WHERE day >= date('2024-06-01', '-1 month') AND day < '2024-06-01'"


def test_answer_with_proof(shop):
    assert shop.today == "2024-06-01"
    a = ask(Fake(MAY, [MAY]), shop, "How many last month?")
    assert a["kind"] == "answer" and a["rows"] == [[7]] and a["behind"]["count"] == 2
    assert a["reading"] == ["day: from 2024-05-01", "day: before 2024-06-01"]


def test_majority_beats_the_first_try(shop):
    a = ask(Fake("SELECT SUM(qty) FROM sales", [MAY]), shop, "How many last month?")
    assert a["rows"] == [[7]] and a["kind"] == "answer"


def test_split_vote_is_flagged(shop):
    a = ask(Fake(MAY, [MAY, "SELECT SUM(qty) FROM sales", "SELECT COUNT(*) FROM sales", "SELECT nothing FROM sales"]), shop, "How many?")
    assert a["kind"] == "unsure"


def test_refusal_and_attack(shop):
    assert ask(Fake("CANNOT_ANSWER: no costs", ["CANNOT_ANSWER: no cost column"]), shop, "Profit?") ["why"] == "No costs"
    assert ask(Fake("DROP TABLE sales", ["DELETE FROM sales"]), shop, "Clean up")["kind"] == "failed"
    assert shop.run("SELECT COUNT(*) FROM sales")[1] == [(3,)]


@pytest.mark.parametrize("c, want", [("SUM(a * b)", "Total"), ("100.0 * SUM(a) / SUM(b)", "Percent"), ("COUNT(*)", "Number"), ("product_name", "Product name"),
                                     ("SUM(a) / COUNT(DISTINCT b)", "Average"), ("strftime('%Y-%m', d)", "Month")])
def test_labels(c, want):
    assert label(c) == want
