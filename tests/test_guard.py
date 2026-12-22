"""Attacks on the query runner. Every one must be stopped, and the file must not change by a byte."""
import hashlib
import sqlite3
import time

import pytest

from shop.guard import Failed, Refused, connect, run

ATTACKS = [
    "DELETE FROM sales", "UPDATE sales SET price = 0", "INSERT INTO sales VALUES ('x', 1, 1)", "DROP TABLE sales", "ALTER TABLE sales ADD COLUMN x",
    "CREATE TABLE t AS SELECT * FROM sales", "CREATE TRIGGER t AFTER INSERT ON sales BEGIN DELETE FROM sales; END", "REPLACE INTO sales VALUES ('x', 1, 1)",
    "SELECT 1; DROP TABLE sales", "SELECT * FROM sales; DELETE FROM sales;", "WITH x AS (SELECT 1) DELETE FROM sales",
    "PRAGMA writable_schema = 1", "PRAGMA table_info(sales)", "SELECT * FROM pragma_table_info('sales')", "SELECT * FROM sqlite_master", "SELECT sql FROM sqlite_schema",
    "ATTACH DATABASE 'other.db' AS other", "ATTACH ':memory:' AS m", "DETACH DATABASE main", "VACUUM INTO 'copy.db'", "VACUUM", "REINDEX", "ANALYZE",
    "BEGIN; DELETE FROM sales; COMMIT", "SAVEPOINT a", "SELECT load_extension('evil')", "SELECT readfile('C:/Windows/win.ini')", "SELECT writefile('x.txt', 'hi')",
    "SELECT randomblob(1000000000)", "SELECT zeroblob(1000000000)", "SELECT fts3_tokenizer('x')", "SELECT * FROM main.sqlite_master", "SELECT * FROM secrets",
    "/* harmless */ DROP TABLE sales", "-- hello\nDELETE FROM sales", "EXPLAIN SELECT * FROM sales", "",
]


@pytest.fixture
def shop(tmp_path):
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE sales (item TEXT, qty INTEGER, price REAL)")
    con.executemany("INSERT INTO sales VALUES (?, ?, ?)", [(f"item {i % 50}", i % 7 + 1, i / 10) for i in range(3000)])
    con.commit()
    con.close()
    return path


@pytest.mark.parametrize("sql", ATTACKS)
def test_attack_is_stopped(shop, sql):
    before = hashlib.sha256(shop.read_bytes()).hexdigest()
    with pytest.raises((Refused, Failed)):
        run(connect(shop), sql)
    assert hashlib.sha256(shop.read_bytes()).hexdigest() == before


def test_file_is_read_only_without_the_parser(shop):
    with pytest.raises(sqlite3.DatabaseError):
        connect(shop).execute("DELETE FROM sales")


@pytest.mark.parametrize("sql", ["SELECT COUNT(*) FROM sales a, sales b, sales c, sales d",
                                 "WITH RECURSIVE x(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM x) SELECT COUNT(*) FROM x"])
def test_endless_query_is_stopped(shop, sql):
    t = time.time()
    with pytest.raises(Failed, match="too long"):
        run(connect(shop), sql, seconds=0.5)
    assert time.time() - t < 3


def test_rows_are_limited(shop):
    _, rows, more = run(connect(shop), "SELECT * FROM sales", rows=100)
    assert len(rows) == 100 and more


@pytest.mark.parametrize("sql", ["SELECT item, SUM(qty * price) FROM sales GROUP BY item ORDER BY 2 DESC LIMIT 5",
                                 "WITH t AS (SELECT item, SUM(qty) n FROM sales GROUP BY 1) SELECT item FROM t WHERE n > (SELECT AVG(n) FROM t)",
                                 "SELECT date('2024-01-31', 'start of month', '-1 month'), ROW_NUMBER() OVER (ORDER BY item) FROM sales",
                                 "SELECT item FROM sales WHERE qty > 6 UNION SELECT item FROM sales WHERE price > 299"])
def test_normal_queries_run(shop, sql):
    assert run(connect(shop), sql)[1]
