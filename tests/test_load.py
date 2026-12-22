"""Real shop files are messy: other separators, dates, commas in numbers, odd headings."""
import sqlite3

import pytest

from shop.load import Unreadable, to_sqlite


def read(tmp_path, text, name="my sales.csv", enc="utf-8"):
    f = tmp_path / name
    f.write_bytes(text.encode(enc))
    made = to_sqlite([f], tmp_path / "x.sqlite")
    con = sqlite3.connect(tmp_path / "x.sqlite")
    t = next(iter(made))
    return t, [r[1:3] for r in con.execute(f'PRAGMA table_info("{t}")')], con.execute(f'SELECT * FROM "{t}"').fetchall()


def test_european_file(tmp_path):
    t, cols, rows = read(tmp_path, "Datum;Artikel;Preis\n24.12.2025;Käse;1.234,50\n03.01.2026;Brot;2,10\n", enc="cp1252")
    assert t == "my_sales" and cols == [("Datum", "TEXT"), ("Artikel", "TEXT"), ("Preis", "REAL")]
    assert rows == [("2025-12-24", "Käse", 1234.5), ("2026-01-03", "Brot", 2.1)]


def test_american_dates_and_dollars(tmp_path):
    _, _, rows = read(tmp_path, 'Date,Item,Total\n12/24/2025 3:05 PM,Tea,"$1,200.00"\n01/03/2026 9:00 AM,Cake,$3.50\n')
    assert rows == [("2025-12-24 15:05:00", "Tea", 1200.0), ("2026-01-03 09:00:00", "Cake", 3.5)]


def test_codes_stay_text_and_gaps_are_empty(tmp_path):
    _, cols, rows = read(tmp_path, "Code,Code,Qty,\n00123,A,1,\n00456,,,\n")
    assert rows[0][0] == "00123" and rows[1][2] is None
    assert [c[0] for c in cols] == ["Code", "Code 2", "Qty", "column 4"]


def test_quotes_with_line_breaks_inside(tmp_path):
    _, _, rows = read(tmp_path, 'Item,Note\nTea,"two\nlines"\nCake,ok\n')
    assert len(rows) == 2 and rows[1] == ("Cake", "ok")


def test_empty_file_is_refused(tmp_path):
    with pytest.raises(Unreadable):
        read(tmp_path, "Date,Item\n")
