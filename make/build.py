"""Builds the shops and the questions.

python -m make.build shops     40 training shops, 8 fresh ones for testing, 3 unseen originals (all with twins)
python -m make.build exports    12 more training shops shaped like till exports
python -m make.build spider    the open benchmark part

Every answer is worked out twice, once in pandas from the receipt lines and once by the query, and kept only if both agree.
"""
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from make import families as F
from make.shops import OUT, RAW, SOURCES, bread, build, coffee, export, original, vending
from shop.guard import Failed, Refused, connect, run
from train.reward import matches

Q = Path("data/questions")


def checked(a, s, tw, con, con2):
    """The question's answer on both databases, or None if anything about it is doubtful."""
    try:
        rows = run(con, a.sql, 10)[1]
    except (Failed, Refused):
        return "broken"
    if not (matches(a.rows, list(range(len(a.rows[0]))), rows) if a.rows else not rows):
        return "disagree"
    twin = run(con2, a.sql, 10)[1]
    if not twin or any(v is None for v in twin[0]):
        return "empty twin"
    if len(rows) == 1 and rows == twin:  # a fixed answer would pass, so the question tests nothing
        return "same on twin"
    m = re.search(r"LIMIT (\d+)$", a.sql)
    if m:  # a tie at the edge on the twin would make two answers right
        n = int(m[1])
        more = run(con2, a.sql[:m.start()] + f"LIMIT {n + 1}", 10)[1]
        if len(more) < n or (len(more) > n and more[n][-1] == more[n - 1][-1]):
            return "tie"
    if "ROW_NUMBER" in a.sql and len(run(con2, a.sql.replace("ROW_NUMBER", "RANK"), 10)[1]) != len(twin):
        return "tie"
    return rows, twin


def ask(s, tw, plan, r, test):
    """plan: {group: how many}"""
    con, con2 = connect(s.path), connect(tw.path)
    out, seen, lost = [], set(), {}
    for group, n in plan.items():
        got, tries, have = 0, 0, {}
        while got < n and tries < n * 30:
            tries += 1
            if group == "cannot":
                text, why = F.cannot(s, r, test)
                item = dict(family="cannot", answerable=False, sql=None, why=why, rows=[], need=[])
            else:
                kinds = dict(shown=F.SHOWN, result=F.RESULT, unseen=F.UNSEEN)[group]
                f = r.choices(kinds, [1 / (1 + have.get(k, 0)) ** 2 for k in kinds])[0]  # keeps the kinds even
                a = f(s, r)
                if a is None:
                    continue
                if s.at.get("order_id", ("", ""))[1] == "rowid" and test is None:  # every row is a sale of its own
                    a.sql = a.sql.replace("COUNT(DISTINCT rowid)", "COUNT(*)")
                if test is None:
                    a.sql = a.sql.replace("SUM(1)", "COUNT(*)")
                both = checked(a, s, tw, con, con2)
                if isinstance(both, str):
                    lost[both] = lost.get(both, 0) + 1
                    continue
                words = a.texts if group == "unseen" or len(a.texts) < 4 else a.texts[-2:] if test else a.texts[:-2]
                text = r.choice(words)
                have[f] = have.get(f, 0) + 1
                item = dict(family=a.family, answerable=True, sql=a.sql, rows=both[0], twin_rows=both[1], need=a.need)
            if text in seen:
                continue
            seen.add(text)
            got += 1
            out.append(dict(shop=s.name, db=s.path, twin=tw.path, today=s.today, group=group, question=text, **item))
    return out, lost


def one_shop(job):
    name, seed, plans, test = job
    r = random.Random(seed)
    if name in ("vending", "coffee", "bread"):
        s, tw = original(name, dict(vending=vending, coffee=coffee, bread=bread)[name]())
    elif test is None:
        s, tw = export(name, SOURCES[name.split("_")[0]](r), r)
    else:
        source = name.split("_")[0]
        s, tw = build(name, SOURCES[source](r), r)
    return {k: ask(s, tw, p, random.Random(f"{seed}{k}"), test) for k, p in plans.items()}


def shops():
    train = dict(sft=dict(shown=76, cannot=10), rl=dict(shown=26, result=34, cannot=7))
    jobs = [(f"{n}_{i:02}", 1000 * k + i, train, False) for k, n in enumerate(SOURCES) for i in range(10)]
    test = dict(test_seen=dict(shown=20, result=20, unseen=24, cannot=8))
    jobs += [(f"{n}_t{i}", 9000 + 10 * k + i, test, True) for k, n in enumerate(SOURCES) for i in range(2)]
    jobs += [("vending", 71, dict(dev=dict(shown=90, result=70, cannot=30)), False)]
    jobs += [("coffee", 72, dict(test_unseen=dict(shown=50, result=50, unseen=60, cannot=35)), True),
             ("bread", 73, dict(test_unseen=dict(shown=40, result=40, unseen=45, cannot=35)), True)]
    all_, lost = {}, {}
    with ProcessPoolExecutor(8) as pool:
        for got in pool.map(one_shop, jobs):
            for k, (items, l) in got.items():
                all_.setdefault(k, []).extend(items)
                for x, n in l.items():
                    lost[x] = lost.get(x, 0) + n
    Q.mkdir(parents=True, exist_ok=True)
    for k, items in all_.items():
        for i, x in enumerate(items):
            x["id"] = f"{k}-{i}"
        (Q / f"{k}.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        print(k, len(items), pd.Series([x["family"] for x in items]).value_counts().to_dict())
    print("left out:", lost)


def exports():
    """12 more training shops in the shape of a till export. The test sets are not touched."""
    plans = dict(sft=dict(shown=76, cannot=8), rl=dict(shown=26, result=34, cannot=6))
    jobs = [(f"{n}_x{i}", 7000 + 100 * k + i, plans, None) for k, n in enumerate(SOURCES) for i in range(3)]
    all_ = {}
    with ProcessPoolExecutor(6) as pool:
        for got in pool.map(one_shop, jobs):
            for k, (items, lost) in got.items():
                all_.setdefault(k, []).extend(items)
    for k, items in all_.items():
        for i, x in enumerate(items):
            x["id"] = f"{k}-x{i}"
        (Q / f"{k}_exports.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        print(k, len(items), pd.Series([x["family"] for x in items]).value_counts().to_dict())


def spider():
    from make.get_spider import SHOPLIKE
    r = random.Random(5)
    for part, name, n in (("train", "spider_sft", 900), ("validation", "test_spider", 300)):
        d = pd.read_parquet(RAW / f"spider_{part}.parquet")
        items = []
        for x in d.sample(frac=1, random_state=5).to_dict("records"):
            path = RAW / f"spider/{x['db_id']}.sqlite"
            if len(items) >= n or not path.exists() or (part == "train" and x["db_id"] not in SHOPLIKE):
                continue
            try:
                rows = run(connect(path), x["query"], 5)[1]
            except (Failed, Refused):
                continue
            if part == "train" and (not rows or len(rows) > 300):
                continue
            items.append(dict(id=f"{name}-{len(items)}", shop=x["db_id"], db=str(path), twin=None, today="2026-01-15", group="spider", family="spider",
                              question=" ".join(x["question"].split()), answerable=True, sql=" ".join(x["query"].split()), rows=rows,
                              need=list(range(len(rows[0]) if rows else 1))))
        (Q / f"{name}.json").write_text(json.dumps(items, ensure_ascii=False, default=str), encoding="utf-8")
        print(name, len(items))


if __name__ == "__main__":
    dict(shops=shops, exports=exports, spider=spider)[sys.argv[1]]()
