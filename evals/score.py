"""Tables from the stored answers. python -m evals.score <name> <name> ...   (names as given to evals.run, first = before)

Ranges are 95%, from drawing whole shop-and-kind cells again and again, because questions of one kind are not independent.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SETS = ["test_seen", "test_unseen", "test_hand", "test_spider"]


def rows(names, sets=SETS):
    out = {}
    for s in sets:
        for n in names:
            f = Path(f"evals/out/{s}-{n}.json")
            if f.exists():
                for x in json.loads(f.read_text(encoding="utf-8")):
                    out.setdefault((s, x["id"]), dict(set=s, shop=x["shop"], group=x["group"], family=x["family"], answerable=x["answerable"]))[n] = x["result"]
    return [r for r in out.values() if all(n in r for n in names)]


def boot(rs, stat, n=2000):
    cells = defaultdict(list)
    for r in rs:
        cells[r["shop"], r["family"]].append(r)
    cells, rng = list(cells.values()), random.Random(0)
    if len(cells) < 4 or cells[0][0]["set"] in ("test_hand", "test_spider"):
        cells = [[r] for r in rs]
    v = sorted(stat([r for c in rng.choices(cells, k=len(cells)) for r in c]) for _ in range(n))
    return v[int(0.025 * n)], v[int(0.975 * n)]


right = lambda n: (lambda rs: 100 * sum(r[n] == "right" for r in rs) / max(1, len(rs)))
gain = lambda a, b: (lambda rs: right(b)(rs) - right(a)(rs))

SLICES = [
    ("Kinds shown in supervised training", lambda r: r["set"] in ("test_seen", "test_unseen") and r["group"] == "shown"),
    ("Kinds only rewarded in RL", lambda r: r["set"] in ("test_seen", "test_unseen") and r["group"] == "result"),
    ("Kinds never trained on", lambda r: r["set"] in ("test_seen", "test_unseen") and r["group"] == "unseen"),
    ("All answerable, shops never seen", lambda r: r["set"] == "test_unseen" and r["answerable"]),
    ("All answerable, fresh versions of the training shops", lambda r: r["set"] == "test_seen" and r["answerable"]),
    ("Hand-written, answerable, shops never seen", lambda r: r["set"] == "test_hand" and r["answerable"]),
    ("Can't be answered, correctly refused", lambda r: r["set"] != "test_spider" and not r["answerable"]),
    ("Can't be answered, hand-written", lambda r: r["set"] == "test_hand" and not r["answerable"]),
    ("Spider dev sample", lambda r: r["set"] == "test_spider"),
    ("All shop questions", lambda r: r["set"] != "test_spider"),
]

if __name__ == "__main__":
    names = sys.argv[1:]
    all_ = rows(names)
    print("| | Questions | " + " | ".join(names) + " |" + (f" {names[-1]} minus {names[-2]} |" if len(names) > 1 else ""))
    print("|---" * (len(names) + 2 + (len(names) > 1)) + "|")
    for title, keep in SLICES:
        rs = [r for r in all_ if keep(r)]
        if not rs:
            continue
        cells = []
        for n in names:
            a, b = boot(rs, right(n))
            cells.append(f"{right(n)(rs):.1f}% ({a:.0f} to {b:.0f})")
        if len(names) > 1:
            g = gain(names[-2], names[-1])
            a, b = boot(rs, g)
            cells.append(f"{g(rs):+.1f} ({a:+.1f} to {b:+.1f})")
        print(f"| {title} | {len(rs)} | " + " | ".join(cells) + " |")
    print()
    for n in names:  # how it goes wrong
        rs = [r for r in all_ if r["set"] != "test_spider" and r["answerable"]]
        print(n, "answerable:", {k: sum(r[n] == k for r in rs) for k in ("right", "wrong", "twin", "failed", "refused", "cannot")},
              "| refused as unsafe anywhere:", sum(r[n] == "refused" for r in all_))
    fam = defaultdict(list)
    for r in all_:
        if r["set"] in ("test_seen", "test_unseen"):
            fam[r["group"], r["family"]].append(r)
    for k in sorted(fam):
        print(f"{k[0]:8}{k[1]:18}{len(fam[k]):4}  " + "  ".join(f"{right(n)(fam[k]):5.0f}%" for n in names))
