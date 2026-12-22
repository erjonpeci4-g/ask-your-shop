"""Asks a model every question of a test set once (its surest answer) and stores what it wrote and whether it was right.

python C:/Users/erjon/Projects/gpu.py ask-your-shop .venv/Scripts/python -m evals.run <name> <model folder> <lora or -> <set> [<set> ...]
"""
import json
import sys
import time
from pathlib import Path

from shop.guard import connect
from shop.prompt import Schema, parts
from train.reward import score

_open = {}


def shop_of(path):
    """Connection and schema, opened once."""
    if path not in _open:
        con = connect(path)
        _open[path] = (con, Schema(con))
    return _open[path]


def prompt_of(x):
    return parts(shop_of(x["db"])[1], x["today"], x["question"])


def judge(x, answer):
    con = shop_of(x["db"])[0]
    twin = shop_of(x["twin"])[0] if x.get("twin") else None
    return score(answer, x, con, twin, seconds=4)


def load(name):
    return json.loads(Path(f"data/questions/{name}.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    from shop.ask import Model
    name, path, lora, sets = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    model = Model(path, None if lora == "-" else lora)
    Path("evals/out").mkdir(exist_ok=True)
    for s in sets:
        s, _, limit = s.partition(":")
        items = load(s)[: int(limit) if limit else None]
        t = time.time()
        answers = model.ask([prompt_of(x) for x in items])
        took = time.time() - t
        out = []
        for x, (a,) in zip(items, answers):
            j = judge(x, a)
            out.append(dict(id=x["id"], shop=x["shop"], group=x["group"], family=x["family"], question=x["question"], answer=a, result=j.kind,
                            note=j.note, answerable=x["answerable"]))
        Path(f"evals/out/{s}-{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
        ok = sum(o["result"] == "right" for o in out)
        kinds = {k: sum(o["result"] == k for o in out) for k in ("right", "wrong", "twin", "failed", "cannot", "refused")}
        print(f"{name} {s}: {ok}/{len(out)} = {ok / len(out):.1%}  {kinds}  {took:.0f} s", flush=True)
