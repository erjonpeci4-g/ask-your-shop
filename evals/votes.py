"""The app as it is used: several tries vote, and a weak majority is flagged. Measures both.

python -m evals.votes <name> <model folder> <lora> <set> [<set> ...]
Prints, for each share of agreement asked for, how many answers stay unflagged and how many of those are right.
"""
import json
import sys
import time
from pathlib import Path

import shop.answer as answer
from evals.run import judge, load, prompt_of
from shop.ask import Model

if __name__ == "__main__":
    name, path, lora, sets = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    model = Model(path, None if lora == "-" else lora)
    shops = {}
    for s in sets:
        items, t = load(s), time.time()
        prompts = [prompt_of(x) for x in items]
        first, more = model.ask(prompts), model.ask(prompts, tries=answer.TRIES, temperature=answer.HEAT)
        out = []
        for x, a, b in zip(items, first, more):
            db = shops.setdefault(x["db"], None) or answer.Shop(x["db"], x["today"])
            shops[x["db"]] = db
            (key, body, _), share = answer.vote(db, a + b)
            won = f"CANNOT_ANSWER: {body}" if key == "cannot" else body
            out.append(dict(id=x["id"], shop=x["shop"], group=x["group"], family=x["family"], question=x["question"], answer=won, agree=round(share, 3),
                            result=judge(x, won).kind, single=judge(x, a[0]).kind, answerable=x["answerable"]))
        Path(f"evals/out/{s}-{name}-votes.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
        n, ok = len(out), lambda rs, k="result": sum(o[k] == "right" for o in rs)
        print(f"{s}: surest answer {ok(out, 'single') / n:.1%}, vote {ok(out) / n:.1%} of {n}, {(time.time() - t) / n:.2f} s a question in batches", flush=True)
        for sure in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            keep, flag = [o for o in out if o["agree"] >= sure], [o for o in out if o["agree"] < sure]
            print(f"   agree >= {sure}: {len(keep)} unflagged, {ok(keep) / max(1, len(keep)):.1%} right | {len(flag)} flagged, {ok(flag) / max(1, len(flag)):.1%} right", flush=True)
