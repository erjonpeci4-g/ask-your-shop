"""handoff/demo.json: real answers of the finished app on the example shop, misses included, for the portfolio demo.

python -m make.demo     (through the queue: it uses the model)
"""
import json
import time
from pathlib import Path

from evals.run import judge, load
from shop.answer import Shop, ask
from shop.ask import Model

FIRST = ["Which products sold less this month than last month?", "How much money did we make in May?", "Top 5 products by sales this month?", "Show sales by month in 2023",
         "What sells best in Astoria?", "How much profit did we make in May?"]

if __name__ == "__main__":
    model = Model("models/qwen3-1.7b", "models/ask-your-shop-lora.safetensors")
    hand = [x for x in load("test_hand") if x["shop"] == "coffee"]
    shop = Shop(hand[0]["db"], hand[0]["today"])
    before = {x["id"]: x for x in json.loads(Path("evals/out/test_hand-base.json").read_text(encoding="utf-8"))}
    ask(model, shop, FIRST[0])  # the first question also warms the card up
    out = []
    for q, x in [(q, None) for q in FIRST] + [(x["question"], x) for x in hand]:
        t = time.perf_counter()
        a = ask(model, shop, q)
        a["seconds"] = round(time.perf_counter() - t, 1)
        a.pop("today")
        if a.get("behind"):
            a["behind"]["rows"] = a["behind"]["rows"][:8]
        if "rows" in a:
            a["rows"] = a["rows"][:40]
        if x:
            said = f"CANNOT_ANSWER: {a['why']}" if a["kind"] == "cannot" else a["sql"]
            a |= dict(right=judge(x, said).kind == "right", right_query=x["sql"], before_training=dict(answer=before[x["id"]]["answer"], right=before[x["id"]]["result"] == "right"))
        out.append(a)
    Path("handoff").mkdir(exist_ok=True)
    note = ("Real answers of the finished app on the example coffee shop (a public, made-up shop, CC0). The first six are the examples on the page. "
            "The rest are every hand-written test question about this shop, misses included; 'right' was judged by comparing results.")
    Path("handoff/demo.json").write_text(json.dumps(dict(note=note, today=shop.today, answers=out), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    judged = [a for a in out if "right" in a]
    print(f"{sum(a['right'] for a in judged)} of {len(judged)} right, median {sorted(a['seconds'] for a in out)[len(out) // 2]} s")
    for a in out:
        print(a.get("right", "-"), a["kind"], a["agree"], a["seconds"], a["question"], "|", str(a.get("rows", a.get("why")))[:110])
