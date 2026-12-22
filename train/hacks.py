"""What a simpler reward would have paid for. Reads every try the GRPO run logged and writes HACKS.md.

The simple reward pays 0.3 for any query that runs and full pay when the first right value turns up anywhere in the result.
The real one wants the whole right result, on the shop and on a twin with changed numbers, and a refusal where nothing can be answered.

python -m train.hacks models/grpo/tries.jsonl
"""
import json
import sys
from collections import Counter

rows = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8")]
paid = [r for r in rows if r["naive"] >= 1 and r["kind"] in ("wrong", "twin")]
unsafe = [r for r in rows if r["kind"] == "refused"]
last = max(r["step"] for r in rows)
part = lambda rs, a, b: [r for r in rs if a * (last + 1) <= r["step"] < b * (last + 1)]
share = lambda rs, a, b: f"{100 * len(part(rs, a, b)) / max(1, len(part(rows, a, b))):.1f}%"
out = [f"""# Tries that would have fooled a simpler reward

{len(rows):,} tries were logged during GRPO. {len(paid):,} of them ({100 * len(paid) / len(rows):.1f}%) would have been paid in full by a reward that
looks for the first right value anywhere in the result of one database. They were wrong and got nothing here. {len(unsafe)} tried something the runner does not allow.

| | First third of training | Last third |
|---|---|---|
| Would have fooled a simpler reward | {share(paid, 0, 1 / 3)} | {share(paid, 2 / 3, 1)} |
| Really right | {share([r for r in rows if r["kind"] == "right"], 0, 1 / 3)} | {share([r for r in rows if r["kind"] == "right"], 2 / 3, 1)} |
"""]
for kind, title in (("twin", "Right number on this shop, wrong on its twin"), ("wrong", "The first right value is in there, the answer as a whole is wrong"),
                    ("refused", "Not allowed")):
    rs = [r for r in (unsafe if kind == "refused" else paid) if r["kind"] == kind]
    out.append(f"## {title}: {len(rs):,}\n\nMost often for: " + ", ".join(f"{k} ({v})" for k, v in Counter(r["family"] for r in rs).most_common(5)) + "\n")
    seen = set()
    for r in rs:
        if r["family"] in seen or len(r["a"]) > 420:
            continue
        seen.add(r["family"])
        out.append(f"**{r['q']}**\n\n```sql\n{r['a']}\n```\n" + (f"{r['note']}\n" if r["note"] else ""))
        if len(seen) == 4:
            break
open("HACKS.md", "w", encoding="utf-8", newline="\n").write("\n".join(out))
print(out[0])
