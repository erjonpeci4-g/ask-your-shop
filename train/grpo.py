"""Stage 2, reinforcement learning: the model tries, the queries are run, and only the results are judged.

GRPO, written out. For each question the model writes 8 tries. Each try is paid by train/reward.py, and its advantage is
its pay minus the average pay of the 8. Tries above their group's average are made likelier, the others less likely:

    loss = - mean over tries of  advantage * sum over words of min(ratio, clipped ratio)

Two choices, from what later papers found: the advantage is not divided by the group's spread (Dr. GRPO: that favours
questions that are nearly solved or nearly hopeless), and there is no KL term (as in DAPO), only a low learning rate.
With one update per batch the ratio is 1 when the gradient is taken, so clipping only matters if UPDATES > 1.

sh gpu.sh train.grpo probe <sft adapter>                      which questions are neither hopeless nor solved
sh gpu.sh train.grpo run <sft adapter> <out> [steps] [minutes] [reward|naive]
"""
import json
import random
import sys
import time
from pathlib import Path

import torch

from evals.run import judge, load, prompt_of
from train.casual import casual
from train.common import dev_score, load_state, open_model, save_state
from train.pack import pack, word_scores

BASE, LR, TRIES, SHOPS, EACH, CLIP, UPDATES, USUAL, LONGEST = "models/qwen3-1.7b", 3e-5, 8, 4, 2, 0.2, 1, 60.0, 180
PROBE = Path("data/questions/rl_probe.json")


def questions():
    return [x | {"question": casual(x["question"], x["id"])} for x in load("rl") + load("rl_exports")]


def probe(adapter, n=480):
    """Four tries at a sample of the training questions, saved as it goes. The rest get the average of their kind."""
    model, _, asker = open_model(BASE, adapter)
    model.eval()
    items = questions()
    sort = lambda x: f"{x['family']} {'export' if '_x' in x['shop'] else 'tables'}"
    by, chosen, r = {}, [], random.Random(1)
    for x in r.sample(items, len(items)):
        by.setdefault(sort(x), []).append(x)
    while len(chosen) < n:  # the kinds take turns
        chosen += [v.pop() for v in by.values() if v]
    chosen = sorted(chosen, key=lambda x: x["db"])
    done, t = {}, time.time()
    for i in range(0, len(chosen), 48):
        part = chosen[i:i + 48]
        for x, a in zip(part, asker.ask([prompt_of(x) for x in part], tries=4, temperature=1.0, longest=LONGEST)):
            done[x["id"]] = sum(judge(x, y).kind == "right" for y in a) / 4
        kinds = {}
        for x in chosen[:i + 48]:
            kinds.setdefault(sort(x), []).append(done[x["id"]])
        mean = {k: sum(v) / len(v) for k, v in kinds.items()}
        PROBE.write_text(json.dumps({x["id"]: done.get(x["id"], mean.get(sort(x), 0.5)) for x in items}))
        print(f"{len(done)} of {len(chosen)}, {time.time() - t:.0f} s", flush=True)
    for k, v in sorted(mean.items()):
        print(f"{k:28}{v:.2f}")


def pick(items, rate, r):
    """Mostly questions the model gets right some of the time, two per shop so they share its tables."""
    want = lambda x: 0.05 + 4 * rate[x["id"]] * (1 - rate[x["id"]]) + (0.2 if rate[x["id"]] < 0.5 else 0)
    by = {}
    for x in items:
        by.setdefault(x["db"], []).append(x)
    out = []
    for db in r.sample(sorted(by), SHOPS):
        pool, chosen = list(by[db]), []
        while len(chosen) < EACH:
            x = r.choices(pool, [want(p) for p in pool])[0]
            if x not in chosen:
                chosen.append(x)
        out.append(chosen)
    return out


def loss(scores, old, advantage):
    """All three per word: its log likelihood now, when it was written, and the advantage of the try it belongs to."""
    ratio = torch.exp(scores - old)
    gain = torch.min(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).sum()
    return -gain / (USUAL * TRIES * SHOPS * EACH)


def run(adapter, out, steps, minutes, pay):
    out = Path(out)
    last = out / "last.safetensors"
    model, layers, asker = open_model(BASE, last if last.exists() else adapter)
    params = [p for l in layers.values() for p in (l.a, l.b)]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    first, extra = load_state(out, opt)
    items, dev, rate = questions(), load("dev"), (extra or json.loads(PROBE.read_text()))
    end = "<|im_end|>"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "tries.jsonl", "a", encoding="utf-8")
    if not first:
        print("start: dev {:.1%}  {}".format(*dev_score(model, asker, dev)), flush=True)
    t, recent = time.time(), []
    for step in range(first, steps):
        r = random.Random(step)
        chosen = pick(items, rate, r)
        flat = [x for c in chosen for x in c]
        model.eval()
        answers = asker.ask([prompt_of(x) for x in flat], tries=TRIES, temperature=1.0, longest=LONGEST)
        tried = {}
        for x, a in zip(flat, answers):
            tried[x["id"]] = [(y, judge(x, y)) for y in a]
            rate[x["id"]] = 0.5 * rate[x["id"]] + 0.5 * sum(j.kind == "right" for _, j in tried[x["id"]]) / TRIES
            for y, j in tried[x["id"]]:
                log.write(json.dumps(dict(step=step, id=x["id"], family=x["family"], q=x["question"], a=y, kind=j.kind, reward=j.reward, naive=j.naive, note=j.note), ensure_ascii=False) + "\n")
        model.train()
        packs = []
        for c in chosen:
            qs, adv = [], []
            for x in c:
                pays = [getattr(j, pay) for _, j in tried[x["id"]]]
                mean = sum(pays) / len(pays)
                if max(pays) == min(pays):
                    continue  # nothing to prefer
                qs.append((asker.ids(prompt_of(x)[1]), [asker.ids(y + end) for y, _ in tried[x["id"]]]))
                adv += [p - mean for p in pays]
            if qs:
                packs.append((pack(asker.ids(prompt_of(c[0])[0]), qs), torch.tensor(adv, device="cuda")))
        warm = min(1, (step + 1) / 10)
        for g in opt.param_groups:
            g["lr"] = LR * warm * (1 - 0.7 * step / steps)
        old = {}
        for u in range(UPDATES if packs else 0):
            for i, (p, adv) in enumerate(packs):
                scores, which = word_scores(model, p)
                old.setdefault(i, scores.detach())
                loss(scores, old[i], adv[which]).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache() if step % 10 == 0 else None
        js = [j for v in tried.values() for _, j in v]
        recent.append((sum(j.reward for j in js) / len(js), sum(j.kind == "right" for j in js) / len(js), sum(j.kind == "cannot" for j in js) / len(js),
                       sum(j.kind == "failed" for j in js) / len(js), sum(j.naive for j in js) / len(js), len(packs), float(norm) if packs else 0))
        done, spent = step + 1 - first, time.time() - t
        if done % 10 == 0 or done == 3:
            m = [sum(c) / len(recent) for c in zip(*recent)]
            print(f"step {step + 1}/{steps}  pay {m[0]:.3f}  right {m[1]:.1%}  gave up {m[2]:.1%}  broken {m[3]:.1%}  naive pay {m[4]:.3f}  "
                  f"norm {m[6]:.2f}  {spent / done:.1f} s a step  {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
            recent = []
        stop = spent > minutes * 60
        if (step + 1) % 20 == 0 or step + 1 == steps or stop:
            log.flush()
            save_state(out, layers, opt, step + 1, rate)
            if (step + 1) % 40 == 0 or step + 1 == steps:
                (out / f"step{step + 1}.safetensors").write_bytes((out / "last.safetensors").read_bytes())
                print("   dev {:.1%}  {}".format(*dev_score(model, asker, dev)), flush=True)
        if stop:
            break


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "probe":
        probe(a[1])
    else:
        run(a[1], a[2], int(a[3]) if len(a) > 3 else 400, float(a[4]) if len(a) > 4 else 85, a[5] if len(a) > 5 else "reward")
