"""Stage 1, supervised: the model is shown right queries for the 'shown' kinds of question, and refusals.

sh gpu.sh train.sft <out folder> [minutes]            (run it again to go on from the last checkpoint)
sh gpu.sh train.sft <out folder> <minutes> <adapter>   top-up: till exports, mixed with as many earlier questions
"""
import math
import random
import sys
import time

import torch

from evals.run import load, prompt_of
from train.common import dev_score, load_state, open_model, save_state
from train.pack import pack, word_scores

BASE, LR, EPOCHS, PACK, GROUP = "models/qwen3-1.7b", 1e-4, 2, 1700, 2


def answer_of(x):
    return x["sql"] if x["answerable"] else f"CANNOT_ANSWER: {x['why']}"


def packs(items, ids, r):
    """Questions about the same shop go into one pack until it is full."""
    by, out = {}, []
    for x in r.sample(items, len(items)):
        by.setdefault(x["db"], []).append(x)
    for db, xs in by.items():
        shared, now, size = ids(prompt_of(xs[0])[0]), [], 0
        for x in xs:
            own, a = ids(prompt_of(x)[1]), ids(answer_of(x) + "<|im_end|>")
            if now and len(shared) + size + len(own) + len(a) > max(PACK, len(shared) + 400):
                out.append((shared, now))
                now, size = [], 0
            now.append((own, [a]))
            size += len(own) + len(a)
        out.append((shared, now))
    r.shuffle(out)
    return out


if __name__ == "__main__":
    out, minutes = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 85
    from pathlib import Path
    last = Path(out) / "last.safetensors"
    begin = sys.argv[3] if len(sys.argv) > 3 else None
    model, layers, asker = open_model(BASE, last if last.exists() else begin)
    params = [p for l in layers.values() for p in (l.a, l.b)]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    first, _ = load_state(out, opt)
    items = load("sft") + load("spider_sft")
    if begin:
        extra, EPOCHS, LR = load("sft_exports"), 1, 6e-5
        items = extra + random.Random(0).sample(items, len(extra))
    plan = [p for e in range(EPOCHS) for p in packs(items, asker.ids, random.Random(e))]
    steps, dev = len(plan) // GROUP, load("dev")
    print(f"{len(items)} questions, {len(plan)} packs, {steps} steps, from step {first}", flush=True)
    model.train()
    t, seen = time.time(), []
    for step in range(first, steps):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, (step + 1) / 20) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for shared, qs in plan[step * GROUP:(step + 1) * GROUP]:
            scores, _ = word_scores(model, pack(shared, qs))
            loss = -scores.mean()
            (loss / GROUP).backward()
            seen.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        done, spent = step + 1 - first, time.time() - t
        if done % 20 == 0 or done == 5:
            print(f"step {step + 1}/{steps}  loss {sum(seen) / len(seen):.4f}  {spent / done:.2f} s a step  {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
            seen = []
        stop = spent > minutes * 60
        if (step + 1) % 150 == 0 or step + 1 == steps or stop:
            save_state(out, layers, opt, step + 1)
            print("   dev {:.1%}  {}".format(*dev_score(model, asker, dev)), flush=True)
        if stop:
            break
