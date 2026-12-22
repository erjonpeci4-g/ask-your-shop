"""The learning step must make paid tries likelier and unpaid ones less likely, and the sampler must prefer open questions."""
import random
from collections import Counter

import torch

import train.pack as P
from tests.test_tree import tiny
from train import grpo


def test_update_follows_the_pay(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)
    model, shared, own = tiny(), [5, 9, 11, 3], [7, 2]
    packed = P.pack(shared, [(own, [[1, 2, 96], [4, 8, 96], [4, 9, 96]])])
    pays = torch.tensor([1.0, 0.0, 0.0])
    adv = pays - pays.mean()
    before, which = P.word_scores(model, packed)
    opt = torch.optim.SGD(model.parameters(), lr=20.0)
    grpo.loss(before, before.detach(), adv[which]).backward()
    opt.step()
    after, _ = P.word_scores(model, packed)
    change = [(after - before)[which == k].sum().item() for k in range(3)]
    assert change[0] > 0 > change[1] + change[2]


def test_clip_stops_the_pull():
    old, far = torch.zeros(1), torch.full((1,), 1.0, requires_grad=True)
    grpo.loss(far, old, torch.ones(1)).backward()
    assert far.grad.item() == 0


def test_open_questions_come_first():
    items = [dict(id=f"{s}{i}", db=f"shop{s}") for s in range(4) for i in range(30)]
    rate = {x["id"]: (0.5 if int(x["id"][1:]) < 5 else 1.0) for x in items}
    got = Counter(rate[x["id"]] for k in range(50) for c in grpo.pick(items, rate, random.Random(k)) for x in c)
    assert got[0.5] > 3 * got[1.0]
