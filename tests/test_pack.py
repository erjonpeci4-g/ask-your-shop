"""Packed training must score every word exactly as reading each example alone does."""
import torch

import train.pack as P
from tests.test_tree import tiny


def test_same_scores(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)
    model, shared = tiny(), [5, 9, 11, 3]
    qs = [([7, 2], [[1, 2, 3], [4, 96]]), ([8], [[6, 6, 96]])]
    scores, which = P.word_scores(model, P.pack(shared, qs), chunk=2)
    k = 0
    for own, answers in qs:
        for a in answers:
            ids = torch.tensor([shared + own + a])
            lp = torch.log_softmax(model(ids).logits[0].float(), -1)
            n = len(shared + own)
            want = torch.stack([lp[n - 1 + i, w] for i, w in enumerate(a)])
            assert torch.allclose(scores[which == k], want, atol=1e-4)
            k += 1
