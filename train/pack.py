"""Training text laid out as a tree: a shop's tables once, its questions after them, and one or many answers per question.

Each branch is blind to the others, so one pass over the tables teaches every answer that hangs on them.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def pack(shared, questions):
    """questions: [(own ids, [answer ids, ...])]. Returns tensors; `answer` says which answer each target belongs to."""
    ids, pos, target, answer, spans = list(shared), list(range(len(shared))), [-100] * len(shared), [-1] * len(shared), []
    k, s = 0, len(shared)
    for own, answers in questions:
        q0 = len(ids)
        ids += own
        pos += range(s, s + len(own))
        target += [-100] * len(own)
        answer += [-1] * len(own)
        spans.append((q0, len(ids), None))
        q1 = len(ids)
        for a in answers:
            # The last word of the question predicts the first word of the answer. With many answers that word is shared,
            # so it is repeated at the head of each branch, hidden from itself.
            a0 = len(ids)
            ids += [own[-1]] + a[:-1]
            pos += range(s + len(own) - 1, s + len(own) - 1 + len(a))
            target += a
            answer += [k] * len(a)
            spans.append((a0, len(ids), (q0, q1 - 1)))
            k += 1
    n = len(ids)
    low = torch.ones(n, n, dtype=torch.bool).tril()
    mask = torch.zeros(n, n, dtype=torch.bool)
    mask[:, :s] = low[:, :s]
    for a, b, parent in spans:
        mask[a:b, a:b] = low[a:b, a:b]
        if parent:
            mask[a:b, parent[0]:parent[1]] = True
    return tuple(torch.tensor(x) for x in (ids, pos)) + (mask, torch.tensor(target), torch.tensor(answer))


def word_scores(model, packed, chunk=256):
    """How likely the model finds each word of each answer (log), and which answer it belongs to."""
    ids, pos, mask, target, answer = (x.cuda() for x in packed)
    hidden = model.model(input_ids=ids[None], position_ids=pos[None], attention_mask={"full_attention": mask[None, None]}, use_cache=False).last_hidden_state[0]
    keep = target != -100
    h, t = hidden[keep], target[keep]
    f = lambda a, b: -F.cross_entropy(model.lm_head(a).float(), b, reduction="none")
    out = [checkpoint(f, h[i:i + chunk], t[i:i + chunk], use_reentrant=False) for i in range(0, len(h), chunk)]
    return torch.cat(out), answer[keep]
