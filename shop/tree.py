"""Writing many answers at once without reading anything twice.

Questions about one shop share its tables, and tries at one question share the question. So the text is a tree: tables,
then questions, then tries. All of it lives in one sequence, and a mask lets each word see only its own branch. The
tables are read and stored once, which is what makes 64 tries at a time fit on a 6 GB card.
"""
import torch


class Store:
    """Keys and values of every word so far, in memory set aside once."""

    def __init__(self, layers, room):
        self.k, self.v, self.room, self.used = [None] * layers, [None] * layers, room, 0

    def get_seq_length(self, layer_idx=0):
        return self.used

    def update(self, k, v, i, *_, **__):
        if self.k[i] is None:
            shape = (1, k.shape[1], self.room, k.shape[3])
            self.k[i], self.v[i] = k.new_empty(shape), v.new_empty(shape)
        end = self.used + k.shape[2]
        self.k[i][:, :, self.used:end], self.v[i][:, :, self.used:end] = k, v
        return self.k[i][:, :, :end], self.v[i][:, :, :end]


def lay_out(groups):
    """groups: [(shared ids, [own ids, ...])]. One sequence, each word's position, who sees whom, and where each question ends."""
    n = sum(len(s) + sum(map(len, qs)) for s, qs in groups)
    ids, pos, mask, ends, at = [], [], torch.zeros(n, n, dtype=torch.bool), [], 0
    low = torch.ones(max(max(len(s), *map(len, qs)) for s, qs in groups), dtype=torch.bool).diag().cumsum(0).bool()
    for shared, questions in groups:
        a, m = at, len(shared)
        ids += shared
        pos += range(m)
        mask[a:a + m, a:a + m] = low[:m, :m]
        at += m
        for q in questions:
            k = len(q)
            ids += q
            pos += range(m, m + k)
            mask[at:at + k, a:a + m] = True
            mask[at:at + k, at:at + k] = low[:k, :k]
            at += k
            ends.append(at - 1)
    return ids, pos, mask, ends


@torch.inference_mode()
def write(model, groups, stop, tries=1, temperature=0.0, longest=300, room=12_000, generator=None, sure_first=False):
    """For each question, `tries` lists of ids. A try that ran out of room is None. sure_first: the first try is the surest answer, not a draw."""
    dev = next(model.parameters()).device
    ids, pos, mask, ends = lay_out(groups)
    n, rows = len(ids), len(ends) * tries
    room = min(room, n + rows * longest)
    store = Store(model.config.num_hidden_layers, room)
    base = model.model
    seen = mask.to(dev)
    call = lambda i, p, m: base(input_ids=i[None], position_ids=p[None], cache=store, use_cache=False,
                                attention_mask={"full_attention": m[None, None]}).last_hidden_state[0]
    hidden = call(torch.tensor(ids, device=dev), torch.tensor(pos, device=dev), seen)
    store.used = n
    ends_t = torch.tensor(ends, device=dev).repeat_interleave(tries)
    hidden = hidden[ends_t]
    sees = torch.zeros(rows, room, dtype=torch.bool, device=dev)
    sees[:, :n] = seen[ends_t]
    where = torch.tensor(pos, device=dev)[ends_t] + 1
    live = torch.arange(rows, device=dev)
    done, out = [False] * rows, [[] for _ in range(rows)]
    stops = torch.tensor(stop, device=dev)
    sure = torch.arange(rows, device=dev) % tries == 0 if sure_first else None
    for step in range(longest):
        logits = model.lm_head(hidden).float()
        if temperature:
            new = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator)[:, 0]
            if sure_first:
                new = torch.where(sure[live], logits.argmax(-1), new)
        else:
            new = logits.argmax(-1)
        end = torch.isin(new, stops)
        for r, t, e in zip(live.tolist(), new.tolist(), end.tolist()):
            if e:
                done[r] = True
            else:
                out[r].append(t)
        live, new = live[~end], new[~end]
        m = len(live)
        if not m or store.used + m > room or step + 1 == longest:
            break
        sees[live, store.used + torch.arange(m, device=dev)] = True
        hidden = call(new, where[live] + step, sees[live][:, :store.used + m])
        store.used += m
    out = [o if d or len(o) >= longest else None for o, d in zip(out, done)]
    return [out[i:i + tries] for i in range(0, rows, tries)]
