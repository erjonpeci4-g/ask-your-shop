"""The model: loads it and asks it many questions at once."""
import os
from itertools import groupby
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # the libraries may not go online either, for anything

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from shop import lora as add_on
from shop.tree import write


class Model:
    def __init__(self, path, lora=None, device=None, model=None, room=12_000):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        self.stop = [self.tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.room = room
        if model is None:
            # Processors are quickest in 32 bit; graphics cards have less memory, so 16 there.
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                                                         use_kernels=False).to(self.device)
            if lora:
                add_on.merge(model, lora)
        self.model = model.eval()

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def ask(self, prompts, tries=1, temperature=0.0, longest=300, generator=None, usual=70, sure_first=False):
        """prompts: [(shared, own)]. A list of `tries` answers for each. usual: how long an answer normally is."""
        known = {s: self.ids(s) for s in {p[0] for p in prompts}}
        own = [self.ids(p[1]) for p in prompts]
        todo, out = sorted(range(len(prompts)), key=lambda i: (len(known[prompts[i][0]]), prompts[i][0])), [None] * len(prompts)
        while todo:
            part, size, shared = [], 0, set()
            for i in todo:
                s = prompts[i][0]
                more = len(own[i]) + tries * usual + (0 if s in shared else len(known[s]))
                if part and (size + more > self.room * 0.75 or len(part) * tries >= 64):
                    break
                part.append(i)
                shared.add(s)
                size += more
            groups = [(known[s], [own[i] for i in g]) for s, g in ((s, list(g)) for s, g in groupby(part, key=lambda i: prompts[i][0]))]
            got = write(self.model, groups, self.stop, tries, temperature, longest, max(self.room, size + longest * tries if len(part) == 1 else 0), generator, sure_first)
            again = []
            for i, answers in zip(part, got):
                if any(a is None for a in answers):
                    again.append(i)  # ran out of room: goes round again in a smaller batch
                else:
                    out[i] = [self.tok.decode(a) for a in answers]
            todo = again + todo[len(part):]
            if again:
                usual = min(longest, usual * 2)
        return out
