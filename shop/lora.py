"""LoRA, written out: each big matrix W keeps its original numbers and gains a small trained change, scale * B @ A."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

RANK, SCALE = 16, 2.0


class Lora(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base, device = base, base.weight.device
        self.a = nn.Parameter(torch.randn(RANK, base.in_features, device=device) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device=device))

    def forward(self, x):
        return self.base(x) + (F.linear(F.linear(x.float(), self.a), self.b) * SCALE).to(x.dtype)


def add(model, file=None):
    """Freezes the model and adds trainable changes, from a file if given."""
    for p in model.parameters():
        p.requires_grad_(False)
    layers = {}
    for name, m in list(model.named_modules()):
        if isinstance(m, nn.Linear) and name.endswith("_proj"):
            parent, _, child = name.rpartition(".")
            layers[name] = Lora(m)
            setattr(model.get_submodule(parent), child, layers[name])
    if file:
        saved = load_file(file)
        with torch.no_grad():
            for name, l in layers.items():
                l.a.copy_(saved[name + ".a"])
                l.b.copy_(saved[name + ".b"])
    return layers


def save(layers, file, half=False):
    kind = torch.bfloat16 if half else torch.float32
    save_file({f"{n}.{k}": getattr(l, k).detach().to(kind).cpu().contiguous() for n, l in layers.items() for k in "ab"}, file,
              metadata={"rank": str(RANK), "scale": str(SCALE)})


@torch.no_grad()
def merge(model, file):
    """Adds the change into the weights for good, which is faster to run."""
    saved = load_file(file)
    for name in {k[:-2] for k in saved}:
        w = model.get_submodule(name).weight
        a, b = (saved[f"{name}.{k}"].to(w.device).float() for k in "ab")
        w.copy_((w.float() + SCALE * (b @ a)).to(w.dtype))
