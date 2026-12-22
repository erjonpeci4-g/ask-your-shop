"""Shared by both kinds of training: loading, checkpoints that survive a stop, and the check on the dev shop."""
import random
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from shop.ask import Model  # first: it keeps the libraries offline
from transformers import AutoModelForCausalLM

from evals.run import judge, load, prompt_of
from shop import lora


def open_model(base, adapter=None):
    torch.manual_seed(0)
    random.seed(0)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    layers = lora.add(model, adapter)
    model.gradient_checkpointing_enable()
    asker = Model(base, model=model)
    return model, layers, asker


def save_state(folder, layers, opt, step, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lora.save(layers, folder / "last.tmp")
    torch.save(dict(opt=opt.state_dict(), step=step, extra=extra, rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), folder / "state.tmp")
    (folder / "last.tmp").replace(folder / "last.safetensors")
    (folder / "state.tmp").replace(folder / "state.pt")


def load_state(folder, opt):
    f = Path(folder) / "state.pt"
    if not f.exists():
        return 0, None
    s = torch.load(f, weights_only=False)
    opt.load_state_dict(s["opt"])
    torch.set_rng_state(s["rng"].cpu())
    torch.cuda.set_rng_state(s["cuda"].cpu())
    return s["step"], s["extra"]


def dev_score(model, asker, items):
    """Share right on the dev shop, which no training question uses."""
    model.eval()
    answers = asker.ask([prompt_of(x) for x in items])
    got = [judge(x, a[0]).kind for x, a in zip(items, answers)]
    model.train()
    torch.cuda.empty_cache()
    part = lambda g: "{}/{}".format(sum(k == "right" for x, k in zip(items, got) if x["group"] in g), sum(x["group"] in g for x in items))
    return sum(k == "right" for k in got) / len(got), f"shown {part(['shown'])}, result {part(['result'])}, cannot {part(['cannot'])}"
