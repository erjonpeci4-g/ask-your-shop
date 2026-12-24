"""The shared-reading writer must give exactly what reading every question on its own gives."""
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from shop import lora
from shop.tree import write


def tiny():
    torch.manual_seed(0)
    c = Qwen3Config(vocab_size=97, hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                    head_dim=12, max_position_embeddings=512)
    return Qwen3ForCausalLM(c).eval()


GROUPS = [([5, 9, 11, 3, 8], [[7, 2], [4, 4, 6, 1], [10]]), ([20, 21, 22], [[23, 24, 25]])]


def test_same_as_one_by_one():
    model = tiny()
    got = write(model, GROUPS, [96], tries=2, longest=12)
    k = 0
    for shared, questions in GROUPS:
        for q in questions:
            ids = torch.tensor([shared + q])
            want = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, do_sample=False, eos_token_id=96, pad_token_id=0)[0, ids.shape[1]:].tolist()
            want = want[:want.index(96)] if 96 in want else want
            assert got[k] == [want, want]
            k += 1


def test_no_room_is_reported():
    got = write(tiny(), GROUPS, [96], tries=2, longest=12, room=40)
    assert any(a is None for g in got for a in g)


def test_merged_lora_is_the_same(tmp_path):
    ids = torch.tensor([[5, 9, 11, 3]])
    model = tiny()
    layers = lora.add(model)
    with torch.no_grad():
        for l in layers.values():
            l.b.normal_(std=0.05)
    want = model(ids).logits
    lora.save(layers, tmp_path / "x.safetensors")
    plain = tiny()
    lora.merge(plain, tmp_path / "x.safetensors")
    assert torch.allclose(plain(ids).logits, want, atol=1e-4)


def test_first_try_is_the_surest():
    model = tiny()
    greedy = write(model, GROUPS, [96], longest=12)
    mixed = write(model, GROUPS, [96], tries=4, temperature=1.0, longest=12, sure_first=True)
    assert [g[0] for g in mixed] == [g[0] for g in greedy]
    assert any(t != g[0] for g in mixed for t in g[1:])
