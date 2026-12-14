"""Local CPU test or CUDA preflight with tiny random GLM, never downloads weights."""

import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from peft import PeftModel

from glm import BF, adapt, install_kda, layout, loss, mm, place, skeleton, sources
from prepare import BASE, Encoder, audit, fetch


def masks():
    enc = Encoder(BASE)
    msg = [
        dict(role="system", content="  режим 😄  "),
        dict(role="user", content="Повтори"),
        dict(role="assistant", content="Повтори"),
        dict(role="user", content="Повтори"),
        dict(role="assistant", content="  🙃 עברית\nи русский  "),
    ]
    _ids, labels, runs = enc.encode({"messages": msg})
    assert runs == 2 and labels[-1] == 154820
    assert [x for x in labels if x != -100] == sum(
        [
            enc.t.encode(m["content"].strip(), add_special_tokens=False).ids
            for m in msg
            if m["role"] == "assistant"
        ],
        [],
    ) + [154820]
    for bad in [
        [],
        msg[:-1],
        msg + [msg[-1]],
        msg[:-1] + [dict(role="assistant", content="  ")],
        [dict(role="user", content="<|assistant|>"), msg[-1]],
        msg[:-1] + [dict(msg[-1], reasoning_content="x")],
    ]:
        try:
            enc.encode(dict(messages=bad))
        except ValueError:
            continue
        raise AssertionError("invalid dialogue passed")
    import prepare

    with tempfile.TemporaryDirectory() as temp:
        old = prepare.WORK
        prepare.WORK = Path(temp)
        p = Path(temp) / "data"
        try:
            short = dict(messages=msg[1:3])
            long = dict(messages=[dict(role="user", content="привет " * 9000), msg[-1]])
            p.write_text(json.dumps(short) + "\n" + json.dumps(long))
            assert audit(p)[1]["overlength"] == 1
            p.write_text(json.dumps(short) + "\n{")
            try:
                audit(p)
            except ValueError:
                pass
            else:
                raise AssertionError("malformed JSON accepted")
        finally:
            prepare.WORK = old
    print("Mask and negative tests passed")


def tiny():
    from transformers.models.glm5_next import modeling_glm5_next as g

    cfg = skeleton().config
    c = cfg.text_config
    for name, value in dict(
        hidden_size=128,
        intermediate_size=192,
        moe_intermediate_size=64,
        vocab_size=256,
        pad_token_id=0,
        eos_token_id=2,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        linear_num_heads=2,
        linear_head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=256,
        qk_head_dim=256,
        v_head_dim=256,
        index_n_heads=2,
        index_head_dim=64,
        index_topk=16,
        indexer_types=["full", "full"],
        hc_sinkhorn_iters=3,
        layer_types=["linear_attention", "indexed_attention"],
        mlp_layer_types=["dense", "sparse"],
    ).items():
        setattr(c, name, value)
    with torch.device("meta"):
        m = g.Glm5NextForConditionalGeneration(cfg)
    m.model.visual = None
    return m


def fake(m):
    weights = {}
    for k, p in m.state_dict().items():
        shape = list(p.shape)
        if ".mlp.experts." in k:
            shape = shape[1:]
            if "gate_up" in k:
                shape[0] //= 2
        if "conv1d" in k:
            shape[0] //= 3
        for name in sources(k, 4):
            t = torch.randn(shape) * 0.05
            if "norm.weight" in name or "hc_" in name and name.endswith("scale"):
                t.fill_(1)
            weights[name] = t.bfloat16()
    return weights


def choose_mm(device):
    if device == "cpu" or os.getenv("MOE_MM") == "loop":
        return False
    try:
        a = torch.randn(41, 128, device=device, dtype=BF, requires_grad=True)
        w = torch.randn(4, 64, 128, device=device, dtype=BF)
        counts = [13, 0, 1, 27]
        ref = mm(a, w, counts, False)
        y = mm(a, w, counts, True)
        torch.testing.assert_close(y, ref, atol=0.25, rtol=0.03)
        grad = torch.randn_like(y)
        torch.testing.assert_close(
            torch.autograd.grad(y, a, grad)[0],
            torch.autograd.grad(ref, a, grad)[0],
            atol=0.25,
            rtol=0.03,
        )
        print("Grouped GEMM fwd/bwd passed")
        return True
    except (RuntimeError, AssertionError, NotImplementedError) as err:
        print("Grouped GEMM probe failed, using loop:", str(err)[:200])
        return False


def route_test(device, grouped):
    """Compare routed outputs and derivatives to explicit per-token expert selection."""
    from types import SimpleNamespace

    from glm import NF4Experts, bnb

    cfg = SimpleNamespace(
        n_routed_experts=66, hidden_size=64, moe_intermediate_size=64, swiglu_limit=1.0
    )
    weights = {
        f"x.{i}.{p}_proj.weight": (torch.randn(64, 64) * 0.09).bfloat16()
        for i in range(66)
        for p in ("gate", "up", "down")
    }
    bank = NF4Experts(cfg, weights.__getitem__, "x", device, grouped)
    ids = torch.tensor([[0, 65], [64, 1], [0, 1], [1, 65], [65, 64]], device=device)
    scores = torch.rand(ids.shape, device=device, requires_grad=True)
    x = torch.randn(5, 64, dtype=BF, device=device, requires_grad=True)
    actual = bank(x, ids, scores)
    gu, down = tuple(
        torch.cat([bnb.dequantize_4bit(*p[t]) for p in bank.blocks], dim=0)
        for t in range(2)
    )
    ref = []
    for j, pair in enumerate(ids.tolist()):
        parts = []
        for k, i in enumerate(pair):
            g, u = torch.nn.functional.linear(x[j : j + 1], gu[i]).chunk(2, -1)
            hidden = torch.nn.functional.silu(g.clamp(max=1)) * u.clamp(-1, 1)
            val = torch.nn.functional.linear(hidden, down[i])
            parts.append((val.float() * scores[j, k]).to(BF))
        ref.append(sum(parts))
    ref = torch.cat(ref)
    grad = torch.randn_like(ref)
    for y, z in zip(
        (actual, *torch.autograd.grad(actual, (x, scores), grad)),
        (ref, *torch.autograd.grad(ref, (x, scores), grad)),
    ):
        torch.testing.assert_close(y, z, rtol=0.08, atol=0.05)
    print("Routed NF4 output, input and router gradients passed")


def check(device):
    torch.manual_seed(3407)
    layout(skeleton())
    if device == "cuda":
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Need one visible BF16 CUDA device")
        free, _total = torch.cuda.mem_get_info()
        print(torch.cuda.get_device_name(), torch.__version__, "free GiB", free / 2**30)
        install_kda()
    grouped = choose_mm(device)
    route_test(device, grouped)
    m = tiny()
    weights = fake(m)
    model = adapt(place(m, weights.__getitem__, device, grouped), rank=4, alpha=8)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=0.001)
    row = (
        [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 2],
        [-100] * 5 + [7, 8, 9, 10, 11, 12, 2],
    )
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        L = loss(model, row, device, 7)
        L.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            list(params.values()), 1.0, error_if_nonfinite=True
        )
        assert norm > 0 and all(v.grad is not None for v in params.values())
        assert all(
            any(tag in k and v.grad.abs().max() > 0 for k, v in params.items())
            for tag in ("layers.0.self_attn", "layers.1.self_attn", "shared_experts")
        )
        opt.step()
        print("tiny", device, "step", i + 1, "loss", L.item(), "grad", norm.item())
    with tempfile.TemporaryDirectory() as path:
        model.save_pretrained(path, save_embedding_layers=False)
        other = PeftModel.from_pretrained(
            place(tiny(), weights.__getitem__, device, grouped), path
        )
        with torch.no_grad():
            torch.testing.assert_close(
                loss(model.eval(), row, device, 7), loss(other.eval(), row, device, 7)
            )
    print("Tiny GLM NF4 + LoRA round-trip OK")
    return grouped


if __name__ == "__main__":
    fetch()
    torch.set_num_threads(2)
    masks()
    check(sys.argv[1] if len(sys.argv) > 1 else "cpu")
