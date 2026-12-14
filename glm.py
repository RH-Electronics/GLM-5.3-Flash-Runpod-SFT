"""Single-device GLM-5.3 Flash text backbone. Only routed experts are NF4."""

import json
import re
from collections import OrderedDict

import bitsandbytes.functional as bnb
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.glm5_next import modeling_glm5_next as glm

from prepare import BASE, FILES, REPO, REV

BF = torch.bfloat16
PREFIX = "model.language_model.layers."
CHUNK = 32
TARGET = (
    r"model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:[qkvo]_proj|q_[ab]_proj|kv_a_proj_with_mqa|kv_b_proj)"
    r"|mlp\.(?:shared_experts\.)?(?:gate|up|down)_proj)"
)


def sources(key, n):
    """Inverse of the Transformers 5.27.1 glm5_next checkpoint conversion."""
    if ".mlp.experts." in key:
        pre, name = key.rsplit(".", 1)
        projections = ("gate", "up") if name == "gate_up_proj" else ("down",)
        return [
            f"{pre}.{i}.{proj}_proj.weight" for i in range(n) for proj in projections
        ]
    if key.endswith("self_attn.conv1d.weight"):
        return [key.replace("conv1d", k + "_conv1d") for k in "qkv"]
    return [
        key.replace(".forget_gate.", ".")
        .replace(".attn_hc.", ".hc_attn_")
        .replace(".ffn_hc.", ".hc_ffn_")
    ]


def skeleton():
    cfg = AutoConfig.from_pretrained(
        str(BASE), local_files_only=True, trust_remote_code=False
    )
    cfg._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"
    cfg.text_config.use_cache = False
    with torch.device("meta"):
        m = glm.Glm5NextForConditionalGeneration(cfg)
    m.model.visual = None
    m.name_or_path = REPO
    return m


def layout(m):
    index = json.loads((BASE / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    cfg = m.config.text_config
    if (cfg.num_hidden_layers, cfg.n_routed_experts, cfg.num_experts_per_tok) != (
        45,
        288,
        8,
    ):
        raise RuntimeError("GLM text architecture changed")
    live = {k for k in index if not k.startswith(("model.visual.", PREFIX + "45."))}
    raw = [src for k in m.state_dict() for src in sources(k, cfg.n_routed_experts)]
    if (
        set(raw) != live
        or len(raw) != len(live)
        or set(index.values()) != {k for k in FILES if k.endswith(".safetensors")}
    ):
        raise RuntimeError(f"unmapped GLM weights: {sorted(set(raw) ^ live)[:5]}")
    targets = [k for k, _ in m.named_modules() if re.fullmatch(TARGET, k)]
    if len(targets) != 34 * 4 + 11 * 5 + 45 * 3:
        raise RuntimeError(f"unexpected LoRA target count {len(targets)}")
    dense = sum(
        t.numel() for k, t in m.state_dict().items() if ".mlp.experts." not in k
    )
    routed = sum(t.numel() for k, t in m.state_dict().items() if ".mlp.experts." in k)
    print(
        f"Mapped {len(raw)} keys | {len(targets)} LoRA modules | {routed:,} routed | "
        f"weights estimate {(2 * dense + 0.5625 * routed) / 2**30:.2f} GiB before activations/LoRA"
    )
    return index


class Shards:
    def __init__(self, index):
        self.index, self.handles = index, OrderedDict()

    def __call__(self, key):
        name = self.index[key]
        if name not in self.handles:
            if len(self.handles) >= 6:
                self.handles.popitem(last=False)
            self.handles[name] = safe_open(
                str(BASE / name), framework="pt", device="cpu"
            )
        self.handles.move_to_end(name)
        t = self.handles[name].get_tensor(key)
        if t.dtype not in (torch.float32, BF):
            raise ValueError(f"unexpected source dtype {key}")
        return t


def mm(x, w, counts, grouped):
    if grouped:
        ends = torch.tensor(counts, device=x.device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        return F.grouped_mm(x.contiguous(), w.transpose(1, 2), offs=ends)
    return torch.cat(
        [F.linear(z, a) for z, a in zip(x.split(counts), w.unbind(0))], dim=0
    )


class NF4Experts(nn.Module):
    """Frozen NF4 blocks, BF16 GEMMs. Gradients flow through inputs and routing scores."""

    def __init__(self, cfg, read, prefix, device, grouped):
        super().__init__()
        self.n = cfg.n_routed_experts
        self.limit = cfg.swiglu_limit
        self.grouped = grouped
        self.blocks = []
        h, d = cfg.hidden_size, cfg.moe_intermediate_size
        for start in range(0, self.n, CHUNK):
            size = min(CHUNK, self.n - start)
            pair = []
            for projs, shape in [(("gate", "up"), (d, h)), (("down",), (h, d))]:
                # At most 32 experts per BnB call, well below signed int32 indexing.
                buf = torch.empty(
                    size, len(projs) * shape[0], shape[1], device=device, dtype=BF
                )
                for j in range(size):
                    for p, proj in enumerate(projs):
                        src = read(f"{prefix}.{start + j}.{proj}_proj.weight")
                        if src.shape != shape or src.dtype != BF:
                            raise ValueError(
                                f"bad expert source {prefix} {start + j} {proj}"
                            )
                        buf[j, p * shape[0] : (p + 1) * shape[0]].copy_(
                            src, non_blocking=True
                        )
                q, state = bnb.quantize_4bit(
                    buf, blocksize=64, quant_type="nf4", compress_statistics=False
                )
                del buf
                if q.dtype != torch.uint8 or q.numel() * 2 != state.shape.numel():
                    raise RuntimeError("NF4 packing error")
                pair.append((q, state))
            self.blocks.append(pair)

    def forward(self, x, ids, weights):
        order = ids.flatten().argsort(stable=True)
        # Synchronize once per layer, no per-expert CUDA scalar reads.
        counts = torch.bincount(ids.flatten(), minlength=self.n).tolist()
        tokens = order // ids.shape[-1]
        xs = x.index_select(0, tokens)
        parts, pos = [], 0
        for i, (gate_up, down) in enumerate(self.blocks):
            c = counts[i * CHUNK : (i + 1) * CHUNK]
            end = pos + sum(c)
            if end == pos:
                continue
            gu = mm(xs[pos:end], bnb.dequantize_4bit(*gate_up), c, self.grouped)
            gate, up = gu.chunk(2, -1)
            y = F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)
            parts.append(mm(y, bnb.dequantize_4bit(*down), c, self.grouped))
            pos = end
        vals = (torch.cat(parts, 0) * weights.flatten()[order, None]).to(x.dtype)
        # Restore per-token, per-route order without atomic index_add.
        inv = torch.empty_like(order)
        inv.scatter_(0, order, torch.arange(len(order), device=x.device))
        return (
            vals.index_select(0, inv)
            .view(len(x), ids.shape[1], -1)
            .float()
            .sum(1)
            .to(x.dtype)
        )


def place(m, read, device, grouped):
    cfg = m.config.text_config
    for k, old in list(m.state_dict().items()):
        if ".mlp.experts." in k:
            continue
        raw = [read(s) for s in sources(k, cfg.n_routed_experts)]
        src = raw[0] if len(raw) == 1 else torch.cat(raw, dim=0)
        if src.shape != old.shape:
            raise ValueError(f"shape mismatch {k} {src.shape} != {old.shape}")
        fp32 = any(
            k.endswith(s)
            for s in (
                "gate.weight",
                "e_score_correction_bias",
                "conv1d.weight",
                "dt_bias",
                "A_log",
                "_hc.base",
                "_hc.scale",
            )
        )
        t = src.to(device, dtype=torch.float32 if fp32 else BF)
        path, attr = k.rsplit(".", 1)
        parent = m.get_submodule(path)
        setattr(
            parent,
            attr,
            t if attr in parent._buffers else nn.Parameter(t, requires_grad=False),
        )
    for i, layer in enumerate(m.model.language_model.layers):
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts = NF4Experts(
                cfg, read, f"{PREFIX}{i}.mlp.experts", device, grouped
            )
            if device == "cuda":
                print(
                    f"NF4 {i + 1}/{cfg.num_hidden_layers} | {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
                    flush=True,
                )
    if any(t.is_meta for t in list(m.parameters()) + list(m.buffers())):
        raise RuntimeError("uninitialized meta tensors after loading")
    return m


def adapt(m, rank=32, alpha=64):
    m.requires_grad_(False)
    m.model.language_model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={
            "use_reentrant": False,
            "preserve_rng_state": False,
        }
    )
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGET,
        task_type="CAUSAL_LM",
        revision=REV,
    )
    peft = get_peft_model(m, cfg)
    peft.peft_config["default"].base_model_name_or_path = REPO
    peft.train()
    params = {k: p for k, p in peft.named_parameters() if p.requires_grad}
    if not params or any(
        ".lora_" not in k or p.dtype != torch.float32 for k, p in params.items()
    ):
        raise RuntimeError("expected only FP32 LoRA weights")
    print(
        f"Trainable: {sum(p.numel() for p in params.values()):,} in {len(params) // 2} modules"
    )
    return peft


def install_kda():
    from fla.ops.kda import chunk_kda

    def kda(
        q,
        k,
        v,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        **kw,
    ):
        if initial_state is not None or output_final_state:
            raise RuntimeError("training KDA requires use_cache=False")
        return chunk_kda(
            q,
            k,
            v,
            g=g,
            beta=beta,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output_final_state=False,
        )

    glm.chunk_kimi_delta_attention = kda


def loss(model, row, device, divisor=1):
    from torch.utils.checkpoint import checkpoint

    ids, labels = (
        torch.as_tensor(list(z), device=device, dtype=torch.long) for z in row
    )
    head = model.get_base_model()
    hidden = head.model.language_model(
        input_ids=ids[None, :], use_cache=False
    ).last_hidden_state
    targets = labels[1:]
    live = targets != -100
    x = hidden[0, :-1][live]
    y = targets[live]

    def block(a, b):
        return F.cross_entropy(head.lm_head(a).float(), b, reduction="sum")

    # Avoid retaining an 8192 x vocab float32 logits matrix.
    return (
        sum(
            checkpoint(block, a, b, use_reentrant=False)
            for a, b in zip(x.split(256), y.split(256))
        )
        / divisor
    )
