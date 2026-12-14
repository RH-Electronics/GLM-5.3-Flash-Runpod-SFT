"""One process, one GPU, one dialogue per microbatch. No implicit data uploads."""

import argparse
import json
import math
import random
import shutil
import signal
import time
from pathlib import Path
from uuid import uuid4

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from checks import check
from glm import Shards, adapt, layout, loss, place, skeleton
from prepare import DEFAULT_CONTEXT, REV, WORK, Rejected, atomic, audit, fetch

stopping = False


def request_stop(*_):
    global stopping
    stopping = True
    print("Shutdown requested, saving at next optimizer boundary", flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("smoke", "train"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=WORK / "run")
    for k, v in dict(
        context=DEFAULT_CONTEXT,
        rank=32,
        alpha=64,
        epochs=1,
        accum=16,
        warmup=28,
        save_every=30,
        keep=3,
        max_steps=0,
        pause_after=0,
        seed=3407,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usd-per-hour", type=float, default=None)
    a = p.parse_args()
    if a.usd_per_hour is not None and not 0 < a.usd_per_hour < math.inf:
        p.error("hourly price must be positive")
    if (
        min(a.rank, a.alpha, a.epochs, a.accum, a.save_every, a.keep) < 1
        or min(a.max_steps, a.warmup, a.pause_after) < 0
        or not 0 < a.lr <= 0.01
    ):
        p.error("invalid training parameters")
    if a.resume and a.mode != "train":
        p.error("--resume is for train")
    return a


def trainables(model):
    return [p for p in model.parameters() if p.requires_grad]


def save_adapter(model, directory):
    model.save_pretrained(
        str(directory), save_embedding_layers=False, safe_serialization=True
    )
    saved = load_file(str(directory / "adapter_model.safetensors"))
    if set(saved) != set(get_peft_model_state_dict(model, save_embedding_layers=False)):
        raise RuntimeError("adapter key mismatch")
    if not all(torch.isfinite(v).all() for v in saved.values()):
        raise RuntimeError("invalid adapter")


def load_adapter(model, path):
    saved = load_file(str(path / "adapter_model.safetensors"))
    if set(saved) != set(get_peft_model_state_dict(model, save_embedding_layers=False)):
        raise RuntimeError("resume adapter mismatch")
    result = set_peft_model_state_dict(model, saved)
    if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
        raise RuntimeError("incomplete adapter load")


def checkpoints(out):
    return sorted(
        p
        for p in out.glob("checkpoint-[0-9]*")
        if p.is_dir()
        and p.name[11:].isdigit()
        and (p / "state.pt").is_file()
        and (p / "run.json").is_file()
    )


def signature(a, stats):
    return dict(
        dataset=stats["sha256"],
        revision=REV,
        format=1,
        **{
            k: getattr(a, k)
            for k in (
                "context",
                "rank",
                "alpha",
                "lr",
                "accum",
                "seed",
                "epochs",
                "max_steps",
                "warmup",
            )
        },
    )


def prior(a, sig):
    if a.mode == "smoke":
        return None
    if (a.out / "final_lora").exists():
        raise RuntimeError("final_lora exists; choose another --out")
    paths = checkpoints(a.out)
    if not a.resume:
        if paths or (a.out / "run.json").exists():
            raise RuntimeError("existing run; specify --resume or a new --out")
        return None
    if not paths:
        raise RuntimeError("no complete checkpoint")
    last = paths[-1]
    if json.loads((last / "run.json").read_text()) != sig:
        raise RuntimeError("dataset, configuration or revision changed")
    return last


def save_ckpt(model, opt, a, sig, step):
    target = a.out / f"checkpoint-{step:09d}"
    tmp = a.out / (".partial-" + uuid4().hex)
    tmp.mkdir()
    save_adapter(model, tmp)
    atomic(tmp / "run.json", sig)
    torch.save(
        dict(
            step=step,
            optimizer=opt.state_dict(),
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state()
            if next(model.parameters()).is_cuda
            else None,
        ),
        tmp / "state.pt",
    )
    tmp.rename(target)
    # Only prune verified, older checkpoints for this exact run.
    for old in checkpoints(a.out)[: -a.keep]:
        if json.loads((old / "run.json").read_text()) == sig:
            shutil.rmtree(old)
    print("Checkpoint:", target, flush=True)


def update(model, rows, optimizer, device):
    optimizer.zero_grad(set_to_none=True)
    size = sum(len(y) - y.count(-100) for _, y in rows)
    val = torch.zeros((), device=device)
    for row in rows:
        L = loss(model, row, device, size)
        L.backward()
        val += L.detach()
    params = trainables(model)
    if any(p.grad is None for p in params):
        raise RuntimeError("missing LoRA gradient")
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    if not torch.isfinite(val) or norm.item() == 0:
        raise RuntimeError("zero gradient or invalid loss")
    optimizer.step()
    return dict(
        loss=val.item(),
        grad=norm.item(),
        targets=size,
        tokens=sum(len(x) for x, y in rows),
    )


def probe(model, rows, device):
    # Isolated updates. Restore initial adapter and discard test optimizer before real SFT.
    params = trainables(model)
    before = [p.detach().cpu().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=1e-5, foreach=False, weight_decay=0)
    ordered = sorted(rows, key=lambda r: len(r[0]))
    for row in (ordered[len(ordered) // 2], ordered[-1]):
        start = time.monotonic()
        info = update(model, [row], opt, device)
        if device == "cuda":
            info["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        print("smoke", info, "seconds", round(time.monotonic() - start, 2), flush=True)
    with torch.no_grad():
        if not any(
            not torch.equal(p.detach().cpu(), v) for p, v in zip(params, before)
        ):
            raise RuntimeError("optimizer did not update adapters")
        for p, v in zip(params, before):
            p.copy_(v)
    opt.zero_grad(set_to_none=True)


def fit(model, rows, a, sig, last, device):
    a.out.mkdir(parents=True, exist_ok=True)
    total = math.ceil(len(rows) / a.accum) * a.epochs
    total = min(a.max_steps, total) if a.max_steps else total
    warm = min(a.warmup, total // 5)
    opt = torch.optim.AdamW(
        trainables(model), lr=a.lr, weight_decay=0.01, foreach=False
    )
    start = 0
    if last:
        load_adapter(model, last)
        saved = torch.load(last / "state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["gpu"])
        start = saved["step"]
        del saved
    atomic(a.out / "run.json", sig)
    print(f"Training {start}/{total}, warmup={warm}, accum={a.accum}", flush=True)
    step = 0
    seconds = 0.0
    observed = []
    for epoch in range(a.epochs):
        idx = list(range(len(rows)))
        random.Random(a.seed + epoch).shuffle(idx)
        for begin in range(0, len(idx), a.accum):
            step += 1
            if step <= start:
                continue
            if step > total:
                break
            scale = (
                step / warm
                if step <= warm
                else 0.5
                * (1 + math.cos(math.pi * (step - warm - 1) / max(1, total - warm)))
            )
            opt.param_groups[0]["lr"] = a.lr * scale
            t = time.monotonic()
            info = update(
                model, [rows[i] for i in idx[begin : begin + a.accum]], opt, device
            )
            elapsed = time.monotonic() - t
            if device == "cuda":
                torch.cuda.synchronize()
                elapsed = time.monotonic() - t
            seconds += elapsed
            if len(idx[begin : begin + a.accum]) == a.accum:
                observed.append(elapsed)
            report = dict(
                eta_train_hours=round(
                    seconds / (step - start) * (total - step) / 3600, 3
                ),
                step=step,
                total=total,
                epoch=epoch + 1,
                **info,
                lr=a.lr * scale,
                seconds=round(elapsed, 3),
                tokens_s=round(info["tokens"] / elapsed, 2),
            )
            if device == "cuda":
                report["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if observed:
                timed = observed[1:] if len(observed) >= 3 else observed
                per_step = sum(timed) / len(timed)
                full = per_step * total / 3600
                report.update(
                    sample_steps=len(timed), projected_train_hours=round(full, 3)
                )
                price = getattr(a, "usd_per_hour", None)
                if price is not None:
                    report.update(
                        projected_train_usd=round(full * price, 2),
                        remaining_train_usd=round(
                            per_step * max(total - step, 0) * price / 3600, 2
                        ),
                    )
            print(json.dumps(report), flush=True)
            with (a.out / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(report) + "\n")
            pause = 0 < a.pause_after == step - start and step < total
            if step % a.save_every == 0 or step in (1, total) or stopping or pause:
                save_ckpt(model, opt, a, sig, step)
            if stopping:
                raise SystemExit(75)
            if pause:
                print(
                    "Pilot finished, resume without --pause-after to complete this run"
                )
                return
        if step >= total:
            break
    tmp = a.out / (".final-" + uuid4().hex)
    save_adapter(model, tmp)
    atomic(tmp / "run.json", sig)
    tmp.rename(a.out / "final_lora")
    print("Saved", a.out / "final_lora")


def main():
    a = parser()
    fetch()
    try:
        rows, stats = audit(a.data, a.context)
    except Rejected as ex:
        raise SystemExit(str(ex)) from None
    sig = signature(a, stats)
    last = prior(a, sig)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 245 * 2**30:
        raise RuntimeError("Profile requires >=245 GiB free on one GPU (target B300)")
    a.out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(a.out).free < 15 * 10**9:
        raise RuntimeError("reserve >=15 GB for checkpoints and output")
    grouped = check("cuda")
    torch.cuda.empty_cache()
    fetch(True)
    torch.manual_seed(a.seed)
    m = skeleton()
    model = adapt(place(m, Shards(layout(m)), "cuda", grouped), a.rank, a.alpha)
    if len(trainables(model)) != 652:
        raise RuntimeError("LoRA coverage check failed")
    torch.cuda.reset_peak_memory_stats()
    probe(model, rows, "cuda")
    if a.mode == "train":
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        fit(model, rows, a, sig, last, "cuda")


if __name__ == "__main__":
    main()
