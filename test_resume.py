"""Exercise the actual fit/checkpoint path on CPU without a paid Pod."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from checks import fake, tiny
from glm import adapt, place
from train import fit, prior, probe, signature


def test():
    torch.set_num_threads(2)
    torch.manual_seed(3407)
    weights = fake(tiny())
    rows = [([1, 2, 3, 4, 5, i], [-100, -100, 3, 4, 5, i]) for i in range(6, 11)]

    def model():
        torch.manual_seed(123)
        return adapt(place(tiny(), weights.__getitem__, "cpu", False), 4, 8)

    with tempfile.TemporaryDirectory() as tmp:
        a = SimpleNamespace(
            out=Path(tmp) / "a",
            rank=4,
            alpha=8,
            context=8320,
            usd_per_hour=9.29,
            lr=0.001,
            accum=2,
            seed=3407,
            epochs=1,
            max_steps=0,
            pause_after=0,
            warmup=0,
            save_every=2,
            keep=3,
            mode="train",
            resume=False,
        )
        sig = signature(a, {"sha256": "synthetic"})
        first = model()
        before = [v.detach().clone() for v in first.parameters() if v.requires_grad]
        probe(first, rows, "cpu")
        assert all(
            torch.equal(x, y)
            for x, y in zip(before, [v for v in first.parameters() if v.requires_grad])
        )
        fit(first, rows, a, sig, prior(a, sig), "cpu")
        golden = load_file(str(a.out / "final_lora" / "adapter_model.safetensors"))
        a.out = Path(tmp) / "b"
        a.pause_after = 2
        fit(model(), rows, a, sig, prior(a, sig), "cpu")
        assert not (a.out / "final_lora").exists()
        a.resume = True
        a.pause_after = 0
        assert prior(a, sig).name == "checkpoint-000000002"
        try:
            prior(a, dict(sig, dataset="changed"))
        except RuntimeError:
            pass
        else:
            raise AssertionError("changed data accepted")
        fit(model(), rows, a, sig, prior(a, sig), "cpu")
        other = load_file(str(a.out / "final_lora" / "adapter_model.safetensors"))
        assert golden.keys() == other.keys() and all(
            torch.equal(v, other[k]) for k, v in golden.items()
        )
    print("Resume parity passed, including a short final batch")


if __name__ == "__main__":
    test()
