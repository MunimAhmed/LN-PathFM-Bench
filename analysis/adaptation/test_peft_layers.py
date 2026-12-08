"""Unit tests for peft_layers (CPU). Optionally cross-checks against the `peft`
reference implementation when it is importable (PEFT_REF=<path>)."""
import copy, os, sys
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adaptation.peft_layers import AdaptedLinear, fused_slices

torch.manual_seed(0)
x = torch.randn(4, 7, 24)

def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name); assert cond, name

for method in ("lora", "dora"):
    base = nn.Linear(24, 72)
    ref = base(x).detach()
    # whole layer and fused q,v slices
    for slices, tag in ((None, "whole"), (fused_slices(72, "qv"), "fused q,v")):
        m = AdaptedLinear(copy.deepcopy(base), method, r=4, alpha=8, dropout=0.0, slices=slices)
        check(f"{method}/{tag}: identical to base at init", torch.allclose(m(x), ref, atol=1e-6))
        trainable = [n for n, p in m.named_parameters() if p.requires_grad]
        check(f"{method}/{tag}: base frozen", not any(n.startswith("base.") for n in trainable))
        # perturb adapters, check k-slice untouched for fused q,v
        with torch.no_grad():
            for ad in m.adapters: ad.B.normal_(0, 0.1)
            if method == "dora":
                for mg in m.magnitudes: mg.mul_(1.1)
        y = m(x)
        if slices is not None:
            check(f"{method}/{tag}: k slice unchanged", torch.allclose(y[..., 24:48], ref[..., 24:48], atol=1e-6))
            check(f"{method}/{tag}: q,v slices changed", not torch.allclose(y[..., :24], ref[..., :24]))
        # forward == merged dense weight (eval, no dropout)
        dense = torch.nn.functional.linear(x, m.merged_weight(), base.bias)
        check(f"{method}/{tag}: forward equals merged weight", torch.allclose(y, dense, atol=1e-5))
        y.sum().backward()
        grads = {n: p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.named_parameters() if p.requires_grad}
        check(f"{method}/{tag}: every trainable param gets gradient ({len(grads)})", all(grads.values()))
        check(f"{method}/{tag}: no grad on base", all(p.grad is None for p in m.base.parameters()))

ref_path = os.environ.get("PEFT_REF")
if ref_path:
    sys.path.insert(0, ref_path)
    from peft import LoraConfig, get_peft_model
    for use_dora in (False, True):
        net = nn.Sequential(nn.Linear(24, 72)); torch.manual_seed(1)
        pm = get_peft_model(copy.deepcopy(net), LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["0"], use_dora=use_dora))
        lyr = pm.base_model.model[0]
        with torch.no_grad():
            lyr.lora_B["default"].weight.normal_(0, 0.1)
            if use_dora: lyr.lora_magnitude_vector["default"].weight.mul_(1.1)
        ours = AdaptedLinear(copy.deepcopy(net[0]), "dora" if use_dora else "lora", r=4, alpha=8, dropout=0.0)
        with torch.no_grad():
            ours.adapters[0].A.copy_(lyr.lora_A["default"].weight); ours.adapters[0].B.copy_(lyr.lora_B["default"].weight)
            if use_dora: ours.magnitudes[0].copy_(lyr.lora_magnitude_vector["default"].weight)
        diff = (pm(x) - ours(x)).abs().max().item()
        check(f"{'dora' if use_dora else 'lora'}: matches peft reference (max |diff| {diff:.2e})", diff < 1e-5)
print("ALL TESTS PASSED")
