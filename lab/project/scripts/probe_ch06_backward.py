"""Diagnostic: positive representable epsilon alone does not ensure finite gradients."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import torch
from arabic_llm.normalization import LayerNorm


def main():
    torch.set_num_threads(1)
    for eps in (1e-5, 1e-30):
        x = torch.zeros(4,dtype=torch.float32,requires_grad=True)
        module = LayerNorm(4,eps=eps,affine=False)
        y = module(x)
        (y*torch.arange(4,dtype=torch.float32)).sum().backward()
        print(f"eps={eps} output={y.tolist()} gradient={x.grad.tolist()} "
              f"finite_forward={torch.isfinite(y).all().item()} "
              f"finite_backward={torch.isfinite(x.grad).all().item()}")
        if eps == 1e-5:
            assert torch.isfinite(x.grad).all()
    # Do not require the failure itself on all versions or devices.
    print("DIAGNOSTIC: representable positive epsilon does not guarantee finite backward; no guarantee at extreme eps.")


if __name__ == "__main__":
    main()
