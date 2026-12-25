"""CH06 — deterministic CPU LayerNorm parity and train-embedding integration."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch import nn

from arabic_llm.data_contract import CONTRACT_SHA256, iter_document_batches, load_frozen_data
from arabic_llm.embedding import TokenEmbedding
from arabic_llm.normalization import LayerNorm
from arabic_llm.tensor_batch import validate_batch

CONFIG = ROOT / "configs/tensor/ch06.json"
CONFIG_SHA256 = "3e4c1fc78f1b0b124250c9f4803b08b96d71de7d30c687e6f05fa26605baaef1"
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def compare(actual: torch.Tensor, reference: torch.Tensor, *, atol: float, rtol: float) -> dict:
    """Compare values in float64 after the original compute/cast; preserve dtype contract."""
    if not torch.isfinite(actual).all().item() or not torch.isfinite(reference).all().item():
        raise RuntimeError("nonfinite in parity comparison")
    torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
    a, r = actual.detach().double(), reference.detach().double()
    error = (a - r).abs()
    denom = atol + rtol * r.abs()
    return {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype).removeprefix("torch."),
        "max_abs_error": error.max().item(),
        "max_reference_abs": r.abs().max().item(),
        "max_error_over_tolerance": (error / denom).max().item(),
        "atol": atol,
        "rtol": rtol,
        "allclose": True,
    }


def run_parity(cfg: dict) -> dict:
    """Forward and backward parity under explicit affine coefficients and gradient."""
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    d, eps = cfg["embedding_dim"], cfg["eps"]
    shape = tuple(cfg["parity_shape"])
    # Same underlying synthetic values across dtypes, then quantize once.
    base = torch.randn(shape, generator=gen, dtype=torch.float64) * 1.4 + 0.7
    upstream = torch.randn(shape, generator=gen, dtype=torch.float64) * 0.5 + 0.1
    gamma = torch.linspace(0.55, 1.45, d, dtype=torch.float64)
    beta = torch.linspace(-0.30, 0.20, d, dtype=torch.float64)
    cases = [
        ("float64", "float64"),
        ("float32", "float32"),
        ("float16", "float16"),
        ("bfloat16", "bfloat16"),
        ("float16", "float32"),
        ("bfloat16", "float32"),
    ]
    results = {}
    for x_name, p_name in cases:
        x_dtype, p_dtype = DTYPES[x_name], DTYPES[p_name]
        tol = cfg["parity_tolerances"][x_name]
        x = base.to(x_dtype).requires_grad_(True)
        xr = x.detach().clone().requires_grad_(True)
        dy = upstream.to(x_dtype)
        ours = LayerNorm(d, eps=eps, dtype=p_dtype, device="cpu")
        ref = nn.LayerNorm(d, eps=eps, dtype=p_dtype, device="cpu")
        with torch.no_grad():
            ours.weight.copy_(gamma.to(p_dtype))
            ours.bias.copy_(beta.to(p_dtype))
            ref.weight.copy_(ours.weight)
            ref.bias.copy_(ours.bias)
        y, yr = ours(x), ref(xr)
        if y.dtype != x_dtype:
            raise RuntimeError("LayerNorm output dtype must equal input dtype")
        grads = torch.autograd.grad(y, (x, ours.weight, ours.bias), grad_outputs=dy)
        grad_ref = torch.autograd.grad(yr, (xr, ref.weight, ref.bias), grad_outputs=dy)
        checks = {"output": compare(y, yr, **tol)}
        for name, actual, expected in zip(
            ("input_grad", "weight_grad", "bias_grad"), grads, grad_ref
        ):
            checks[name] = compare(actual, expected, **tol)
        key = f"{x_name}_params_{p_name}"
        results[key] = {
            "input_dtype": x_name,
            "parameter_dtype": p_name,
            "input_shape": list(shape),
            "stats_dtype": "float32" if x_name in {"float16", "bfloat16"} else x_name,
            "checks": checks,
            "status": "PASS",
        }
        max_errs = ", ".join(f"{k}={v['max_abs_error']:.8g}" for k, v in checks.items())
        print(f"PASS parity {key}: {max_errs}")
    return results


def train_embedding_probe(cfg: dict) -> tuple[dict, dict]:
    """Frozen train data -> CH03 embedding -> CH06 LayerNorm, without any optimizer."""
    data = load_frozen_data(ROOT)
    if CONTRACT_SHA256 != cfg["data_contract_sha256"]:
        raise RuntimeError("unexpected CH04 contract")
    if data.hashes["artifacts/tokenizer_ch02.json"] != cfg["tokenizer_sha256"]:
        raise RuntimeError("unexpected tokenizer SHA-256")
    if data.hashes["data/ch02/prepared/train.jsonl"] != cfg["train_split_sha256"]:
        raise RuntimeError("unexpected train split SHA-256")
    if data.tokenizer.vocab_size != cfg["actual_vocab_size"]:
        raise RuntimeError("unexpected vocabulary size")
    d, eps = cfg["embedding_dim"], cfg["eps"]
    batch = next(iter_document_batches(
        data.tokenizer, data.splits["train"],
        batch_size=cfg["batch_size"], max_context=cfg["max_context"]
    ))
    validate_batch(batch, max_context=cfg["max_context"])
    embedding = TokenEmbedding(
        cfg["actual_vocab_size"], d, pad_id=data.tokenizer.PAD_ID,
        seed=cfg["seed"], init_std=cfg["embedding_init_std"],
        dtype=torch.float32, device="cpu",
    )
    # The probe uses the established CH03 initialization, not trained language-model parameters.
    x = embedding(batch.input_ids).detach()
    mask = batch.valid_mask
    normalizer = LayerNorm(d, eps=eps, dtype=torch.float32, device="cpu")
    y = normalizer(x)
    if list(x.shape) != [4, 108, 64] or list(y.shape) != [4, 108, 64]:
        raise RuntimeError("expected CH04 frozen train batch shape [4,108,64]")
    xv, yv = x[mask], y[mask]
    # Direct population variance; no claim of exactly unit variance when eps > 0.
    mean_x = xv.mean(dim=-1, keepdim=True)
    var_x = ((xv - mean_x) ** 2).mean(dim=-1)
    mean_y = yv.mean(dim=-1, keepdim=True)
    var_y = ((yv - mean_y) ** 2).mean(dim=-1)
    expected_var = var_x / (var_x + eps)
    formula_check = compare(var_y, expected_var, **cfg["embedding_formula_tolerances"])
    mean_check = compare(mean_y, torch.zeros_like(mean_y), **cfg["embedding_formula_tolerances"])
    valid_count = int(mask.sum().item())
    pad_count = int(mask.numel() - valid_count)
    if pad_count <= 0:
        raise RuntimeError("PAD illustration requires at least one padded row")
    if torch.count_nonzero(x[~mask]).item() != 0 or torch.count_nonzero(y[~mask]).item() != 0:
        raise RuntimeError("zero-PAD identity-affine LayerNorm invariant failed")

    # Nonzero beta makes a zero row become beta. Masking after LayerNorm is explicit.
    pad_norm = LayerNorm(d, eps=eps, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        pad_norm.weight.copy_(torch.linspace(0.75, 1.25, d))
        pad_norm.bias.copy_(torch.linspace(-0.25, 0.35, d))
    leaf = x.clone().requires_grad_()
    output = pad_norm(leaf)
    predicted_pad = pad_norm.bias.detach().expand(pad_count, d)
    pad_check = compare(output[~mask], predicted_pad, atol=1e-7, rtol=1e-6)
    masked_output = output.masked_fill(~mask.unsqueeze(-1), 0.0)
    dx, dw, db = torch.autograd.grad(
        masked_output.sum(), (leaf, pad_norm.weight, pad_norm.bias)
    )
    pad_output_count = int(torch.count_nonzero(masked_output[~mask]).item())
    pad_input_grad_count = int(torch.count_nonzero(dx[~mask]).item())
    if pad_output_count or pad_input_grad_count:
        raise RuntimeError("post-normalization mask did not zero PAD output/gradient")
    if not torch.isfinite(dx).all().item() or not torch.isfinite(dw).all().item():
        raise RuntimeError("nonfinite masked gradients")
    if torch.count_nonzero(dx[mask]).item() == 0:
        raise RuntimeError("valid-row gradients should not all vanish")
    bias_grad_check = compare(
        db, torch.full_like(db, float(valid_count)), atol=1e-5, rtol=1e-6
    )

    metrics = {
        "input_shape": list(x.shape),
        "output_shape": list(y.shape),
        "embedding_weight_shape": list(embedding.weight.shape),
        "normalizer_trainable_parameters": sum(p.numel() for p in normalizer.parameters()),
        "valid_rows": valid_count,
        "padded_rows": pad_count,
        "row_stats_valid_only": {
            "input_row_mean_abs_mean": mean_x.abs().mean().item(),
            "input_row_variance_mean": var_x.mean().item(),
            "output_row_mean_abs_max": mean_y.abs().max().item(),
            "output_row_variance_mean": var_y.mean().item(),
            "output_row_variance_min": var_y.min().item(),
            "output_row_variance_max": var_y.max().item(),
            "expected_row_variance_mean": expected_var.mean().item(),
            "identity_affine_mean_parity": mean_check,
            "identity_affine_variance_formula_parity": formula_check,
        },
        "padding": {
            "PAD_embedding_is_zero": True,
            "PAD_output_with_zero_beta_is_zero": True,
            "PAD_output_with_nonzero_beta_maxabs": output[~mask].abs().max().item(),
            "PAD_output_equals_beta": pad_check,
            "PAD_output_nonzero_count_after_mask": pad_output_count,
            "PAD_input_grad_nonzero_count_after_mask": pad_input_grad_count,
            "valid_input_grad_maxabs_after_mask": dx[mask].abs().max().item(),
            "masked_bias_grad_equals_valid_row_count": bias_grad_check,
        },
    }
    print(f"PASS actual train embedding {list(x.shape)}: {valid_count} valid, {pad_count} padded")
    print("PASS identity-affine mean/variance checks and PAD output/gradient checks")
    provenance = {
        "artifact_sha256": dict(data.hashes),
        "data_contract_sha256": CONTRACT_SHA256,
        "split_used_for_probe": "train",
        "validation_and_test_policy": (
            "CH04 loader verifies the frozen corpus structurally; "
            "CH06 does not tokenize, normalize, evaluate or fit validation/test examples."
        ),
        "optimizer": None,
        "checkpoint": None,
    }
    return metrics, provenance


def edge_cases(cfg: dict) -> dict:
    d, eps = cfg["embedding_dim"], cfg["eps"]
    # Constant rows normalize to beta (here affine=False -> exactly zero).
    x = torch.full((2, 3, d), 7.5, dtype=torch.float64, requires_grad=True)
    y = LayerNorm(d, eps=eps, affine=False, dtype=torch.float64)(x)
    dy = torch.linspace(-1, 1, d, dtype=torch.float64).expand_as(y)
    dx, = torch.autograd.grad(y, (x,), grad_outputs=dy)
    if torch.count_nonzero(y).item() != 0 or not torch.isfinite(dx).all().item():
        raise RuntimeError("constant-row finite behavior failed")

    # With d=1, centering cancels the only feature; output is beta regardless of x.
    width1 = LayerNorm(1, eps=eps, dtype=torch.float64)
    with torch.no_grad():
        width1.weight.fill_(3.0)
        width1.bias.fill_(0.25)
    one = torch.tensor([[2.3], [-2.1]], dtype=torch.float64, requires_grad=True)
    one_y = width1(one)
    one_dx, one_dg, one_db = torch.autograd.grad(
        one_y, (one, width1.weight, width1.bias), grad_outputs=torch.tensor([[2.0], [3.0]], dtype=torch.float64)
    )
    if not torch.equal(one_y, torch.full_like(one_y, 0.25)):
        raise RuntimeError("width=1 output must equal beta")
    if torch.count_nonzero(one_dx).item() or torch.count_nonzero(one_dg).item() or one_db.item() != 5.0:
        raise RuntimeError("width=1 gradient invariant failed")

    # FP32 demonstration of catastrophic cancellation: same representable inputs.
    offset = torch.tensor([999.7, 999.9, 1000.1, 1000.3], dtype=torch.float32)
    centered = (offset - offset.mean()).square().mean()
    naive = offset.square().mean() - offset.mean().square()
    ref64 = (offset.double() - offset.double().mean()).square().mean()
    centered_error = abs(centered.item() - ref64.item())
    naive_error = abs(naive.item() - ref64.item())
    if not centered_error < naive_error:
        raise RuntimeError("cancellation demonstration not observed in this environment")

    # eps regulates variance for a low-variance row; it does not merely protect division by zero.
    small = torch.tensor([-0.001, 0.001], dtype=torch.float64)
    small_var = small.var(correction=0).item()
    eps_probe = {}
    for e in (1e-12, eps, 1e-2):
        z = LayerNorm(2, eps=e, affine=False, dtype=torch.float64)(small)
        actual = z.var(correction=0)
        expected = torch.tensor(small_var / (small_var + e), dtype=torch.float64)
        check = compare(actual, expected, atol=1e-12, rtol=1e-10)
        eps_probe[str(e)] = {"output_variance": actual.item(), "expected_variance": expected.item(), "check": check}

    # Finite input may still overflow centered-square FP32; reject rather than pretend it normalized.
    overflow = torch.tensor([1e20, -1e20], dtype=torch.float32)
    if not torch.isfinite(overflow).all().item():
        raise RuntimeError("overflow illustration needs finite source inputs")
    if torch.isfinite((overflow - overflow.mean()).square().mean()).item():
        raise RuntimeError("variance overflow illustration not observed")
    try:
        LayerNorm(2, eps=eps, affine=False, dtype=torch.float32)(overflow)
    except (RuntimeError, ValueError) as exc:
        overflow_status = {"rejected": True, "exception_type": type(exc).__name__, "message": str(exc)}
    else:
        raise RuntimeError("overflowed intermediate must be rejected")

    print("PASS edge cases: constant row, width=1, cancellation, epsilon, rejected overflow")
    return {
        "constant_rows": {"output_maxabs": y.abs().max().item(), "input_grad_maxabs": dx.abs().max().item()},
        "width_one": {
            "outputs": one_y.flatten().tolist(),
            "input_grad_maxabs": one_dx.abs().max().item(),
            "weight_grad": one_dg.item(),
            "bias_grad": one_db.item(),
        },
        "cancellation_fp32": {
            "input_values": offset.tolist(),
            "centered_population_variance": centered.item(),
            "naive_moment_difference_variance": naive.item(),
            "fp64_centered_reference_from_same_fp32_values": ref64.item(),
            "centered_abs_error": centered_error,
            "naive_abs_error": naive_error,
        },
        "epsilon_effect": {"input_population_variance": small_var, "cases": eps_probe},
        "overflow_fp32": overflow_status,
    }


def run(output_dir: Path) -> dict:
    raw = CONFIG.read_bytes()
    if sha256(raw).hexdigest() != CONFIG_SHA256:
        raise RuntimeError("CH06 fixed configuration SHA-256 mismatch")
    cfg = json.loads(raw)
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)

    parity = run_parity(cfg)
    metrics, provenance = train_embedding_probe(cfg)
    edges = edge_cases(cfg)
    report = {
        "format": "arabic_llm.ch06_report",
        "version": 1,
        "status": "PASS",
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "config_sha256": CONFIG_SHA256,
        "config": cfg,
        "parity": parity,
        "training_embedding": metrics,
        "edge_cases": edges,
        "data_contract": provenance,
        "limitations": [
            "LayerNorm-only experiment, no optimizer, no language-model training or checkpoint.",
            "Reference checks are numerical tolerance checks, not a bitwise equivalence claim.",
            "FP16/BF16 checks use CPU tensors; no GPU, CUDA, autocast or AMP execution is claimed.",
            "The explicit centered formula avoids the illustrated cancellation case but finite-precision inputs can quantize away small offsets and finite intermediate range remains limited.",
            "LayerNorm acts independently on features of each row; it does not mix tokens or replace attention.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ch06_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("PASS CH06 normalization probe; report written")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    run(args.output_dir)
