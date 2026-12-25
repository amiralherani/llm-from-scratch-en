"""An independent design calculation: it neither builds a model nor trains one."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def check(p):
    v, d, layers, hq, hkv, dh, f = (
        p[k] for k in ("target_vocab_size", "d_model", "n_layers",
                       "n_q_heads", "n_kv_heads", "head_dim", "ffn_hidden_dim")
    )
    assert d == hq * dh and hq % hkv == 0 and dh % 2 == 0
    assert p["tie_embeddings"] and not p["linear_bias"]
    block = 2 * d * d + 2 * d * hkv * dh + 3 * d * f + 2 * d
    count = v * d + layers * block + d
    assert count == p["parameters_at_target_vocab"]
    kv_cache_bytes = 2 * layers * p["context_length"] * hkv * dh * 2
    print(f"{p['profile']}: params={count:,}; FP32 weights={count*4/(1024**2):.2f} MiB; "
          f"FP16 KV only (B=1,max context)={kv_cache_bytes/(1024**2):.3f} MiB")

for path in sorted((ROOT / "configs").glob("*.json")):
    check(json.loads(path.read_text(encoding="utf-8")))
