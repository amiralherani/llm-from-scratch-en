"""An analytic budget for the CH04 architecture; it builds no model and measures no running performance.

Every parameter count refers to unique learnable elements. There are no RoPE weights
in this architecture, and the sine/cosine matrices are not counted if they are stored.
"""

from math import prod

from .model_config import ModelConfig


def _positive_int(value: int, name: str) -> int:
    # bool is a subclass of int in Python, but it is not a valid dimension.
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_config(config: ModelConfig) -> None:
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be a ModelConfig")


def _check_batch_sequence(
    config: ModelConfig, batch_size: int, sequence_length: int
) -> None:
    _check_config(config)
    _positive_int(batch_size, "batch_size")
    _positive_int(sequence_length, "sequence_length")
    if sequence_length > config.context_length:
        raise ValueError("sequence_length exceeds the configured context_length")


def parameter_counts(config: ModelConfig) -> dict[str, int]:
    """A breakdown of the learnable parameter counts, without counting the tied weight twice."""
    _check_config(config)
    d = config.d_model
    kv = config.n_kv_heads * config.head_dim
    f = config.ffn_hidden_dim

    # Q:[d,d]; K,V:[kv,d]; O:[d,d] (the weights in output, input order).
    q = d * d
    k = d * kv
    v = d * kv
    o = d * d
    attention = q + k + v + o

    # SwiGLU: two projections from d to f, and a return projection from f to d.
    gate, up, down = d * f, d * f, f * d
    ffn = gate + up + down
    norm1, norm2 = d, d
    norm = norm1 + norm2
    block = attention + ffn + norm
    all_blocks = config.n_layers * block

    embedding = config.vocab_size * d
    # even when tied, the LM head projection still exists computationally, without a new weight.
    lm_head = 0 if config.tie_embeddings else embedding
    final_norm = d
    rope = 0

    return {
        "embedding": embedding,
        "lm_head": lm_head,
        "q_per_layer": q,
        "k_per_layer": k,
        "v_per_layer": v,
        "o_per_layer": o,
        "attention_per_layer": attention,
        "gate_per_layer": gate,
        "up_per_layer": up,
        "down_per_layer": down,
        "ffn_per_layer": ffn,
        "rmsnorm_1_per_layer": norm1,
        "rmsnorm_2_per_layer": norm2,
        "rmsnorm_per_layer": norm,
        "block_per_layer": block,
        "all_blocks": all_blocks,
        "final_rmsnorm": final_norm,
        "rope_trainable": rope,
        "total": embedding + lm_head + all_blocks + final_norm + rope,
    }


def fp32_static_bytes(config: ModelConfig) -> dict[str, int]:
    """Four dense FP32 matrices: the weight, the gradient, and the two AdamW moments.

    It does not include activation memory, temporary buffers, the optimizer's step counter,
    PyTorch/CUDA, or mixed-precision weight copies; it is not an estimate of peak memory.
    """
    bytes_per_array = 4 * parameter_counts(config)["total"]
    return {
        "weights": bytes_per_array,
        "gradients": bytes_per_array,
        "adam_first_moment": bytes_per_array,
        "adam_second_moment": bytes_per_array,
        "adam_moments": 2 * bytes_per_array,
        "weights_gradients_moments": 4 * bytes_per_array,
    }


def _tensor(shape: list[int], bytes_per_element: int) -> dict:
    elements = prod(shape)
    return {
        "shape": shape,
        "elements": elements,
        "bytes_per_element": bytes_per_element,
        "bytes": elements * bytes_per_element,
    }


def tensor_memory_budget(
    config: ModelConfig,
    *,
    batch_size: int,
    sequence_length: int,
    activation_bytes_per_element: int = 2,
    cache_bytes_per_element: int = 2,
) -> dict:
    """Raw sizes of single tensors, not to be summed as a peak memory.

    The activation tensors stand for one layer unless stated otherwise; the cache tensor
    gathers all the model's layers. expanded_key/value_reference are optional
    and stand for a GQA reference that repeats KV; the optimized implementation does not need them.
    Using two bytes by default does not mean every tensor will actually run in FP16:
    some training operations may use FP32 precision.
    """
    _check_batch_sequence(config, batch_size, sequence_length)
    ab = _positive_int(activation_bytes_per_element, "activation_bytes_per_element")
    cb = _positive_int(cache_bytes_per_element, "cache_bytes_per_element")
    b, t = batch_size, sequence_length
    d, hq, hkv, dh, f, l, v = (
        config.d_model,
        config.n_q_heads,
        config.n_kv_heads,
        config.head_dim,
        config.ffn_hidden_dim,
        config.n_layers,
        config.vocab_size,
    )
    # cache: [number of layers, K or V, batch, heads, tokens, head dimension].
    tensors = {
        "embedding_output": _tensor([b, t, d], ab),
        "query": _tensor([b, hq, t, dh], ab),
        "key": _tensor([b, hkv, t, dh], ab),
        "value": _tensor([b, hkv, t, dh], ab),
        "expanded_key_reference": _tensor([b, hq, t, dh], ab),
        "expanded_value_reference": _tensor([b, hq, t, dh], ab),
        "attention_scores_dense": _tensor([b, hq, t, t], ab),
        "attention_output": _tensor([b, t, d], ab),
        "ffn_gate": _tensor([b, t, f], ab),
        "ffn_up": _tensor([b, t, f], ab),
        "ffn_product": _tensor([b, t, f], ab),
        "logits": _tensor([b, t, v], ab),
        "kv_cache_gqa": _tensor([l, 2, b, hkv, t, dh], cb),
        "kv_cache_mha": _tensor([l, 2, b, hq, t, dh], cb),
    }
    return {
        "batch_size": b,
        "sequence_length": t,
        "activation_bytes_per_element": ab,
        "cache_bytes_per_element": cb,
        "tensors": tensors,
    }


def forward_matmul_flops(
    config: ModelConfig,
    *,
    batch_size: int,
    sequence_length: int,
    attention_mode: str = "dense",
) -> dict[str, int | str]:
    """A FLOPs estimate for the matrix multiplications in a full forward pass of length T.

    The conventional counting rule is 2 FLOP per multiply-add. dense counts the whole
    T^2 square even if future pairs are masked; triangular counts the ideal number of causal
    pairs T(T+1)/2 and does not claim that a practical kernel skips them exactly.
    It does not include RMSNorm, RoPE, softmax, the activation, the mask or the input embedding
    (row selection), or backward or data movement; it is not a speed measurement.
    """
    _check_batch_sequence(config, batch_size, sequence_length)
    b, t = batch_size, sequence_length
    if attention_mode == "dense":
        pairs = t * t
    elif attention_mode == "triangular":
        pairs = t * (t + 1) // 2
    else:
        raise ValueError("attention_mode must be 'dense' or 'triangular'")

    p = parameter_counts(config)
    qkv = 2 * b * t * (
        p["q_per_layer"] + p["k_per_layer"] + p["v_per_layer"]
    )
    qk = 2 * b * config.n_q_heads * config.head_dim * pairs
    av = qk
    out = 2 * b * t * p["o_per_layer"]
    ffn = 2 * b * t * p["ffn_per_layer"]
    block = qkv + qk + av + out + ffn
    all_blocks = config.n_layers * block
    head = 2 * b * t * config.d_model * config.vocab_size
    return {
        "attention_mode": attention_mode,
        "attention_pairs_per_sequence": pairs,
        "qkv_projection_per_layer": qkv,
        "attention_qk_per_layer": qk,
        "attention_av_per_layer": av,
        "attention_out_projection_per_layer": out,
        "ffn_per_layer": ffn,
        "block_per_layer": block,
        "all_blocks": all_blocks,
        "lm_head_projection": head,
        "total": all_blocks + head,
    }


def token_budget_heuristic(
    config: ModelConfig, *, tokens_per_parameter: int = 20
) -> int:
    """A hypothetical token count from a ratio the reader chooses, not a limit sufficient for learning.

    The value 20 is a common rough example from the scaling context, not a recipe for teaching Arabic
    or for the small CH04 model. It does not measure quality, training time or GPU cost.
    """
    ratio = _positive_int(tokens_per_parameter, "tokens_per_parameter")
    return parameter_counts(config)["total"] * ratio
