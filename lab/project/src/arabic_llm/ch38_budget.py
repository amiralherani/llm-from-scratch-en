"""CH38: a theoretical budget derived from the model's configuration, not a measurement of RSS or time."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from .model_config import ModelConfig

@dataclass(frozen=True)
class TrainingBudget:
    profile: str
    unique_parameters: int
    embedding_parameters: int
    per_layer_parameters: int
    weight_bytes_fp32: int
    gradients_bytes_fp32: int
    adam_moments_bytes_fp32: int
    minimum_parameter_state_bytes_fp32: int
    logits_bytes_fp32: int
    one_attention_score_tensor_bytes_fp32: int
    kv_bytes_per_position_fp32: int
    max_stored_kv_bytes_fp32: int
    batch_size: int
    sequence_length: int
    target_positions_per_batch_upper_bound: int

    def to_dict(self) -> dict:
        return asdict(self)

def estimate_training_budget(config: ModelConfig, *, batch_size: int,
                             sequence_length: int) -> TrainingBudget:
    """The theoretical sizes of the FP32 weights, their gradients and the two Adam states, not all the running memory."""
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be ModelConfig")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be positive integer")
    if type(sequence_length) is not int or not 1 <= sequence_length <= config.context_length:
        raise ValueError("sequence_length must be within context")
    d, f, v, l = config.d_model, config.ffn_hidden_dim, config.vocab_size, config.n_layers
    hq, hk, dh = config.n_q_heads, config.n_kv_heads, config.head_dim
    # the unique parameters: embedding + the output head if they are not tied.
    embedding = v * d * (1 if config.tie_embeddings else 2)
    block = 2 * d*d + 2*d*hk*dh + 3*d*f + 2*d
    n = embedding + l*block + d
    # KV for one example, covering all the K and V layers; it does not include temporaries or overhead.
    kv_position = 2*l*hk*dh*4
    slots = batch_size*sequence_length
    return TrainingBudget(
        config.profile, n, embedding, block, n*4, n*4, n*8, n*16,
        slots*v*4, batch_size*hq*sequence_length**2*4,
        kv_position, kv_position*config.context_length,
        batch_size, sequence_length, slots,
    )
