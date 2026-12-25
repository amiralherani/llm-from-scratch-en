"""CH31: a K/V cache for each request; an FP32/CPU reference path with the same CH18 parameters."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .attention import QKVProjection, _require_finite, _without_autocast
from .classical_decoder import ClassicalDecoderLM
from .packed_decoder import PackedDecoderLM, _check_ids, rotate_packed_positions


def rectangular_causal_mask(past: int, query: int) -> torch.Tensor:
    """[1,1,Q,past+Q]; True if j <= past+i, not a triangular mask anchored at zero."""
    if type(past) is not int or past < 0 or type(query) is not int or query <= 0:
        raise ValueError("past must be nonnegative and query positive integers")
    queries = torch.arange(past, past + query, dtype=torch.long, device="cpu")
    keys = torch.arange(past + query, dtype=torch.long, device="cpu")
    return (keys[None, :] <= queries[:, None])[None, None, :, :]


class KVCache:
    """A sequential inference session for a fixed PackedDecoderLM model.

    Each row is one history without PAD, and all the rows are of equal length. The rows are independent
    and may not be reordered, nor the request swapped between additions. No packed segments,
    no eviction/sliding window, and no branching or reuse between requests.
    Use reset before starting a new history.

    The model is in eval, its parameters are CPU FP32, and backend=sdpa_math. We add no
    parameters and do not change the model. We detect changes to ordinary parameters through the
    Tensor._version counter and their identity; we do not support changes through .data, direct writes
    to storage, or changing the code during a session. No shared concurrency or parallel processing.

    For each layer, K after RoPE and V without rotation, each [B,Hkv,T,Dh]. We do not store
    Q, logits, or repeated GQA heads. nbytes measures the resident K/V bytes only,
    not the RSS/allocator peak or the temporary attention matrices. Joining with cat
    copies the history at each addition, a teaching choice, not a production allocator.
    """

    def __init__(self, model: PackedDecoderLM) -> None:
        if not isinstance(model, PackedDecoderLM):
            raise TypeError("model must be PackedDecoderLM")
        self._model = model
        self.reset()

    @property
    def length(self) -> int:
        return self._length

    @property
    def batch_size(self) -> int | None:
        return self._batch_size

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for pair in self._layers for t in pair)

    @property
    @torch.inference_mode()
    def layers(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Isolated diagnostic snapshots; they do not expose the original mutable memory."""
        return tuple((k.clone(), v.clone()) for k, v in self._layers)

    def reset(self) -> None:
        """Free every history, even if the model changed since the previous request."""
        self._layers: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        self._length = 0
        self._batch_size: int | None = None
        self._revision: tuple | None = None

    def _model_revision(self) -> tuple:
        """A light guard against the usual changes; it is not a cryptographic fingerprint of the weights."""
        model = self._model
        if any(m.training for m in model.modules()):
            raise ValueError("KVCache requires every module in eval mode")
        revisions = []
        for name, p in model.named_parameters():
            if p.dtype != torch.float32 or p.device.type != "cpu" or p.layout != torch.strided:
                raise ValueError("KVCache requires dense CPU float32 model parameters")
            # a parameter created inside inference_mode has no version counter we can rely on.
            try:
                version = p._version
            except RuntimeError as exc:
                raise ValueError("model parameters must have version counters; initialize outside inference_mode") from exc
            revisions.append((name, id(p), p.data_ptr(), tuple(p.shape), tuple(p.stride()), version))
        if len(model.blocks) != model.config.n_layers:
            raise ValueError("model layer count differs from config")
        if any(block.attention.backend != "sdpa_math" for block in model.blocks):
            raise ValueError("KVCache requires sdpa_math backend")
        # changes to the RoPE properties or eps may make the past K/V invalid.
        settings = tuple((block.attention.rope.base, block.attention.rope.head_dim,
                          block.attention.rope.max_context, block.norm1.eps, block.norm2.eps)
                         for block in model.blocks)
        modules = tuple((name, id(m)) for name, m in model.named_modules())
        return (model.config, model.pad_id, settings, model.final_norm.eps, modules, tuple(revisions))

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Add Q new positions [B,Q] and return logits for them only [B,Q,Vocab].

        Do not repeat the prefix text in decode: pass only the new, unprocessed tokens.
        The call either adds Q to every layer or does not change the memory at all on an error.
        """
        model = self._model
        cfg = model.config
        _check_ids(input_ids, "input_ids")
        if input_ids.device.type != "cpu":
            raise ValueError("KVCache requires CPU input IDs")
        b, q_len = input_ids.shape
        p = self._length
        total = p + q_len
        if self._batch_size is not None and b != self._batch_size:
            raise ValueError("batch size changed; reset KVCache first")
        if total > cfg.context_length:
            raise ValueError("cache length plus query exceeds context_length")
        if (input_ids < 0).any().item() or (input_ids >= cfg.vocab_size).any().item():
            raise ValueError("token ID out of range")
        if (input_ids == model.pad_id).any().item():
            raise ValueError("padding is unsupported in KVCache")
        revision = self._model_revision()
        if self._revision is not None and revision != self._revision:
            raise ValueError("model changed since prefill; reset KVCache first")

        positions = torch.arange(p, total, dtype=torch.long, device="cpu")[None, :].expand(b, q_len)
        keep = rectangular_causal_mask(p, q_len)
        valid = torch.ones_like(input_ids, dtype=torch.bool)
        new_layers = []
        with _without_autocast(input_ids.device):
            _require_finite(model.token_embedding.weight, "token embedding weight")
            x = model.token_embedding(input_ids)
            for layer_no, block in enumerate(model.blocks):
                attn = block.attention
                # the projections for the new part only. [B,Q,d] -> [B,H,Q,Dh].
                q, k, v = attn.qkv(block.norm1(x))
                q = q.reshape(b, q_len, cfg.n_q_heads, cfg.head_dim).transpose(1, 2)
                k = k.reshape(b, q_len, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
                v = v.reshape(b, q_len, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
                q = rotate_packed_positions(attn.rope, q, positions)
                k = rotate_packed_positions(attn.rope, k, positions)
                if p:
                    old_k, old_v = self._layers[layer_no]
                    # we do not reapply RoPE to old_k; it was already rotated at its absolute position.
                    k = torch.cat((old_k, k), dim=2)
                    v = torch.cat((old_v, v), dim=2)
                k, v = k.contiguous(), v.contiguous()
                if k.shape != (b, cfg.n_kv_heads, total, cfg.head_dim) or v.shape != k.shape:
                    raise ValueError("unexpected KV cache shape")
                _require_finite(k, "cached K")
                _require_finite(v, "cached V")
                new_layers.append((k, v))
                # a temporary GQA repeat inside attention only, not in the memory.
                g = cfg.n_q_heads // cfg.n_kv_heads
                kw, vw = k, v
                if g != 1:
                    kw = k.repeat_interleave(g, dim=1)
                    vw = v.repeat_interleave(g, dim=1)
                with sdpa_kernel(SDPBackend.MATH):
                    context = F.scaled_dot_product_attention(
                        q, kw, vw, attn_mask=keep, dropout_p=0.0, is_causal=False,
                    )
                _require_finite(context, "cached SDPA context")
                merged = context.transpose(1, 2).reshape(b, q_len, cfg.d_model)
                QKVProjection._check_parameter(
                    attn.out_weight, (cfg.d_model, cfg.d_model), x, "out_weight",
                )
                out = merged @ attn.out_weight.T
                _require_finite(out, "cached output projection")
                x = x + out
                _require_finite(x, "attention residual")
                x = x + block.ffn(block.norm2(x), valid_mask=valid)
                _require_finite(x, "FFN residual")
            x = model.final_norm(x)
            weight = model.lm_head_weight
            ClassicalDecoderLM._check_weight(weight, (cfg.vocab_size, cfg.d_model), x, "lm head weight")
            logits = x @ weight.T
            _require_finite(logits, "cached LM head logits")
        if logits.shape != (b, q_len, cfg.vocab_size) or logits.dtype != torch.float32:
            raise ValueError("unexpected cache logits shape or dtype")
        if self._model_revision() != revision:
            raise ValueError("model changed during forward; no KV commit")
        # the single commit point, after the computation fully succeeds and the model is checked.
        self._layers = tuple(new_layers)
        self._length = total
        self._batch_size = b
        self._revision = revision
        return logits
