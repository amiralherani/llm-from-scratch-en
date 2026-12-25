"""CH33: a KV cache with an explicit rollback of the rejected speculative suffix."""
from __future__ import annotations

import torch

from .kv_cache import KVCache


class RollbackKVCache(KVCache):
    """An extension of CH31 without changing the historical reference.

    After a suffix is proposed, the target may reject some tokens. We keep a connected
    prefix only, and copy K after RoPE and V as they are, without rotating or projecting again. The compact
    copy prevents keeping the storage of a rejected suffix through a view.
    The rollback cost is O(L*B*Hkv*retained*Dh), and it may temporarily need to
    store the old and the new. nbytes does not equal the allocator's peak memory.
    The CH31 contract is kept: the model is fixed CPU/FP32/eval, with no simultaneous sharing.
    """

    @torch.inference_mode()
    def truncate(self, length: int) -> None:
        """Keep the first length positions, and reject any attempt to lengthen the memory.

        truncate(0) is equivalent to reset and allows a new session even if the model changed.
        For a positive length we check the model's version before copying and after. We do not commit
        a partial state on an error; we store no logits or ID list on the engine's behalf.
        """
        if type(length) is not int or not 0 <= length <= self._length:
            raise ValueError("truncate length must be an integer in [0, cache length]")
        if length == 0:
            self.reset()
            return
        revision = self._model_revision()
        if revision != self._revision:
            raise ValueError("model changed since prefill; reset KVCache first")
        if length == self._length:
            return
        # clone(memory_format=...) forces independent, compact storage, not a view.
        new_layers = tuple(
            (
                k[:, :, :length, :].clone(memory_format=torch.contiguous_format),
                v[:, :, :length, :].clone(memory_format=torch.contiguous_format),
            )
            for k, v in self._layers
        )
        if self._model_revision() != revision:
            raise ValueError("model changed during truncate; no KV commit")
        self._layers = new_layers
        self._length = length
        # batch_size and revision stay as they are.
