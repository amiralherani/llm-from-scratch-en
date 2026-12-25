"""CH28: real GRPO samples and the alignment of action probabilities in CH25.

The reference policy on CPU, temperature 1 without top-k; we compute the distribution over V after leaving out
BOS/PAD as in generation. A produced EOS is an action, while a historical EOS is not.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .chat_generation import generate_chat
from .chat_template import encode_prompt
from .packed_decoder import PackedDecoderLM
from .packed_generation import _validate_model_tokenizer
from .rlvr_data import RLVRRecord
from .rlvr_reward import MAX_COMPLETION_TOKENS, STOP_REASONS, RewardResult, score_completion
from .tokenizer import ByteBPETokenizer


PAD, BOS, EOS = 256, 257, 258


@dataclass(frozen=True, slots=True)
class RolloutSample:
    generated_ids: tuple[int, ...]
    seed: int
    stop_reason: str
    reward: RewardResult


@dataclass(frozen=True, slots=True)
class RolloutGroup:
    record_id: str
    prompt_ids: tuple[int, ...]
    samples: tuple[RolloutSample, ...]


@dataclass(frozen=True, slots=True)
class GRPORolloutBatch:
    """[B,G,T] the teacher-forcing context; [B,G,L] the completion actions; [B,G] rewards."""
    input_ids: torch.Tensor
    segment_ids: torch.Tensor
    position_ids: torch.Tensor
    valid_mask: torch.Tensor
    action_ids: torch.Tensor
    action_positions: torch.Tensor
    action_mask: torch.Tensor
    rewards: torch.Tensor
    groups: tuple[RolloutGroup, ...]
    record_ids: tuple[str, ...]
    vocab_size: int
    tokenizer_sha256: str
    max_context: int
    max_new_tokens: int

    @property
    def mask(self) -> torch.Tensor:
        return self.action_mask


@dataclass(frozen=True, slots=True)
class GRPOBatch(GRPORolloutBatch):
    old_logprobs: torch.Tensor
    reference_logprobs: torch.Tensor


def _check_plan(group_size: int, max_new_tokens: int, max_context: int) -> None:
    if type(group_size) is not int or group_size < 2:
        raise ValueError("group_size must be an integer >= 2")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_COMPLETION_TOKENS:
        raise ValueError("max_new_tokens must be a positive bounded integer")
    if type(max_context) is not int or max_context < 2:
        raise ValueError("max_context must be an integer >= 2")


def _check_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")


def rollout_seed(seed: int, round_index: int, record_id: str, sample_index: int) -> int:
    """A local seed independent of the record order, the random hash() and the global RNG state."""
    _check_seed(seed)
    if type(round_index) is not int or round_index < 0:
        raise ValueError("round_index must be a nonnegative integer")
    if type(record_id) is not str or not record_id:
        raise ValueError("record_id must be a nonempty string")
    if type(sample_index) is not int or sample_index < 0:
        raise ValueError("sample_index must be a nonnegative integer")
    # a JSON array prevents ambiguous separators in the record ID.
    raw = json.dumps(["ch28-rollout", seed, round_index, record_id, sample_index],
                     separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return int.from_bytes(sha256(raw).digest()[:8], "big") & ((1 << 63) - 1)


def _record_map(records: Sequence[RLVRRecord]) -> dict[str, RLVRRecord]:
    if not isinstance(records, Sequence) or not records:
        raise ValueError("expected nonempty trusted records")
    result: dict[str, RLVRRecord] = {}
    for rec in records:
        if type(rec) is not RLVRRecord:
            raise TypeError("expected exact RLVRRecord")
        if rec.id in result:
            raise ValueError("duplicate trusted record ID")
        result[rec.id] = rec
    return result


def _check_tokenizer(tokenizer: ByteBPETokenizer) -> None:
    if type(tokenizer) is not ByteBPETokenizer:
        raise TypeError("expected trusted ByteBPETokenizer")
    if (tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.EOS_ID) != (PAD, BOS, EOS):
        raise ValueError("tokenizer special IDs differ from CH25 contract")


def _prompt(tokenizer: ByteBPETokenizer, rec: RLVRRecord, context: int) -> tuple[int, ...]:
    prompt = encode_prompt(tokenizer, rec.messages, max_tokens=context).ids
    if len(prompt) >= context:
        raise ValueError("prompt has no context left for an action")
    return prompt


def _check_ids(ids: tuple[int, ...], vocab_size: int, *, prompt: bool = False) -> None:
    if type(ids) is not tuple or not ids:
        raise ValueError("token IDs must be a nonempty tuple")
    if any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
        raise ValueError("token ID outside vocabulary or not an exact integer")
    if prompt and ids[0] != BOS:
        raise ValueError("prompt must start with BOS")
    if any(i in (PAD, BOS) for i in ids[1:] if prompt) or (
        not prompt and any(i in (PAD, BOS) for i in ids)
    ):
        raise ValueError("unexpected BOS/PAD")


def _check_sample(sample: RolloutSample, prompt_len: int, vocab: int,
                  max_context: int, budget: int) -> None:
    if type(sample) is not RolloutSample:
        raise TypeError("expected exact RolloutSample")
    _check_seed(sample.seed)
    ids = sample.generated_ids
    _check_ids(ids, vocab)
    if len(ids) > budget or prompt_len + len(ids) > max_context:
        raise ValueError("completion exceeds generation budget or context")
    if type(sample.stop_reason) is not str or sample.stop_reason not in STOP_REASONS:
        raise ValueError("invalid stop_reason")
    if EOS in ids[:-1]:
        raise ValueError("only final generated EOS is allowed")
    reason = ("eos" if ids[-1] == EOS else "context_limit"
              if prompt_len + len(ids) == max_context else "max_new_tokens")
    if sample.stop_reason != reason:
        raise ValueError("stop_reason does not match raw action IDs")
    if reason == "max_new_tokens" and len(ids) != budget:
        raise ValueError("truncated completion must exhaust its actual budget")
    r = sample.reward
    if (type(r) is not RewardResult or type(r.reward) is not int or r.reward not in (0, 1)
            or type(r.reason) is not str or type(r.expected) is not int
            or (r.parsed is not None and type(r.parsed) is not int)):
        raise ValueError("malformed reward record")


def _validate_groups(groups: Sequence[RolloutGroup], records: Sequence[RLVRRecord],
                     tokenizer: ByteBPETokenizer, *, max_context: int,
                     group_size: int, max_new_tokens: int) -> None:
    _check_plan(group_size, max_new_tokens, max_context)
    _check_tokenizer(tokenizer)
    lookup = _record_map(records)
    if not isinstance(groups, Sequence) or not groups:
        raise ValueError("expected nonempty rollout groups")
    seen: set[str] = set()
    seeds: set[int] = set()
    for group in groups:
        if type(group) is not RolloutGroup or type(group.record_id) is not str:
            raise TypeError("expected exact RolloutGroup")
        rid = group.record_id
        if rid in seen or rid not in lookup:
            raise ValueError("duplicate or unknown group record ID")
        seen.add(rid)
        _check_ids(group.prompt_ids, tokenizer.vocab_size, prompt=True)
        if group.prompt_ids != _prompt(tokenizer, lookup[rid], max_context):
            raise ValueError("prompt IDs differ from trusted record")
        if type(group.samples) is not tuple or len(group.samples) != group_size:
            raise ValueError("group samples do not match group_size")
        for sample in group.samples:
            _check_sample(sample, len(group.prompt_ids), tokenizer.vocab_size,
                          max_context, max_new_tokens)
            if sample.seed in seeds:
                raise ValueError("duplicate sample seed")
            seeds.add(sample.seed)
            reward = score_completion(tokenizer, sample.generated_ids, lookup[rid].spec,
                                      stop_reason=sample.stop_reason)
            if reward != sample.reward:
                raise ValueError("reward does not match trusted verifier")


def collect_rollout_groups(
    model: PackedDecoderLM, tokenizer: ByteBPETokenizer, records: Sequence[RLVRRecord],
    *, tokenizer_path: str | Path | None = None, seed: int = 2026,
    round_index: int = 0, group_size: int = 4, max_new_tokens: int = 8,
) -> tuple[RolloutGroup, ...]:
    """Running G real samples for each prompt; no re-encoding of the completion and no synthetic EOS."""
    _check_tokenizer(tokenizer)
    _validate_model_tokenizer(model, tokenizer, tokenizer_path)
    lookup = _record_map(records)
    context = model.config.context_length
    _check_plan(group_size, max_new_tokens, context)
    groups: list[RolloutGroup] = []
    for rec in lookup.values():
        prompt = _prompt(tokenizer, rec, context)
        samples: list[RolloutSample] = []
        for g in range(group_size):
            local = rollout_seed(seed, round_index, rec.id, g)
            result = generate_chat(model, tokenizer, rec.messages, tokenizer_path=tokenizer_path,
                                   max_new_tokens=max_new_tokens, temperature=1.0,
                                   top_k=None, seed=local)
            if result.prompt_ids != prompt or result.ids != prompt + result.generated_ids:
                raise ValueError("generation prompt/completion framing differs")
            reward = score_completion(tokenizer, result.generated_ids, rec.spec,
                                      stop_reason=result.stop_reason)
            samples.append(RolloutSample(result.generated_ids, local, result.stop_reason, reward))
        groups.append(RolloutGroup(rec.id, prompt, tuple(samples)))
    _validate_groups(groups, records, tokenizer, max_context=context,
                     group_size=group_size, max_new_tokens=max_new_tokens)
    return tuple(groups)


def groups_from_ch27(
    rows: Sequence[dict], records: Sequence[RLVRRecord], tokenizer: ByteBPETokenizer,
    *, model: str = "sft", split: str = "train", group_size: int = 4,
    max_new_tokens: int = 8, max_context: int = 128, ch27_seed: int = 202627,
) -> tuple[RolloutGroup, ...]:
    """Importing the historical fine-tuner as it is, checking the record, the completion and the seed.

    We take in only sample entries from the requested model and split, and do not accept test.
    The SHA-256 of the CH27 file should be checked from outside before reading.
    """
    _check_tokenizer(tokenizer)
    _check_plan(group_size, max_new_tokens, max_context)
    _check_seed(ch27_seed)
    if type(model) is not str or model not in ("base", "sft", "dpo") or split not in ("train", "val"):
        raise ValueError("CH27 source must be model base/sft/dpo and train/val only")
    lookup = _record_map(records)
    if not isinstance(rows, Sequence) or not rows:
        raise ValueError("expected nonempty CH27 rows")
    gathered: dict[str, dict[int, RolloutSample]] = {rid: {} for rid in lookup}
    for row in rows:
        if type(row) is not dict or row.get("split") not in ("train", "val"):
            raise ValueError("CH27 source contains non-train/val row")
        if row.get("model") != model or row.get("split") != split or row.get("method") != "sample":
            continue
        rid = row.get("id")
        if type(rid) is not str or rid not in lookup:
            raise ValueError("CH27 sample ID not in trusted records")
        rec = lookup[rid]
        i = row.get("sample_index")
        if type(i) is not int or not 1 <= i <= group_size or i in gathered[rid]:
            raise ValueError("invalid or duplicate CH27 sample index")
        seed_material = f"{ch27_seed}|{rid}|{i}".encode("utf-8")
        expected_seed = int.from_bytes(sha256(seed_material).digest()[:8], "big") & ((1 << 63) - 1)
        if (type(row.get("seed")) is not int or row["seed"] != expected_seed
                or type(row.get("temperature")) not in (int, float) or row["temperature"] != 1
                or "top_k" not in row or row["top_k"] is not None):
            raise ValueError("CH27 sample policy/seed mismatch")
        operands = row.get("operands")
        if (type(operands) is not list or any(type(n) is not int for n in operands)
                or operands != list(rec.spec.operands) or row.get("operation") != rec.spec.operation
                or row.get("group_id") != rec.group_id or row.get("language") != rec.language):
            raise ValueError("CH27 sample provenance mismatch")
        if type(row.get("prompt_ids")) is not list or type(row.get("generated_ids")) is not list:
            raise ValueError("CH27 IDs must be JSON arrays")
        prompt_ids = tuple(row["prompt_ids"])
        _check_ids(prompt_ids, tokenizer.vocab_size, prompt=True)
        if prompt_ids != _prompt(tokenizer, rec, max_context):
            raise ValueError("CH27 prompt differs from trusted record")
        ids = tuple(row["generated_ids"])
        reason = row.get("stop_reason")
        reward = score_completion(tokenizer, ids, rec.spec, stop_reason=reason)
        sample = RolloutSample(ids, row["seed"], reason, reward)
        _check_sample(sample, len(prompt_ids), tokenizer.vocab_size, max_context, max_new_tokens)
        if (type(row.get("reward")) is not int or type(row.get("expected")) is not int
                or "parsed" not in row or (row["parsed"] is not None and type(row["parsed"]) is not int)
                or (row["reward"], row.get("reason"), row["parsed"], row["expected"])
                != (reward.reward, reward.reason, reward.parsed, reward.expected)):
            raise ValueError("stored CH27 reward differs from recomputation")
        gathered[rid][i] = sample
    groups: list[RolloutGroup] = []
    for rid, rec in lookup.items():
        if set(gathered[rid]) != set(range(1, group_size + 1)):
            raise ValueError("missing CH27 sample coverage")
        groups.append(RolloutGroup(rid, _prompt(tokenizer, rec, max_context),
                                   tuple(gathered[rid][i] for i in range(1, group_size + 1))))
    _validate_groups(groups, records, tokenizer, max_context=max_context,
                     group_size=group_size, max_new_tokens=max_new_tokens)
    return tuple(groups)


def _tensorize(groups: tuple[RolloutGroup, ...]) -> dict[str, torch.Tensor]:
    b, g = len(groups), len(groups[0].samples)
    t = max(len(group.prompt_ids) + len(s.generated_ids) - 1
            for group in groups for s in group.samples)
    l = max(len(s.generated_ids) for group in groups for s in group.samples)
    input_ids = torch.full((b, g, t), PAD, dtype=torch.long)
    segment_ids = torch.full_like(input_ids, -1)
    position_ids = torch.full_like(input_ids, -1)
    valid_mask = torch.zeros((b, g, t), dtype=torch.bool)
    # a formal legal value in an inactive position; no gather of -inf because of PAD.
    action_ids = torch.full((b, g, l), EOS, dtype=torch.long)
    action_positions = torch.zeros((b, g, l), dtype=torch.long)
    action_mask = torch.zeros((b, g, l), dtype=torch.bool)
    rewards = torch.zeros((b, g), dtype=torch.float64)
    for bi, group in enumerate(groups):
        p = len(group.prompt_ids)
        for gi, sample in enumerate(group.samples):
            ids = sample.generated_ids
            n = len(ids)
            x = group.prompt_ids + ids[:-1]  # we do not need the last target token in x.
            last = len(x)
            input_ids[bi, gi, :last] = torch.tensor(x, dtype=torch.long)
            segment_ids[bi, gi, :last] = 0
            position_ids[bi, gi, :last] = torch.arange(last, dtype=torch.long)
            valid_mask[bi, gi, :last] = True
            # y_j is predicted from row p-1+j, not from its own row.
            action_ids[bi, gi, :n] = torch.tensor(ids, dtype=torch.long)
            action_positions[bi, gi, :n] = torch.arange(p - 1, p - 1 + n, dtype=torch.long)
            action_mask[bi, gi, :n] = True
            rewards[bi, gi] = sample.reward.reward
    return dict(input_ids=input_ids, segment_ids=segment_ids, position_ids=position_ids,
                valid_mask=valid_mask, action_ids=action_ids, action_positions=action_positions,
                action_mask=action_mask, rewards=rewards)


def collate_rollout_groups(
    groups: Sequence[RolloutGroup], records: Sequence[RLVRRecord], tokenizer: ByteBPETokenizer,
    *, max_context: int, group_size: int = 4, max_new_tokens: int = 8,
) -> GRPORolloutBatch:
    """Packing without mixing segments, an independent row for each answer; padding on the right only."""
    _validate_groups(groups, records, tokenizer, max_context=max_context,
                     group_size=group_size, max_new_tokens=max_new_tokens)
    groups = tuple(groups)
    with TemporaryDirectory(prefix="arabic_llm_grpo_") as tmp:
        path = Path(tmp) / "tokenizer.json"
        tokenizer.save(path)
        digest = sha256(path.read_bytes()).hexdigest()
    return GRPORolloutBatch(**_tensorize(groups), groups=groups,
                           record_ids=tuple(g.record_id for g in groups),
                           vocab_size=tokenizer.vocab_size, tokenizer_sha256=digest,
                           max_context=max_context, max_new_tokens=max_new_tokens)


def validate_rollout_batch(batch: GRPORolloutBatch) -> None:
    """Detecting a change in a tensor, mask or position after rendering, before passing it to the model."""
    if type(batch) not in (GRPORolloutBatch, GRPOBatch):
        raise TypeError("expected a GRPORolloutBatch or GRPOBatch")
    if type(batch.groups) is not tuple or not batch.groups or type(batch.groups[0]) is not RolloutGroup:
        raise ValueError("batch groups must be nonempty immutable tuple")
    if type(batch.groups[0].samples) is not tuple:
        raise ValueError("group samples must use immutable tuple")
    g = len(batch.groups[0].samples)
    _check_plan(g, batch.max_new_tokens, batch.max_context)
    if (type(batch.vocab_size) is not int or batch.vocab_size <= EOS
            or type(batch.tokenizer_sha256) is not str or len(batch.tokenizer_sha256) != 64
            or any(c not in "0123456789abcdef" for c in batch.tokenizer_sha256)):
        raise ValueError("invalid batch tokenizer binding")
    seen: set[str] = set()
    seeds: set[int] = set()
    for group in batch.groups:
        if (type(group) is not RolloutGroup or type(group.record_id) is not str
                or not group.record_id or group.record_id in seen
                or type(group.samples) is not tuple or len(group.samples) != g):
            raise ValueError("malformed or duplicate group")
        seen.add(group.record_id)
        _check_ids(group.prompt_ids, batch.vocab_size, prompt=True)
        for sample in group.samples:
            _check_sample(sample, len(group.prompt_ids), batch.vocab_size,
                          batch.max_context, batch.max_new_tokens)
            if sample.seed in seeds:
                raise ValueError("duplicate sample seed")
            seeds.add(sample.seed)
    if batch.record_ids != tuple(group.record_id for group in batch.groups):
        raise ValueError("record_ids differ from group ordering")
    for name, expected in _tensorize(batch.groups).items():
        actual = getattr(batch, name)
        if (not isinstance(actual, torch.Tensor) or actual.device.type != "cpu"
                or actual.layout != torch.strided or actual.dtype != expected.dtype
                or actual.requires_grad or not torch.equal(actual, expected)):
            raise ValueError(f"batch {name} differs from authoritative raw groups")


def validate_grpo_batch(batch: GRPOBatch) -> None:
    if type(batch) is not GRPOBatch:
        raise TypeError("expected GRPOBatch with cached old/reference logprobs")
    validate_rollout_batch(batch)
    for name in ("old_logprobs", "reference_logprobs"):
        p = getattr(batch, name)
        if (not isinstance(p, torch.Tensor) or p.shape != batch.action_mask.shape
                or p.device.type != "cpu" or p.dtype != torch.float64 or p.layout != torch.strided
                or p.requires_grad or p.grad_fn is not None or not torch.isfinite(p).all().item()
                or (p > 0).any().item() or (p[~batch.action_mask] != 0).any().item()):
            raise ValueError(f"invalid detached {name} cache")


def action_logprobs(model: PackedDecoderLM, batch: GRPORolloutBatch) -> torch.Tensor:
    """[B,G,L] log π_t(y_j | prompt,y_<j), with no gradient in the padding.

    The derived implementation is differentiable. We separate the context and action dimensions: we first pick
    the logits rows [B*G,L,V], then compute an FP64 log_softmax over the legal vocabulary.
    No softmax over time and no fake EOS probabilities.
    """
    validate_rollout_batch(batch)
    if not isinstance(model, PackedDecoderLM):
        raise TypeError("expected PackedDecoderLM")
    cfg = model.config
    if (cfg.binding_mode != "frozen" or cfg.tokenizer_sha256 != batch.tokenizer_sha256
            or cfg.vocab_size != batch.vocab_size or cfg.context_length != batch.max_context
            or model.pad_id != PAD):
        raise ValueError("model and batch tokenizer/context contract differ")
    dtype = model.token_embedding.weight.dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64) or any(
            w.device.type != "cpu" or w.dtype != dtype or w.layout != torch.strided
            for w in model.parameters()):
        raise ValueError("expected homogeneous CPU model weights")
    b, g, t = batch.input_ids.shape
    l = batch.action_mask.shape[-1]
    v = batch.vocab_size
    def flat(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(b * g, t)
    logits = model(flat(batch.input_ids), segment_ids=flat(batch.segment_ids),
                   position_ids=flat(batch.position_ids), valid_mask=flat(batch.valid_mask))
    if (not isinstance(logits, torch.Tensor) or logits.shape != (b*g, t, v)
            or logits.dtype != dtype or logits.device.type != "cpu"
            or logits.layout != torch.strided):
        raise ValueError("invalid causal model logits")
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("nonfinite causal model logits")
    rows = logits[torch.arange(b*g)[:, None], batch.action_positions.reshape(b*g, l)]
    legal = torch.ones(v, dtype=torch.bool)
    legal[[PAD, BOS]] = False
    logp = torch.log_softmax(rows.to(torch.float64).masked_fill(~legal, -torch.inf), dim=-1)
    gathered = logp.gather(-1, batch.action_ids.reshape(b*g, l, 1)).reshape(b, g, l)
    gathered = gathered.masked_fill(~batch.action_mask, 0.0)
    if not torch.isfinite(gathered).all().item():
        raise FloatingPointError("nonfinite selected action logprobs")
    return gathered


def _require_frozen(model: PackedDecoderLM, name: str) -> None:
    if not isinstance(model, PackedDecoderLM):
        raise TypeError(f"{name} must be PackedDecoderLM")
    if any(m.training for m in model.modules()) or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError(f"{name} must be frozen, grad-free and in eval")


@torch.no_grad()
def cache_rollout_logprobs(batch: GRPORolloutBatch, old_policy: PackedDecoderLM,
                           reference: PackedDecoderLM) -> GRPOBatch:
    """Documenting the probabilities of the two independent snapshots; no derivation from them and no update of them."""
    if type(batch) is not GRPORolloutBatch:
        raise TypeError("cache only fresh rollout batches")
    _require_frozen(old_policy, "old_policy")
    _require_frozen(reference, "reference")
    old_storage = {p.untyped_storage().data_ptr() for p in old_policy.parameters()}
    ref_storage = {p.untyped_storage().data_ptr() for p in reference.parameters()}
    if old_policy is reference or old_storage & ref_storage:
        raise ValueError("old_policy and reference must be independent storages")
    old = action_logprobs(old_policy, batch).detach().clone()
    ref = action_logprobs(reference, batch).detach().clone()
    cached = GRPOBatch(**{f.name: getattr(batch, f.name) for f in fields(GRPORolloutBatch)},
                       old_logprobs=old, reference_logprobs=ref)
    validate_grpo_batch(cached)
    return cached
