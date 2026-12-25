"""CH21: resuming a complete window on CPU, reading an explicit state, not pickle.

The restored state is new; it does not change a live model. This unit relies on the
CH18–20 contracts (including the LossScaler's own fields). It does not save the gradients of a partial window, hooks,
or outside RNG (such as NumPy). Checking the data contract, the tokenizer files
and the match of the window order remains the responsibility of whoever builds the expected link.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import platform
import random
import re
import sys
from collections.abc import Iterable
from pathlib import Path
import torch

from .accumulation import AccumulationEngine
from .adamw import ReferenceAdamW, _options
from .checkpoint_io import read_checkpoint, write_checkpoint
from .lr_schedule import WarmupCosineSchedule
from .model_config import ModelConfig
from .packed_data import PackedBatch, validate_packed_batch
from .packed_decoder import PackedDecoderLM
from .precision import LossScaler, PrecisionPolicy

FORMAT = "arabic_llm.training_checkpoint.ch21.v1"


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _fields(value, fields, name):
    if type(value) is not dict or set(value) != set(fields.split()):
        raise ValueError(f"invalid {name} fields")


def _int(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {name}")
    return value


def _hex(value, name):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"invalid SHA-256: {name}")


@dataclass(frozen=True)
class CheckpointBinding:
    """An independent link from the reading application: the configuration, the contract fingerprints, the order and the experiment."""
    config: ModelConfig
    data_sha256: str
    order_sha256: str
    windows_per_epoch: tuple[int, ...]
    run_sha256: str

    def __post_init__(self):
        if not isinstance(self.config, ModelConfig):
            raise TypeError("config must be ModelConfig")
        for name in ("data_sha256", "order_sha256", "run_sha256"):
            _hex(getattr(self, name), name)
        if type(self.windows_per_epoch) is not tuple or not self.windows_per_epoch:
            raise ValueError("windows_per_epoch must be a nonempty tuple")
        for count in self.windows_per_epoch:
            _int(count, "windows_per_epoch item", minimum=1)

    def to_dict(self):
        return {"config": self.config.to_dict(), "data_sha256": self.data_sha256,
                "order_sha256": self.order_sha256,
                "windows_per_epoch": list(self.windows_per_epoch),
                "run_sha256": self.run_sha256}


@dataclass(frozen=True)
class DataCursor:
    """The next position (base zero), with a single legal end: (number of epochs, 0)."""
    epoch: int
    next_window: int

    def __post_init__(self):
        _int(self.epoch, "epoch")
        _int(self.next_window, "next_window")

    def consumed(self, binding: CheckpointBinding) -> int:
        counts = binding.windows_per_epoch
        if self.epoch == len(counts) and self.next_window == 0:
            return sum(counts)
        if self.epoch >= len(counts) or self.next_window >= counts[self.epoch]:
            raise ValueError("cursor outside canonical window plan")
        return sum(counts[:self.epoch]) + self.next_window

    def advance(self, binding: CheckpointBinding) -> DataCursor:
        self.consumed(binding)
        counts = binding.windows_per_epoch
        if self.epoch == len(counts):
            raise ValueError("cannot advance completed cursor")
        if self.next_window + 1 == counts[self.epoch]:
            return DataCursor(self.epoch + 1, 0)
        return DataCursor(self.epoch, self.next_window + 1)


def fingerprint_windows(epochs: Iterable[Iterable[Iterable[PackedBatch]]]
                        ) -> tuple[str, tuple[int, ...]]:
    """A fingerprint of the full order of the epochs, windows, batches, their rows and their actual content.
    It uses up the input: use a prepared bounded plan, or rebuild it after the computation.
    """
    h = sha256(b"CH21/window-plan/v1\0")
    counts = []
    def add(value):
        payload = _json(value)
        h.update(len(payload).to_bytes(8, "big"))
        h.update(payload)
    for epoch, windows in enumerate(epochs):
        add(["epoch", epoch])
        count = 0
        for window, batches in enumerate(windows):
            add(["window", window])
            n = 0
            for batch in batches:
                validate_packed_batch(batch)
                if batch.split != "train" or batch.input_ids.device.type != "cpu":
                    raise ValueError("plan requires CPU train batches")
                add({"rows": [asdict(row) for row in batch.rows],
                     "vocab_size": batch.vocab_size, "split": batch.split,
                     "target_count": batch.target_count,
                     "tensors": {name: getattr(batch, name).tolist() for name in
                                 ("input_ids", "labels", "valid_mask", "segment_ids",
                                  "position_ids", "lengths")}})
                n += 1
            if not n:
                raise ValueError("empty window")
            add(["end-window", n])
            count += 1
        if not count:
            raise ValueError("empty epoch")
        add(["end-epoch", count])
        counts.append(count)
    if not counts:
        raise ValueError("empty plan")
    return h.hexdigest(), tuple(counts)


@dataclass(frozen=True)
class RestoredTraining:
    engine: AccumulationEngine
    binding: CheckpointBinding
    cursor: DataCursor


def _runtime():
    # a signature of the environment; it does not claim a guaranteed match across different hardware or versions.
    return {"torch": str(torch.__version__), "python": platform.python_version(),
            "machine": platform.machine(), "byteorder": sys.byteorder,
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "mkldnn_available": torch.backends.mkldnn.is_available()}


def _rng_python_payload():
    ver, internal, gaussian = random.getstate()
    return [ver, list(internal), gaussian]


def _validate_rng(py, tr):
    if (type(py) is not list or len(py) != 3 or type(py[0]) is not int
            or type(py[1]) is not list or any(type(x) is not int for x in py[1])
            or (py[2] is not None and (type(py[2]) is not float or not math.isfinite(py[2])))):
        raise ValueError("invalid Python RNG")
    py_state = (py[0], tuple(py[1]), py[2])
    if py[0] != random.getstate()[0] or len(py[1]) != len(random.getstate()[1]):
        raise ValueError("incompatible Python RNG")
    random.Random().setstate(py_state)
    if (not isinstance(tr, torch.Tensor) or tr.dtype != torch.uint8 or tr.device.type != "cpu"
            or tr.shape != torch.get_rng_state().shape):
        raise ValueError("invalid torch CPU RNG")
    torch.Generator(device="cpu").set_state(tr)
    return py_state, tr


def _options_json(group, *, defaults=False):
    expected = {"lr", "betas", "eps", "weight_decay"}
    provided = set(group) - (set() if defaults else {"params"})
    if provided not in [expected, expected | {"initial_lr"}]:
        raise ValueError("unsupported optimizer options")
    lr, b1, b2, eps, wd = _options(group)
    out = {"lr": lr, "betas": [b1, b2], "eps": eps, "weight_decay": wd}
    if "initial_lr" in group:
        value = group["initial_lr"]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid initial_lr")
        out["initial_lr"] = float(value)
    return out


def _options_from_json(payload, *, defaults=False):
    if type(payload) is not dict:
        raise ValueError("invalid optimizer options")
    out = _options_json(payload, defaults=defaults)
    if _json(out) != _json(payload):
        raise ValueError("noncanonical optimizer options")
    out["betas"] = tuple(out["betas"])
    return out


def _scaler_payload(scaler):
    if scaler is None:
        return None
    if type(scaler) is not LossScaler:
        raise TypeError("unsupported loss scaler")
    return {"scale": scaler.scale, "growth_tracker": scaler.growth_tracker,
            "growth_factor": scaler._growth_factor, "backoff_factor": scaler._backoff_factor,
            "growth_interval": scaler._growth_interval, "min_scale": scaler._min_scale,
            "max_scale": scaler._max_scale}


def _scaler_restore(payload):
    if payload is None:
        return None
    _fields(payload, "scale growth_tracker growth_factor backoff_factor growth_interval min_scale max_scale", "scaler")
    scaler = LossScaler(init_scale=payload["scale"], growth_factor=payload["growth_factor"],
                        backoff_factor=payload["backoff_factor"], growth_interval=payload["growth_interval"],
                        min_scale=payload["min_scale"], max_scale=payload["max_scale"])
    tracker = _int(payload["growth_tracker"], "growth tracker")
    if tracker >= scaler._growth_interval:
        raise ValueError("growth tracker outside interval")
    scaler._growth_tracker = tracker
    if _json(_scaler_payload(scaler)) != _json(payload):
        raise ValueError("noncanonical scaler state")
    return scaler


def _check_cpu_model(model, precision):
    if type(model) is not PackedDecoderLM:
        raise TypeError("checkpoint only supports PackedDecoderLM")
    named = dict(model.named_parameters())
    if not named or set(model.state_dict()) != set(named) or tuple(model.buffers()):
        raise ValueError("unsupported model state/buffers")
    if precision.validate_parameters(tuple(named.values())).type != "cpu":
        raise ValueError("CH21 checkpoint supports CPU only")
    if (model.config.tie_embeddings and model.lm_head_weight is not model.token_embedding.weight
            or not model.config.tie_embeddings and model.lm_head_weight is model.token_embedding.weight):
        raise ValueError("broken embedding tie")
    if (any(b.attention.backend != model.backend or b.attention.rope.base != model.base
            or b.norm1.eps != model.eps or b.norm2.eps != model.eps for b in model.blocks)
            or model.final_norm.eps != model.eps):
        raise ValueError("inconsistent backend/base/eps among model layers")
    if any(not torch.isfinite(p).all().item() for p in named.values()):
        raise ValueError("nonfinite model parameters")
    # hooks, subclasses and structural changes are not part of the contract.
    for m in model.modules():
        if any(getattr(m, k, {}) for k in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks",
                                         "_backward_pre_hooks")):
            raise ValueError("active module hooks are not checkpointed")
    if any(getattr(p, "_backward_hooks", None) or getattr(p, "_post_accumulate_grad_hooks", None)
           for p in named.values()):
        raise ValueError("active parameter hooks are not checkpointed")
    return named


def _model_payload(model, named):
    return {"base": model.base, "eps": model.eps, "backend": model.backend,
            "modes": {name: m.training for name, m in model.named_modules()},
            "trainable": {name: p.requires_grad for name, p in named.items()}}


def _engine_payload(engine):
    return {"schedule": asdict(engine.schedule), "accumulation_steps": engine.accumulation_steps,
            "max_grad_norm": engine.max_grad_norm, "precision": engine.precision.mode,
            "scaler": _scaler_payload(engine.scaler), "completed_updates": engine.completed_updates,
            "attempted_windows": engine.attempted_windows}


def _owned(optimizer, named):
    trainable = {name for name, p in named.items() if p.requires_grad}
    by_id = {id(p): name for name, p in named.items()}
    groups = []
    observed = []
    for group in optimizer.param_groups:
        if not group.get("params"):
            raise ValueError("empty parameter group")
        names = []
        for p in group["params"]:
            if id(p) not in by_id:
                raise ValueError("foreign optimizer parameter")
            names.append(by_id[id(p)])
        groups.append(dict(_options_json(group), params=names))
        observed.extend(names)
    if not groups or len(observed) != len(set(observed)) or set(observed) != trainable:
        raise ValueError("optimizer must own each trainable parameter once")
    return groups, trainable


def _optimizer_payload(optimizer, named, engine, tensors):
    if type(optimizer) is not ReferenceAdamW:
        raise TypeError("unsupported optimizer")
    groups, trainable = _owned(optimizer, named)
    defaults = _options_json(optimizer.defaults, defaults=True)
    k = engine.completed_updates
    steps = {}
    state_names = {id(p) for p in optimizer.state}
    wanted = {id(named[n]) for n in trainable} if k else set()
    if state_names != wanted:
        raise ValueError("optimizer state coverage differs from completed updates")
    for name in sorted(trainable):
        if not k:
            break
        p = named[name]
        step, m, v = optimizer._old_state(p, optimizer.state.get(p))
        if step != k:
            raise ValueError("optimizer step differs from completed updates")
        tensors["moment1/" + name] = m.detach().clone()
        tensors["moment2/" + name] = v.detach().clone()
        steps[name] = step
    if k and any(group["lr"] != engine.schedule.lr_at(k) for group in groups):
        raise ValueError("optimizer learning rate inconsistent with last committed step")
    if any(getattr(optimizer, key, {}) for key in ("_optimizer_step_pre_hooks", "_optimizer_step_post_hooks")):
        raise ValueError("optimizer hooks are not checkpointed")
    return {"defaults": defaults, "groups": groups, "steps": steps}


def _check_progress(engine, binding, cursor):
    if not isinstance(binding, CheckpointBinding) or not isinstance(cursor, DataCursor):
        raise TypeError("expected checkpoint binding and cursor")
    k = _int(engine.completed_updates, "completed updates")
    a = _int(engine.attempted_windows, "attempted windows")
    if k > engine.schedule.total_steps or k > a or a != cursor.consumed(binding):
        raise ValueError("cursor and train counters inconsistent")
    # the total number of steps can cover every window; a skip does not use an LR update.
    if engine.schedule.total_steps != sum(binding.windows_per_epoch):
        raise ValueError("schedule total_steps differs from window plan")
    if engine.model.config != binding.config:
        raise ValueError("model configuration differs from binding")
    if engine.scaler is not None:
        if engine.scaler.growth_tracker > k:
            raise ValueError("scaler tracker exceeds successful updates")
        _scaler_restore(_scaler_payload(engine.scaler))


def save_training_checkpoint(path: str | Path, engine: AccumulationEngine,
                             binding: CheckpointBinding, cursor: DataCursor) -> None:
    """A synchronous call only between train_window calls; no saving of the partial graph/gradient."""
    if type(engine) is not AccumulationEngine:
        raise TypeError("expected AccumulationEngine")
    _check_progress(engine, binding, cursor)
    named = _check_cpu_model(engine.model, engine.precision)
    tensors = {"model/" + name: p.detach().clone() for name, p in named.items()}
    tensors["rng/torch_cpu"] = torch.get_rng_state()
    py = _rng_python_payload()
    _validate_rng(py, tensors["rng/torch_cpu"])
    payload = {"format": FORMAT, "binding": binding.to_dict(), "runtime": _runtime(),
               "cursor": asdict(cursor), "model": _model_payload(engine.model, named),
               "engine": _engine_payload(engine),
               "optimizer": _optimizer_payload(engine.optimizer, named, engine, tensors),
               "python_rng": py}
    write_checkpoint(path, payload, tensors)


def _require_tensor(tensors, key, p):
    if key not in tensors:
        raise ValueError(f"missing tensor {key}")
    value = tensors[key]
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.layout != torch.strided
            or not value.is_contiguous() or value.dtype != p.dtype or value.shape != p.shape):
        raise ValueError(f"tensor incompatible: {key}")
    if not torch.isfinite(value).all().item():
        raise ValueError(f"nonfinite tensor: {key}")
    return value


def _restore_payload(meta, tensors, expected_binding):
    _fields(meta, "format binding runtime cursor model engine optimizer python_rng", "training checkpoint")
    if meta["format"] != FORMAT:
        raise ValueError("unsupported training checkpoint format")
    if _json(meta["binding"]) != _json(expected_binding.to_dict()):
        raise ValueError("checkpoint binding mismatch")
    if _json(meta["runtime"]) != _json(_runtime()):
        raise ValueError("checkpoint runtime mismatch")
    _fields(meta["cursor"], "epoch next_window", "cursor")
    cursor = DataCursor(**meta["cursor"])
    ep = meta["engine"]
    _fields(ep, "schedule accumulation_steps max_grad_norm precision scaler completed_updates attempted_windows", "engine")
    _fields(ep["schedule"], "total_steps warmup_steps peak_lr min_lr", "schedule")
    schedule = WarmupCosineSchedule(**ep["schedule"])
    policy = PrecisionPolicy(ep["precision"])
    policy.validate_device("cpu")
    scaler = _scaler_restore(ep["scaler"])
    k = _int(ep["completed_updates"], "completed updates")
    a = _int(ep["attempted_windows"], "attempted windows")
    if (k > a or k > schedule.total_steps or a != cursor.consumed(expected_binding)
            or schedule.total_steps != sum(expected_binding.windows_per_epoch)):
        raise ValueError("inconsistent checkpoint progress")
    if policy.mode == "bf16" and scaler is not None:
        raise ValueError("BF16 checkpoint cannot carry scaler")
    mp = meta["model"]
    _fields(mp, "base eps backend modes trainable", "model")
    # a new model from the expected configuration (no arbitrary dimensions from the file).
    model = PackedDecoderLM(expected_binding.config, seed=0, base=mp["base"],
                            eps=mp["eps"], backend=mp["backend"],
                            dtype=policy.parameter_dtype, device="cpu")
    named, modules = dict(model.named_parameters()), dict(model.named_modules())
    for key, expected in (("trainable", named), ("modes", modules)):
        if (type(mp[key]) is not dict or set(mp[key]) != set(expected)
                or any(type(value) is not bool for value in mp[key].values())):
            raise ValueError(f"invalid model {key}")
    required = {"rng/torch_cpu"}
    with torch.no_grad():
        for name, p in named.items():
            key = "model/" + name
            required.add(key)
            p.copy_(_require_tensor(tensors, key, p))
            p.requires_grad_(mp["trainable"][name])
    for name, m in modules.items():
        m.training = mp["modes"][name]
    named = _check_cpu_model(model, policy)
    op = meta["optimizer"]
    _fields(op, "defaults groups steps", "optimizer")
    defaults = _options_from_json(op["defaults"], defaults=True)
    if type(op["groups"]) is not list or not op["groups"]:
        raise ValueError("optimizer groups must be a nonempty list")
    groups, used = [], set()
    trainable = {n for n, p in named.items() if p.requires_grad}
    for group in op["groups"]:
        if type(group) is not dict or "params" not in group:
            raise ValueError("invalid parameter group")
        names = group["params"]
        if (type(names) is not list or not names or any(type(n) is not str for n in names)
                or len(names) != len(set(names)) or set(names)&used or set(names)-trainable):
            raise ValueError("invalid named optimizer parameter mapping")
        used.update(names)
        opts = _options_from_json({n: v for n,v in group.items() if n!="params"}, defaults=True)
        groups.append(dict(opts, params=[named[n] for n in names]))
    if used != trainable:
        raise ValueError("optimizer does not cover trainable parameters")
    opt = ReferenceAdamW(groups, **{n:v for n,v in defaults.items() if n!="initial_lr"})
    opt.defaults.update(defaults)
    steps = op["steps"]
    if type(steps) is not dict or set(steps) != (trainable if k else set()):
        raise ValueError("invalid optimizer steps coverage")
    for name, step in steps.items():
        if type(step) is not int or step != k:
            raise ValueError("optimizer steps must equal completed updates")
        p = named[name]
        k1,k2 = "moment1/"+name, "moment2/"+name
        required.update((k1,k2))
        m = _require_tensor(tensors,k1,p).clone()
        v = _require_tensor(tensors,k2,p).clone()
        if (v < 0).any().item():
            raise ValueError("negative second moment")
        opt.state[p] = {"step":step, "exp_avg":m, "exp_avg_sq":v}
    if set(tensors) != required:
        raise ValueError("unexpected or missing checkpoint tensors")
    engine = AccumulationEngine(model,opt,schedule,accumulation_steps=ep["accumulation_steps"],
                                max_grad_norm=ep["max_grad_norm"],precision=policy,scaler=scaler,
                                completed_updates=k,attempted_windows=a)
    _check_progress(engine, expected_binding, cursor)
    # a round-trip check that the loader did not drop an option or convert a type implicitly.
    if _json(_model_payload(model,named)) != _json(mp) or _json(_engine_payload(engine)) != _json(ep):
        raise ValueError("noncanonical model or engine metadata")
    if _json(_optimizer_payload(opt,named,engine,{})) != _json(op):
        raise ValueError("noncanonical optimizer state")
    py,tr = _validate_rng(meta["python_rng"],tensors["rng/torch_cpu"])
    return RestoredTraining(engine,expected_binding,cursor), py,tr


def load_training_checkpoint(path: str | Path, expected_binding: CheckpointBinding, *,
                             restore_rng: bool = True) -> RestoredTraining:
    """Check, then build, then restore the generators; a failure does not change the random state."""
    if not isinstance(expected_binding, CheckpointBinding) or type(restore_rng) is not bool:
        raise TypeError("expected CheckpointBinding and bool restore_rng")
    old_py, old_tr = random.getstate(),torch.get_rng_state()
    try:
        meta,tensors = read_checkpoint(path)
        restored,py,tr = _restore_payload(meta,tensors,expected_binding)
        if restore_rng:
            random.setstate(py)
            torch.set_rng_state(tr)
        else:
            random.setstate(old_py)
            torch.set_rng_state(old_tr)
    except BaseException:
        random.setstate(old_py)
        torch.set_rng_state(old_tr)
        raise
    return restored
