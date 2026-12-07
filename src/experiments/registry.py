"""Lazy model registry.

Why lazy: a model module may be missing or broken (e.g. no GPU build) when the
runner starts. Importing on demand means a missing module skips that one model with a clear
message instead of killing the whole sweep.
"""
from __future__ import annotations

import importlib
import inspect
import re
from dataclasses import dataclass

from src.models.base import Recommender

# model name -> (module path, class names to try). If none of the class names exist, the
# module is scanned for a Recommender subclass whose `name` attribute equals the model name.
REGISTRY: dict[str, tuple[str, tuple[str, ...]]] = {
    "random": ("src.models.pop", ("RandomRec", "Random")),
    "mostpop": ("src.models.pop", ("MostPop",)),
    "decaypop": ("src.models.pop", ("DecayPop",)),
    "history": ("src.models.history", ("UserHistory", "History")),
    "itemknn": ("src.models.itemknn", ("ItemKNN",)),
    "audioknn": ("src.models.audioknn", ("AudioKNN",)),
    "ials": ("src.models.mf", ("IALS", "iALS")),
    "bpr": ("src.models.mf", ("BPR",)),
    "sasrec": ("src.models.sasrec", ("SASRec",)),
    "sid_sasrec": ("src.models.sid_sasrec", ("SIDSASRec", "SidSASRec", "SID_SASRec")),
    "sid_only_sasrec": ("src.models.sid_sasrec", ("SIDOnlySASRec",)),
    "ranker": ("src.models.ranker", ("LambdaRanker",)),
}


class ModelUnavailable(RuntimeError):
    """Raised when a model's module is missing or does not define the expected class."""


@dataclass
class ModelSpec:
    name: str
    cls: type

    def build(self) -> Recommender:
        return self.cls()


def _find_class(module, model: str, candidates: tuple[str, ...]) -> type | None:
    for cname in candidates:
        obj = getattr(module, cname, None)
        if inspect.isclass(obj):
            return obj
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if (issubclass(obj, Recommender) and obj is not Recommender
                and obj.__module__ == module.__name__
                and getattr(obj, "name", "").lower() == model):
            return obj
    return None


def resolve(model: str) -> ModelSpec:
    """Import the model's module now; raise ModelUnavailable with the reason if that fails."""
    if model not in REGISTRY:
        raise ModelUnavailable(f"{model}: not in registry (known: {', '.join(REGISTRY)})")
    module_path, candidates = REGISTRY[model]
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as e:
        raise ModelUnavailable(f"{model}: module {module_path} not found ({e.name})") from e
    except Exception as e:  # a half-written module should not stop the sweep
        raise ModelUnavailable(f"{model}: importing {module_path} failed: {e!r}") from e
    cls = _find_class(module, model, candidates)
    if cls is None:
        raise ModelUnavailable(f"{model}: no class {candidates} in {module_path}")
    return ModelSpec(model, cls)


def available(models: list[str]) -> tuple[list[ModelSpec], dict[str, str]]:
    """Split a model list into importable specs and {model: reason} for the rest."""
    specs, missing = [], {}
    for m in models:
        try:
            specs.append(resolve(m))
        except ModelUnavailable as e:
            missing[m] = str(e)
    return specs, missing


def call_with_supported(fn, *args, **cfg):
    """Call fn, dropping cfg keys it cannot take (models differ in which knobs they expose).

    Explicit signatures are filtered up front. Models that take **cfg and forward it (e.g.
    into a config dataclass) reject unknown keys with TypeError; those keys are dropped one
    at a time and the call retried. Only runner-provided keys may be dropped: a typo in a
    user --cfg key still fails loudly.
    """
    params = inspect.signature(fn).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        cfg = {k: v for k, v in cfg.items() if k in params}
    while True:
        try:
            return fn(*args, **cfg)
        except TypeError as e:
            m = re.search(r"unexpected keyword argument '(\w+)'", str(e))
            if not m or m.group(1) not in cfg or m.group(1) not in DROPPABLE:
                raise
            cfg.pop(m.group(1))


# keys the runner adds for every model; a model that cannot use them simply ignores them
DROPPABLE = {"data_root", "num_threads", "seed", "val_split"}
