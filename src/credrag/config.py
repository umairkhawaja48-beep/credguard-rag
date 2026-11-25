"""YAML configuration with `inherit:` support (a child file overrides keys of its parent, recursively)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path, overrides: dict | None = None) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def parse_overrides(items) -> dict:
    """Turn ["a.b=1", "c=x"] into {"a": {"b": 1}, "c": "x"} (values parsed as YAML)."""
    out: dict = {}
    for it in items or []:
        key, _, val = it.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out
