"""YAML configs with single inheritance: `inherits: parent.yaml` merges over the parent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

__all__ = ["load_config", "resolve_path"]

INHERITS_KEY = "inherits"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` onto `base`, returning a new dict."""
    merged = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def _load_one(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    """Load a config and its ancestors."""
    resolved = path.resolve()
    if resolved in seen:
        chain = " -> ".join(p.name for p in (*seen, resolved))
        raise ValueError(f"config inheritance cycle: {chain}")
    if not resolved.is_file():
        raise FileNotFoundError(f"config not found: {path}")

    with resolved.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping, got {type(loaded).__name__}")

    parent_name = loaded.pop(INHERITS_KEY, None)
    if parent_name is None:
        return loaded
    if not isinstance(parent_name, str):
        raise ValueError(f"{path}: `{INHERITS_KEY}` must be a string, got {parent_name!r}")

    parent = _load_one(resolved.parent / parent_name, (*seen, resolved))
    return _deep_merge(parent, loaded)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a config, resolving its `inherits:` chain."""
    return _load_one(Path(path), ())


def resolve_path(config: dict[str, Any], key: str, *, repo_root: str | Path) -> Path:
    """Resolve one entry of the config's `paths` block against the repository root."""
    paths = config["paths"]
    value = paths[key]
    candidate = Path(value)
    return candidate if candidate.is_absolute() else (Path(repo_root) / candidate).resolve()
