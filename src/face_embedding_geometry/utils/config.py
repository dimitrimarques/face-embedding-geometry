"""YAML recipe composition with explicit rejection of unported methodology."""

import copy
import os
from pathlib import Path

import yaml


def merge_config(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = (
            merge_config(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
        )
    return result


def expand_environment(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: expand_environment(item) for key, item in value.items()}
    return value


def load_config(path: str | Path, stack: tuple = ()) -> dict:
    path = Path(path).resolve()
    if path in stack:
        raise ValueError("Cyclic YAML configuration includes")
    raw = expand_environment(yaml.safe_load(path.read_text()))
    if not isinstance(raw, dict):
        raise ValueError("YAML root must be a mapping")
    base = {}
    references = raw.pop("includes", [])
    if "extends" in raw:
        references = [raw.pop("extends"), *references]
    for reference in references:
        location = Path(reference)
        if not location.is_absolute():
            location = path.parent / location
        base = merge_config(base, load_config(location, (*stack, path)))
    return merge_config(base, raw)
