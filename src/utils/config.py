"""Configuration utilities.

Load YAML configs and merge them.
"""

from __future__ import annotations

from pathlib import Path


def load_yaml(path: str) -> dict:
    """Load a YAML config file.

    Args:
        path: path to .yaml file

    Returns:
        dict: parsed config

    Raises:
        ImportError: if PyYAML is not installed
    """
    try:
        import yaml
    except ImportError:
        raise ImportError(
            "PyYAML is required for config loading. "
            "Install with: pip install pyyaml"
        )

    with open(path, "r") as f:
        return yaml.safe_load(f)


def deep_update(base: dict, override: dict) -> dict:
    """Deep merge override into base.

    Args:
        base: base configuration dict
        override: override configuration dict

    Returns:
        dict: merged configuration (base updated with override values)
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result
