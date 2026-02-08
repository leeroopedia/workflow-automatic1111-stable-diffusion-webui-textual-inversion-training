"""
Configuration loading and merging utilities.

Supports YAML configuration files with hierarchical overrides
for experiment customization.
"""

import logging
import os
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    logger.info("Loaded configuration from %s", path)
    return config


def merge_configs(
    base: Dict[str, Any],
    override: Dict[str, Any],
) -> Dict[str, Any]:
    """Deep merge two configuration dictionaries.

    Values in `override` take precedence over `base`. Nested dictionaries
    are merged recursively; all other types are replaced.

    Args:
        base: Base configuration dictionary.
        override: Override configuration dictionary.

    Returns:
        Merged configuration dictionary (new dict, inputs unchanged).
    """
    result = base.copy()
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result


def resolve_config(
    config_path: str,
    experiment_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load and resolve a configuration with optional overrides.

    Loads the base config, optionally merges an experiment config on top,
    and finally applies any programmatic overrides.

    Args:
        config_path: Path to the base configuration YAML.
        experiment_path: Optional path to an experiment-specific YAML
            that overrides the base config.
        overrides: Optional dictionary of programmatic overrides applied last.

    Returns:
        Fully resolved configuration dictionary.
    """
    config = load_config(config_path)

    if experiment_path is not None:
        experiment_config = load_config(experiment_path)
        config = merge_configs(config, experiment_config)

    if overrides is not None:
        config = merge_configs(config, overrides)

    return config
