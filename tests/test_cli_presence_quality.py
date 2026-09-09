"""出席条件质量开关必须通过 TOML 类型检查并正确按数据集覆盖。"""

from __future__ import annotations

from typing import Any

import pytest

from brptd.cli import _dataset_ppch_configs, _ppch_config
from brptd.robustness import PPCHConfig


@pytest.mark.parametrize("invalid", [0, 1, 0.0, 1.0, "true", "false", None, []])
def test_cli_presence_switch_rejects_non_boolean_values(invalid: Any) -> None:
    source = {**PPCHConfig().as_manifest_fragment(), "normalize_history_by_presence": invalid}
    with pytest.raises(RuntimeError, match=r"normalize_history_by_presence.*布尔"):
        _ppch_config(source)


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_presence_switch_is_loaded_without_coercion(enabled: bool) -> None:
    source = {**PPCHConfig().as_manifest_fragment(), "normalize_history_by_presence": enabled}
    assert _ppch_config(source).normalize_history_by_presence is enabled


def test_cli_absent_switch_preserves_default_and_manifest() -> None:
    source = PPCHConfig().as_manifest_fragment()
    loaded = _ppch_config(source)
    assert loaded.normalize_history_by_presence is False
    assert loaded.as_manifest_fragment() == source


def test_dataset_presence_override_changes_only_bmaq() -> None:
    default = PPCHConfig()
    source = {"datasets": {"ibrl": {}, "bmaq": {"normalize_history_by_presence": True}}}
    profiles = dict(_dataset_ppch_configs(source, default))
    assert profiles["ibrl"].normalize_history_by_presence is False
    assert profiles["bmaq"].normalize_history_by_presence is True
    assert profiles["ibrl"].as_manifest_fragment() == default.as_manifest_fragment()


def test_dataset_can_explicitly_disable_global_presence_normalization() -> None:
    default = PPCHConfig(normalize_history_by_presence=True)
    source = {"datasets": {"ibrl": {"normalize_history_by_presence": False}, "bmaq": {}}}
    profiles = dict(_dataset_ppch_configs(source, default))
    assert profiles["ibrl"].normalize_history_by_presence is False
    assert profiles["bmaq"].normalize_history_by_presence is True


def test_dataset_presence_override_rejects_numeric_boolean() -> None:
    source = {"datasets": {"bmaq": {"normalize_history_by_presence": 1}}}
    with pytest.raises(RuntimeError, match=r"normalize_history_by_presence.*布尔"):
        _dataset_ppch_configs(source, PPCHConfig())
