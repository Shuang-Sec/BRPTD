"""公开命令、配置类型和数据集参数的契约测试。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from brptd.cli import (
    _dataset_ppch_configs,
    _load_attack_config,
    _load_cibp_comparison_config,
    _load_cibp_config,
    _load_comparison_config,
    _ppch_config,
    build_parser,
    main,
)
from brptd.robustness import PPCHConfig

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
EXPERIMENT_COMMANDS = ("attacks", "compare", "cibp", "cibp-compare")
COMPARISON_SCHEMES = ("brptd", "opttf", "tdadp", "eptd", "blind", "rctd", "tgtd", "iptd")
CIBP_SCHEMES = (
    "brptd_proof_on_forged",
    "brptd_proof_off_forged",
    "brptd_proof_on_consistent",
    *COMPARISON_SCHEMES[1:],
)


def _arguments(command: str, tmp_path: Path) -> list[str]:
    return [
        "experiment",
        command,
        "--dataset",
        "ibrl",
        "--config",
        str(tmp_path / "config.toml"),
        "--data-path",
        str(tmp_path / "input.txt"),
        "--output-path",
        str(tmp_path / "output"),
    ]


@pytest.mark.parametrize("command", EXPERIMENT_COMMANDS)
@pytest.mark.parametrize("dataset", ("ibrl", "bmaq", "stock"))
def test_public_experiment_accepts_explicit_local_paths(command: str, dataset: str, tmp_path: Path) -> None:
    arguments = _arguments(command, tmp_path)
    arguments[3] = dataset
    parsed = build_parser().parse_args([*arguments, "--parallelism", "2", "--proof-mode", "contract"])
    assert parsed.dataset == dataset
    assert parsed.config == tmp_path / "config.toml"
    assert parsed.data_path == tmp_path / "input.txt"
    assert parsed.output_path == tmp_path / "output"
    assert parsed.parallelism == 2
    assert parsed.proof_mode == "contract"


@pytest.mark.parametrize("command", EXPERIMENT_COMMANDS)
@pytest.mark.parametrize("option", ("--dataset", "--config", "--data-path", "--output-path"))
def test_experiment_requires_each_explicit_input(command: str, option: str, tmp_path: Path) -> None:
    arguments = _arguments(command, tmp_path)
    position = arguments.index(option)
    del arguments[position : position + 2]
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(arguments)
    assert raised.value.code == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["data", "fetch", "ibrl"],
        ["experiment", "buckets"],
        ["experiment", "bucket-sensitivity"],
        ["experiment", "baseline-extension"],
    ],
)
def test_removed_commands_are_rejected(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(arguments)
    assert raised.value.code == 2


def test_proof_validation_accepts_explicit_json_output(tmp_path: Path) -> None:
    parsed = build_parser().parse_args(["proof", "validate", "--output-path", str(tmp_path / "proof.json")])
    assert parsed.output_path == tmp_path / "proof.json"


def test_proof_help_explains_native_backend(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["experiment", "attacks", "--help"])
    assert raised.value.code == 0
    help_text = capsys.readouterr().out
    assert "contract" in help_text
    assert "sampled" in help_text
    assert "full" in help_text
    assert "原生" in help_text


def test_attack_config_keeps_dataset_protocol_and_bmaq_initialization() -> None:
    config = _load_attack_config(CONFIG_ROOT / "attacks.toml", "contract", 2)
    assert config.attacks == ("bias", "drift", "spike", "flip", "fang")
    assert config.proof_mode == "contract"
    assert config.parallelism == 2
    assert config.bmaq_center_mix == 1.0
    assert config.bmaq_cold_first_score is True
    bmaq = config.ppch_config_for("bmaq")
    assert bmaq.window_length == 100
    assert bmaq.decay == 1.0
    assert bmaq.alpha == 4.0
    assert bmaq.beta == 1.5
    assert bmaq.normalize_history_by_presence is True
    assert config.ppch_config_for("ibrl").normalize_history_by_presence is False
    stock = config.ppch_config_for("stock")
    assert stock.alpha == 1.2
    assert stock.beta == 2.5
    assert stock.cook_k == 2.25
    assert dict(config.tgtd_group_counts) == {"ibrl": 5, "bmaq": 3, "stock": 5}
    assert config.stock_worker_count == 50
    assert config.stock_split_size == 20


def test_comparison_config_has_all_eight_schemes() -> None:
    config = _load_comparison_config(CONFIG_ROOT / "attacks.toml", None)
    assert config.schemes == COMPARISON_SCHEMES


def test_cibp_config_keeps_payload_parameters_and_all_ten_schemes() -> None:
    config = _load_cibp_comparison_config(CONFIG_ROOT / "cibp.toml", "contract", 2)
    assert config.schemes == CIBP_SCHEMES
    assert config.cibp.payloads == ("cibp_bias", "cibp_spike")
    assert config.cibp.arms == ("proof_on_forged", "proof_off_forged", "proof_on_consistent")
    assert config.cibp.nominal_malicious_ratios == (0.1, 0.2, 0.3, 0.4, 0.5)
    assert config.cibp.parameters.camouflage_rounds == 5
    assert config.cibp.parameters.bias_offset == 1.8
    assert config.cibp.parameters.drift_per_burst_round == 0.13
    assert config.cibp.experiment.ppch_config_for("ibrl").beta == 1.25
    assert config.cibp.experiment.ppch_config_for("bmaq").cook_k == 6.0
    assert config.cibp.experiment.ppch_config_for("stock").beta == 2.5
    assert config.proof_mode == "contract"
    assert config.parallelism == 2


@pytest.mark.parametrize("loader", (_load_attack_config, _load_comparison_config))
def test_attack_loaders_reject_empty_proof_override(loader: Any) -> None:
    with pytest.raises(RuntimeError, match="proof_mode"):
        loader(CONFIG_ROOT / "attacks.toml", "")


@pytest.mark.parametrize("loader", (_load_cibp_config, _load_cibp_comparison_config))
def test_cibp_loaders_reject_empty_proof_override(loader: Any) -> None:
    with pytest.raises(RuntimeError, match="proof_mode"):
        loader(CONFIG_ROOT / "cibp.toml", "")


@pytest.mark.parametrize(
    ("field", "invalid"),
    [("window_length", True), ("window_length", 5.0), ("window_length", "5"), ("alpha", True), ("beta", "1")],
)
def test_protocol_fields_reject_numeric_coercion(field: str, invalid: Any) -> None:
    source = {**PPCHConfig().as_manifest_fragment(), field: invalid}
    with pytest.raises(RuntimeError, match=field):
        _ppch_config(source)


def test_protocol_tail_parameters_reach_global_config() -> None:
    expected = PPCHConfig(
        lower_tail_strength=1.0,
        lower_tail_min_support=0.8,
        history_hampel_mix=1.0,
        lower_tail_support_radius=0.4,
    )
    assert _ppch_config(expected.as_manifest_fragment()) == expected


@pytest.mark.parametrize("dataset", ("ibrl", "bmaq", "stock"))
def test_protocol_tail_parameters_reach_dataset_override(dataset: str) -> None:
    source = {
        "datasets": {
            dataset: {
                "lower_tail_strength": 1.0,
                "lower_tail_min_support": 0.8,
                "history_hampel_mix": 1.0,
                "lower_tail_support_radius": 0.4,
            }
        }
    }
    expected = PPCHConfig(
        lower_tail_strength=1.0,
        lower_tail_min_support=0.8,
        history_hampel_mix=1.0,
        lower_tail_support_radius=0.4,
    )
    assert dict(_dataset_ppch_configs(source, PPCHConfig()))[dataset] == expected


def test_protocol_tail_parameters_inherit_and_accept_explicit_zero_override() -> None:
    default = PPCHConfig(
        lower_tail_strength=0.6,
        lower_tail_min_support=0.8,
        history_hampel_mix=0.5,
        lower_tail_support_radius=1.2,
    )
    source = {"datasets": {"ibrl": {}, "stock": {"lower_tail_strength": 0.0}}}
    profiles = dict(_dataset_ppch_configs(source, default))
    assert profiles["ibrl"] == default
    assert profiles["stock"] == replace(default, lower_tail_strength=0.0)


def test_protocol_omitted_tail_parameters_keep_algorithm_defaults() -> None:
    default = PPCHConfig()
    assert _ppch_config(default.as_manifest_fragment()) == default


@pytest.mark.parametrize("scope", ("global", "dataset"))
@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("lower_tail_strength", -0.1),
        ("lower_tail_strength", 1.1),
        ("lower_tail_min_support", -0.1),
        ("lower_tail_min_support", 1.1),
        ("history_hampel_mix", -0.1),
        ("history_hampel_mix", 1.1),
        ("lower_tail_support_radius", -0.1),
        ("lower_tail_support_radius", float("inf")),
    ],
)
def test_protocol_tail_parameters_reject_invalid_ranges(scope: str, field: str, invalid: float) -> None:
    with pytest.raises(ValueError, match=field):
        if scope == "global":
            _ppch_config({**PPCHConfig().as_manifest_fragment(), field: invalid})
        else:
            _dataset_ppch_configs({"datasets": {"stock": {field: invalid}}}, PPCHConfig())


@pytest.mark.parametrize(
    "field",
    ("lower_tail_strength", "lower_tail_min_support", "history_hampel_mix", "lower_tail_support_radius"),
)
@pytest.mark.parametrize("invalid", (True, "0.5"))
def test_protocol_tail_parameters_reject_numeric_coercion(field: str, invalid: Any) -> None:
    with pytest.raises(RuntimeError, match=field):
        _ppch_config({**PPCHConfig().as_manifest_fragment(), field: invalid})


@pytest.mark.parametrize(
    "source",
    [{"datasets": []}, {"datasets": {"unknown": {}}}, {"datasets": {"ibrl": {"unknown": 1}}}],
)
def test_dataset_overrides_reject_unknown_names_and_fields(source: dict[str, Any]) -> None:
    with pytest.raises(RuntimeError):
        _dataset_ppch_configs(source, PPCHConfig())


@pytest.mark.parametrize(
    ("valid", "invalid", "field"),
    [
        ("bin_count = 8192", "bin_count = true", "bin_count"),
        ("parallelism = 1", "parallelism = 0", "parallelism"),
        ("malicious_count = 15", "malicious_count = true", "malicious_count"),
        ("tgtd_group_count = 5", "tgtd_group_count = 2.0", "tgtd_group_count"),
        ("center_mix = 1.0", "center_mix = true", "center_mix"),
        ("cold_first_score = true", "cold_first_score = 1", "cold_first_score"),
        ("split_size = 20", "split_size = false", "split_size"),
    ],
)
def test_execution_config_rejects_invalid_field_types(tmp_path: Path, valid: str, invalid: str, field: str) -> None:
    source = (CONFIG_ROOT / "attacks.toml").read_text(encoding="utf-8")
    assert valid in source
    path = tmp_path / "invalid.toml"
    path.write_text(source.replace(valid, invalid, 1), encoding="utf-8")
    with pytest.raises(RuntimeError, match=field):
        _load_attack_config(path, None)


def test_bad_config_returns_actionable_cli_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(_arguments("attacks", tmp_path))
    assert raised.value.code == 2
    assert str(tmp_path / "config.toml") in capsys.readouterr().err
