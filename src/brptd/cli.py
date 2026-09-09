"""BRPTD 的受限命令行入口。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

from .experiments import (
    CIBPComparisonConfig,
    CIBPConfig,
    ComparisonConfig,
    ExperimentConfig,
    run_attack_matrix,
    run_cibp_comparison_matrix,
    run_cibp_matrix,
    run_comparison_matrix,
)
from .robustness import PPCHConfig
from .simulation import AttackParameters, CIBPParameters


def _toml(path: Path) -> Mapping[str, Any]:
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        try:
            import tomli as tomllib
        except ModuleNotFoundError as error:
            raise RuntimeError("Python 3.10 需要安装 tomli 才能读取实验配置") from error
    with path.open("rb") as handle:
        parsed = tomllib.load(handle)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"配置根必须是表：{path}")
    return parsed


def _table(source: Mapping[str, Any], name: str) -> dict[str, Any]:
    """读取一个必需的 TOML 表，并在边界处完成类型收窄。"""

    value = source.get(name)
    if not isinstance(value, dict):
        raise RuntimeError(f"配置缺少 {name} 表")
    return {str(key): item for key, item in value.items()}


def _attack_parameters(source: Mapping[str, Any]) -> AttackParameters:
    """把版本化 TOML 中的攻击数值转换为不可变运行参数。"""

    return AttackParameters(
        bias_offset=_toml_real(source, "bias"),
        drift_per_round=_toml_real(source, "drift_per_round"),
        spike_upper_probability=_toml_real(source, "spike_upper_probability"),
        fang_step_size=_toml_real(source, "fang_step_size"),
        fang_maximum_steps=_toml_integer(source, "fang_maximum_steps"),
        fang_tolerance=_toml_real(source, "fang_tolerance"),
    )


def _time_config(source: Mapping[str, Any]) -> dict[str, Any]:
    """读取时间折字段，确保它们确实成为运行器输入而非仅作注释。"""

    return {
        "outer_starts": _toml_real_array(source, "outer_starts"),
        "outer_fraction": _toml_real(source, "outer_fraction"),
        "embargo_rounds": _toml_integer(source, "embargo_rounds"),
        "block_length": _toml_integer(source, "block_length"),
        "blocks_per_fold": _toml_integer(source, "blocks_per_fold"),
        "minimum_coverage": _toml_real(source, "minimum_coverage"),
    }


def _parallelism(source: Mapping[str, Any], override: int | None) -> int:
    """显式 CLI 值覆盖 TOML，并在配置边界拒绝布尔值和非正整数。"""

    try:
        value = source["parallelism"] if override is None else override
    except KeyError as error:
        raise RuntimeError("运行配置缺少字段：parallelism") from error
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RuntimeError("parallelism 至少为 1 且必须是整数")
    return value


def _toml_integer(source: Mapping[str, Any], name: str) -> int:
    """读取 TOML 整数，拒绝布尔值、浮点数和数字字符串。"""

    try:
        value = source[name]
    except KeyError as error:
        raise RuntimeError(f"配置缺少字段：{name}") from error
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"配置字段 {name} 必须是 TOML 整数")
    return value


def _toml_real(source: Mapping[str, Any], name: str) -> float:
    """读取 TOML 实数，允许整数写法但拒绝布尔值和数字字符串。"""

    try:
        value = source[name]
    except KeyError as error:
        raise RuntimeError(f"配置缺少字段：{name}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"配置字段 {name} 必须是 TOML 数值")
    return float(value)


def _toml_array(source: Mapping[str, Any], name: str) -> list[Any]:
    """读取 TOML 数组，拒绝标量和其他容器类型。"""

    try:
        value = source[name]
    except KeyError as error:
        raise RuntimeError(f"配置缺少字段：{name}") from error
    if not isinstance(value, list):
        raise RuntimeError(f"配置字段 {name} 必须是 TOML 数组")
    return value


def _toml_integer_array(source: Mapping[str, Any], name: str) -> tuple[int, ...]:
    """读取整数数组，并逐项拒绝布尔值、浮点数和数字字符串。"""

    values = _toml_array(source, name)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise RuntimeError(f"配置字段 {name} 必须是 TOML 整数数组")
    return tuple(values)


def _toml_real_array(source: Mapping[str, Any], name: str) -> tuple[float, ...]:
    """读取实数数组，允许整数写法并逐项拒绝布尔值和字符串。"""

    values = _toml_array(source, name)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise RuntimeError(f"配置字段 {name} 必须是 TOML 数值数组")
    return tuple(float(value) for value in values)


def _toml_string(source: Mapping[str, Any], name: str) -> str:
    """读取 TOML 字符串，禁止通过 ``str`` 静默转换。"""

    try:
        value = source[name]
    except KeyError as error:
        raise RuntimeError(f"配置缺少字段：{name}") from error
    if not isinstance(value, str):
        raise RuntimeError(f"配置字段 {name} 必须是 TOML 字符串")
    return value


def _toml_string_array(source: Mapping[str, Any], name: str) -> tuple[str, ...]:
    """读取字符串数组，禁止把数值或布尔值转换为方案名。"""

    values = _toml_array(source, name)
    if any(not isinstance(value, str) for value in values):
        raise RuntimeError(f"配置字段 {name} 必须是 TOML 字符串数组")
    return tuple(values)


def _ppch_config(source: Mapping[str, Any]) -> PPCHConfig:
    """把 TOML 协议表转换为实际参与每轮计算的 PP-CH 参数。"""

    # 可选参数沿用算法默认值；显式声明后仍需完整的数值类型和范围校验。
    defaults = PPCHConfig()
    source = {
        "lower_tail_strength": defaults.lower_tail_strength,
        "lower_tail_min_support": defaults.lower_tail_min_support,
        "history_hampel_mix": defaults.history_hampel_mix,
        "lower_tail_support_radius": defaults.lower_tail_support_radius,
        **source,
    }
    normalize_history_by_presence = source.get("normalize_history_by_presence", False)
    if type(normalize_history_by_presence) is not bool:
        raise RuntimeError("配置字段 normalize_history_by_presence 必须是 TOML 布尔值")
    return PPCHConfig(
        window_length=_toml_integer(source, "window_length"),
        decay=_toml_real(source, "decay"),
        alpha=_toml_real(source, "alpha"),
        beta=_toml_real(source, "beta"),
        cold_start=_toml_real(source, "cold_start"),
        cook_k=_toml_real(source, "cook_k"),
        minimum_scale=_toml_real(source, "minimum_scale"),
        effective_parameter_ratio=_toml_real(source, "effective_parameter_ratio"),
        minimum_leverage=_toml_real(source, "minimum_leverage"),
        maximum_leverage=_toml_real(source, "maximum_leverage"),
        leverage_exponent=_toml_real(source, "leverage_exponent"),
        epsilon=_toml_real(source, "epsilon"),
        hampel_z_max=_toml_real(source, "hampel_z_max"),
        hampel_a=_toml_real(source, "hampel_a"),
        hampel_b=_toml_real(source, "hampel_b"),
        hampel_c=_toml_real(source, "hampel_c"),
        lower_tail_strength=_toml_real(source, "lower_tail_strength"),
        lower_tail_min_support=_toml_real(source, "lower_tail_min_support"),
        history_hampel_mix=_toml_real(source, "history_hampel_mix"),
        lower_tail_support_radius=_toml_real(source, "lower_tail_support_radius"),
        normalize_history_by_presence=normalize_history_by_presence,
    )


def _dataset_ppch_configs(source: Mapping[str, Any], default: PPCHConfig) -> tuple[tuple[str, PPCHConfig], ...]:
    """严格合并可选的数据集级 PP-CH 部分覆盖。"""

    raw_profiles = source.get("datasets")
    if raw_profiles is None:
        return ()
    if not isinstance(raw_profiles, dict):
        raise RuntimeError("protocol.datasets 必须是表")
    profiles = {str(key): value for key, value in raw_profiles.items()}
    supported_datasets = ("ibrl", "bmaq", "stock")
    unknown_datasets = set(profiles) - set(supported_datasets)
    if unknown_datasets:
        raise RuntimeError(f"未知数据集协议配置：{sorted(unknown_datasets)}")
    supported_fields = {item.name for item in fields(PPCHConfig)}
    default_values = default.as_manifest_fragment()
    result: list[tuple[str, PPCHConfig]] = []
    for dataset in supported_datasets:
        if dataset not in profiles:
            continue
        overrides = _table(profiles, dataset)
        unknown_fields = set(overrides) - supported_fields
        if unknown_fields:
            raise RuntimeError(f"{dataset} 协议配置包含未知字段：{sorted(unknown_fields)}")
        merged = {**default_values, **overrides}
        result.append((dataset, _ppch_config(merged)))
    return tuple(result)


def _toml_boolean(source: Mapping[str, Any], name: str) -> bool:
    """读取布尔参数，避免整数或字符串被静默转成开关。"""

    value = source.get(name)
    if not isinstance(value, bool):
        raise RuntimeError(f"配置字段 {name} 必须是 TOML 布尔值")
    return value


def _experiment_config(
    source: Mapping[str, Any],
    proof_mode: str | None,
    parallelism: int | None,
    *,
    attacks: tuple[str, ...],
    attack_parameters: AttackParameters | None = None,
) -> ExperimentConfig:
    """四个入口共享本地输入、时间折和协议参数的读取规则。"""

    run = _table(source, "run")
    datasets = _table(source, "datasets")
    protocol = _table(source, "protocol")
    trials = _table(source, "trials")
    ibrl = _table(datasets, "ibrl")
    bmaq = _table(datasets, "bmaq")
    stock = _table(datasets, "stock")
    initialization = (
        _table(source, "bmaq_initialization")
        if "bmaq_initialization" in source
        else {"center_mix": 0.0, "cold_first_score": False}
    )
    unknown_initialization = set(initialization) - {"center_mix", "cold_first_score"}
    if unknown_initialization:
        raise RuntimeError(f"bmaq_initialization 包含未知字段：{sorted(unknown_initialization)}")
    default_ppch_config = _ppch_config(protocol)
    return ExperimentConfig(
        proof_mode=proof_mode if proof_mode is not None else _toml_string(run, "proof_mode"),
        bin_count=_toml_integer(run, "bin_count"),
        attacks=attacks,
        trial_ids=_toml_integer_array(trials, "ids"),
        bootstrap_resamples=_toml_integer(run, "bootstrap_resamples"),
        bootstrap_seed=_toml_integer(run, "bootstrap_seed"),
        parallelism=_parallelism(run, parallelism),
        ibrl_worker_count=_toml_integer(ibrl, "worker_count"),
        bmaq_worker_count=_toml_integer(bmaq, "worker_count"),
        stock_worker_count=_toml_integer(stock, "worker_count"),
        stock_split_size=_toml_integer(stock, "split_size"),
        ibrl_malicious_count=_toml_integer(ibrl, "malicious_count") if "malicious_count" in ibrl else 15,
        bmaq_malicious_count=_toml_integer(bmaq, "malicious_count") if "malicious_count" in bmaq else 4,
        stock_malicious_count=_toml_integer(stock, "malicious_count") if "malicious_count" in stock else 15,
        stock_split=_toml_string(stock, "split"),
        bmaq_center_mix=_toml_real(initialization, "center_mix"),
        bmaq_cold_first_score=_toml_boolean(initialization, "cold_first_score"),
        tgtd_group_counts=tuple(
            (dataset, _toml_integer(_table(datasets, dataset), "tgtd_group_count"))
            for dataset in ("ibrl", "bmaq", "stock")
        ),
        attack_parameters=attack_parameters if attack_parameters is not None else AttackParameters(),
        ppch_config=default_ppch_config,
        dataset_ppch_configs=_dataset_ppch_configs(protocol, default_ppch_config),
        **_time_config(trials),
    )


def _load_attack_config(
    path: Path,
    proof_mode: str | None,
    parallelism: int | None = None,
) -> ExperimentConfig:
    """读取五攻击参数，并将数据集初始化策略交给运行器。"""

    source = _toml(path)
    attacks = _table(source, "attacks")
    return _experiment_config(
        source,
        proof_mode,
        parallelism,
        attacks=_toml_string_array(attacks, "names"),
        attack_parameters=_attack_parameters(attacks),
    )


def _load_comparison_config(
    path: Path,
    proof_mode: str | None,
    parallelism: int | None = None,
) -> ComparisonConfig:
    """读取 BRPTD 与七个外部基线的运行参数。"""

    source = _toml(path)
    return ComparisonConfig(
        experiment=_load_attack_config(path, proof_mode, parallelism),
        schemes=_toml_string_array(_table(source, "baselines"), "names"),
    )


def _load_cibp_config(
    path: Path,
    proof_mode: str | None,
    parallelism: int | None = None,
) -> CIBPConfig:
    """读取 CIBP 两种载荷、三种机制及本地输入配置。"""

    source = _toml(path)
    cibp = _table(source, "cibp")
    expected_fields = {
        "payloads",
        "arms",
        "nominal_malicious_ratios",
        "camouflage_rounds",
        "bias_offset",
        "drift_per_burst_round",
        "spike_upper_probability",
    }
    if set(cibp) != expected_fields:
        raise RuntimeError(
            f"cibp 配置字段必须精确匹配，缺失={sorted(expected_fields - set(cibp))}，"
            f"额外={sorted(set(cibp) - expected_fields)}"
        )
    return CIBPConfig(
        experiment=_experiment_config(source, proof_mode, parallelism, attacks=("bias",)),
        payloads=_toml_string_array(cibp, "payloads"),
        arms=_toml_string_array(cibp, "arms"),
        nominal_malicious_ratios=_toml_real_array(cibp, "nominal_malicious_ratios"),
        parameters=CIBPParameters(
            camouflage_rounds=_toml_integer(cibp, "camouflage_rounds"),
            bias_offset=_toml_real(cibp, "bias_offset"),
            drift_per_burst_round=_toml_real(cibp, "drift_per_burst_round"),
            spike_upper_probability=_toml_real(cibp, "spike_upper_probability"),
        ),
    )


def _load_cibp_comparison_config(
    path: Path,
    proof_mode: str | None,
    parallelism: int | None = None,
) -> CIBPComparisonConfig:
    """读取三种 BRPTD 机制与七个外部基线的十方案配置。"""

    source = _toml(path)
    schemes = _table(source, "schemes")
    if set(schemes) != {"names"}:
        raise RuntimeError("schemes 配置只能包含 names")
    return CIBPComparisonConfig(
        cibp=_load_cibp_config(path, proof_mode, parallelism),
        schemes=_toml_string_array(schemes, "names"),
    )


def _add_common_experiment_options(parser: argparse.ArgumentParser) -> None:
    """要求调用者显式选择数据集、配置和所有文件路径。"""

    parser.add_argument("--dataset", choices=("ibrl", "bmaq", "stock"), required=True, help="本地输入的数据集格式")
    parser.add_argument("--config", type=Path, required=True, help="运行参数 TOML 文件")
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="IBRL 文本文件、BMAQ 十二站 CSV 目录或 Stock 双 ZIP 所在目录",
    )
    parser.add_argument("--output-path", type=Path, required=True, help="本次运行的 CSV 与 JSON 输出目录")
    parser.add_argument("--parallelism", type=int, help="覆盖配置中的独立 trial 并行度")
    parser.add_argument(
        "--proof-mode",
        choices=("contract", "sampled", "full"),
        help="contract 检查数值契约；sampled 抽样生成证明；full 逐条生成证明，后两项需要原生后端",
    )


def build_parser() -> argparse.ArgumentParser:
    """构造仅覆盖公开算法运行和证明检查的命令树。"""

    parser = argparse.ArgumentParser(prog="brptd", description="BRPTD 本地算法与证明运行工具")
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("experiment", help="读取本地文件并执行实验")
    experiment_commands = experiment.add_subparsers(dest="experiment_command", required=True)
    for name, description in (
        ("attacks", "BRPTD 五类攻击"),
        ("compare", "BRPTD 与七个外部基线的八方案比较"),
        ("cibp", "CIBP 两种载荷与三种机制"),
        ("cibp-compare", "CIBP 三种机制与七个外部基线的十方案比较"),
    ):
        _add_common_experiment_options(experiment_commands.add_parser(name, help=description))
    proof = commands.add_parser("proof", help="需要原生后端的 Ristretto255 证明检查")
    proof_commands = proof.add_subparsers(dest="proof_command", required=True)
    validate = proof_commands.add_parser("validate", help="执行真实证明正例和篡改负例，需要原生后端")
    validate.add_argument("--output-path", type=Path, default=Path("proof_validate.json"), help="检查结果 JSON 路径")
    return parser


def _proof_validate(output_path: Path) -> int:
    from .artifacts import write_manifest
    from .proofs import ProofVerificationError, ResidualBinProof, build_proof_context, verify_residual_bin
    from .proofs.testing import (
        encrypt_measurements_deterministic,
        generate_test_keypair,
        prove_residual_bin_deterministic,
    )

    keypair = generate_test_keypair(seed=20260901)
    measurements = (26, 65)
    truths = (25, 80)
    etas = (1, 1)
    domains = ((20, 30), (60, 85))
    context = build_proof_context(
        task="proof-validate",
        dataset="fixture",
        worker="fixture-worker",
        round_id=0,
        truths=truths,
        etas=etas,
        measurement_domains=domains,
        delta_bin=8,
        public_key=keypair.public_key,
    )
    encrypted = encrypt_measurements_deterministic(measurements, keypair.public_key, seed=20260902)
    proof = prove_residual_bin_deterministic(
        encrypted,
        truths,
        etas,
        domains,
        8,
        keypair.public_key,
        context,
        seed=20260903,
    )
    result = verify_residual_bin(proof, truths, etas, domains, 8, keypair.public_key, context)
    tampered = bytearray(proof.payload)
    tampered[-1] ^= 1
    try:
        verify_residual_bin(ResidualBinProof(bytes(tampered)), truths, etas, domains, 8, keypair.public_key, context)
    except ProofVerificationError:
        tamper_status = "rejected"
    else:
        raise RuntimeError("篡改后的证明意外通过验证")
    write_manifest(
        output_path,
        {
            "context_digest": result.context_digest,
            "label": result.label,
            "positive_status": "verified",
            "tamper_status": tamper_status,
        },
    )
    return 0


def _print_counts(**counts: int) -> int:
    """向标准输出写入便于脚本读取的运行记录数。"""

    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    """执行 CLI，并把输入与运行错误渲染为标准错误输出。"""

    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "proof":
            return _proof_validate(arguments.output_path)
        if arguments.experiment_command == "attacks":
            attack_config = _load_attack_config(arguments.config, arguments.proof_mode, arguments.parallelism)
            attack_result = run_attack_matrix(
                dataset=arguments.dataset,
                data_path=arguments.data_path,
                output_directory=arguments.output_path,
                config=attack_config,
            )
            return _print_counts(
                round_records=len(attack_result.round_metrics),
                trial_records=len(attack_result.trial_metrics),
            )
        if arguments.experiment_command == "compare":
            comparison_config = _load_comparison_config(arguments.config, arguments.proof_mode, arguments.parallelism)
            comparison_result = run_comparison_matrix(
                dataset=arguments.dataset,
                data_path=arguments.data_path,
                output_directory=arguments.output_path,
                config=comparison_config,
            )
            return _print_counts(
                round_records=len(comparison_result.round_metrics),
                trial_records=len(comparison_result.trial_metrics),
            )
        if arguments.experiment_command == "cibp":
            cibp_config = _load_cibp_config(arguments.config, arguments.proof_mode, arguments.parallelism)
            cibp_result = run_cibp_matrix(
                dataset=arguments.dataset,
                data_path=arguments.data_path,
                output_directory=arguments.output_path,
                config=cibp_config,
            )
            return _print_counts(
                paired_records=len(cibp_result.paired_metrics),
                proof_samples=len(cibp_result.proof_samples),
                round_records=len(cibp_result.round_metrics),
                trial_records=len(cibp_result.trial_metrics),
            )
        if arguments.experiment_command == "cibp-compare":
            cibp_comparison_config = _load_cibp_comparison_config(
                arguments.config, arguments.proof_mode, arguments.parallelism
            )
            cibp_comparison_result = run_cibp_comparison_matrix(
                dataset=arguments.dataset,
                data_path=arguments.data_path,
                output_directory=arguments.output_path,
                config=cibp_comparison_config,
            )
            return _print_counts(
                baseline_paired_records=len(cibp_comparison_result.baseline_paired_metrics),
                proof_samples=len(cibp_comparison_result.proof_samples),
                round_records=len(cibp_comparison_result.round_metrics),
                trial_records=len(cibp_comparison_result.trial_metrics),
                validation_paired_records=len(cibp_comparison_result.validation_paired_metrics),
            )
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        parser.error(str(error))
    parser.error("无法识别命令")


if __name__ == "__main__":
    raise SystemExit(main())
