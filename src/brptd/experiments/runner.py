"""从显式本地输入执行 BRPTD 攻击矩阵及逐轮证明。"""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from brptd.artifacts import write_manifest, write_round_metrics, write_summary, write_trial_metrics
from brptd.metrics import (
    RoundMetrics,
    TrialMetrics,
    average_ranks,
    crse_ratio,
    invalid_round_rate,
    malicious_weight_share,
    proof_acceptance_rate,
    standardized_crse,
    summarize_trial_metrics,
    worker_spearman,
)
from brptd.numeric import (
    ResidualBinConfig,
    compute_residual_bin,
    encode,
    exact_residual,
)
from brptd.robustness import PPCHConfig, PPCHState
from brptd.simulation import (
    ATTACKS,
    DEFAULT_ATTACK_PARAMETERS,
    AggregationPreview,
    AttackParameters,
    BaseScenario,
    FangEvaluator,
    build_attack_scenario,
    optimize_fang_round,
)

from .inputs import InputScenario, scenarios_from_data
from .round_core import compute_residual_scores, weighted_update
from .round_core import initial_reference as compute_initial_reference

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]
TaskT = TypeVar("TaskT")
ResultT = TypeVar("ResultT")


class ExperimentError(RuntimeError):
    """实验配置、数据可用性或证明模式不满足契约。"""


PROOF_MODES = ("contract", "sampled", "full")
DATASETS = ("ibrl", "bmaq", "stock")


@dataclass(frozen=True)
class ExperimentConfig:
    """算法数值参数与本地输入的时间折配置。"""

    proof_mode: str = "sampled"
    bin_count: int = 8192
    attacks: tuple[str, ...] = ATTACKS
    trial_ids: tuple[int, ...] = tuple(range(202600, 202620))
    bootstrap_resamples: int = 10_000
    bootstrap_seed: int = 20260901
    ibrl_worker_count: int = 50
    bmaq_worker_count: int = 12
    stock_worker_count: int = 50
    stock_split_size: int = 20
    ibrl_malicious_count: int = 15
    bmaq_malicious_count: int = 4
    stock_malicious_count: int = 15
    stock_split: str = "test"
    bmaq_center_mix: float = 0.0
    bmaq_cold_first_score: bool = False
    tgtd_group_counts: tuple[tuple[str, int], ...] = (("ibrl", 5), ("bmaq", 3), ("stock", 5))
    block_length: int = 15
    minimum_coverage: float = 0.80
    outer_starts: tuple[float, ...] = (0.40, 0.55, 0.70, 0.85)
    outer_fraction: float = 0.15
    embargo_rounds: int = 15
    blocks_per_fold: int = 5
    parallelism: int = 1
    attack_parameters: AttackParameters = DEFAULT_ATTACK_PARAMETERS
    ppch_config: PPCHConfig = field(default_factory=PPCHConfig)
    dataset_ppch_configs: tuple[tuple[str, PPCHConfig], ...] = ()

    def __post_init__(self) -> None:
        if self.proof_mode not in PROOF_MODES:
            raise ExperimentError(f"proof_mode 必须属于 {PROOF_MODES}")
        for name in (
            "bin_count",
            "bootstrap_resamples",
            "block_length",
            "blocks_per_fold",
            "ibrl_worker_count",
            "bmaq_worker_count",
            "stock_worker_count",
            "stock_split_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ExperimentError(f"{name} 必须为正整数")
        if not 0 < self.minimum_coverage <= 1:
            raise ExperimentError("minimum_coverage 必须位于 (0, 1]")
        if tuple(self.attacks) != tuple(dict.fromkeys(self.attacks)) or not self.attacks:
            raise ExperimentError("attacks 必须非空且不可重复")
        if any(attack not in ATTACKS for attack in self.attacks):
            raise ExperimentError("attacks 包含未支持攻击")
        if (
            not self.trial_ids
            or len(set(self.trial_ids)) != len(self.trial_ids)
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in self.trial_ids)
        ):
            raise ExperimentError("trial_ids 必须含互异的非负整数")
        for dataset in DATASETS:
            count = getattr(self, f"{dataset}_malicious_count")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ExperimentError(f"{dataset} 的 malicious_count 必须为非负整数")
            if count >= getattr(self, f"{dataset}_worker_count"):
                raise ExperimentError(f"{dataset} 的 malicious_count 必须小于 worker_count")
        if not self.outer_starts or any(
            not math.isfinite(float(value)) or not 0.0 < float(value) < 1.0 for value in self.outer_starts
        ):
            raise ExperimentError("outer_starts 必须包含有限且位于 (0, 1) 的起点")
        normalized_starts = tuple(float(value) for value in self.outer_starts)
        if tuple(sorted(normalized_starts)) != normalized_starts or len(set(normalized_starts)) != len(
            normalized_starts
        ):
            raise ExperimentError("outer_starts 必须严格递增")
        if not math.isfinite(self.outer_fraction) or not 0.0 < self.outer_fraction <= 1.0:
            raise ExperimentError("outer_fraction 必须位于 (0, 1]")
        if isinstance(self.embargo_rounds, bool) or not isinstance(self.embargo_rounds, int) or self.embargo_rounds < 0:
            raise ExperimentError("embargo_rounds 必须为非负整数")
        if len(self.trial_ids) != len(self.outer_starts) * self.blocks_per_fold:
            raise ExperimentError("trial_ids 数量必须等于时间折数乘每折块数")
        if self.stock_split not in {"dev", "test"}:
            raise ExperimentError("stock_split 必须为 dev 或 test")
        from .initialization import initialization_policy

        initialization_policy(self.bmaq_center_mix, self.bmaq_cold_first_score)
        groups = dict(self.tgtd_group_counts)
        if len(groups) != len(self.tgtd_group_counts) or any(
            dataset not in DATASETS or isinstance(count, bool) or not isinstance(count, int) or count <= 0
            for dataset, count in self.tgtd_group_counts
        ):
            raise ExperimentError("tgtd_group_counts 必须为不重复数据集的正整数组数")
        if isinstance(self.parallelism, bool) or not isinstance(self.parallelism, int):
            raise TypeError("parallelism 必须是整数")
        if self.parallelism < 1:
            raise ExperimentError("parallelism 至少为 1")
        if not isinstance(self.attack_parameters, AttackParameters):
            raise ExperimentError("attack_parameters 必须是 AttackParameters")
        if not isinstance(self.ppch_config, PPCHConfig):
            raise ExperimentError("ppch_config 必须是 PPCHConfig")
        if not isinstance(self.dataset_ppch_configs, tuple):
            raise TypeError("dataset_ppch_configs 必须是不可变二元组")
        dataset_names: list[str] = []
        for entry in self.dataset_ppch_configs:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("dataset_ppch_configs 的每项必须是二元组")
            dataset, dataset_config = entry
            if dataset not in DATASETS:
                raise ExperimentError(f"未知数据集协议配置：{dataset}")
            if not isinstance(dataset_config, PPCHConfig):
                raise TypeError(f"{dataset} 的协议配置必须是 PPCHConfig")
            dataset_names.append(dataset)
        if len(set(dataset_names)) != len(dataset_names):
            raise ExperimentError("数据集协议配置不可重复")

    def ppch_config_for(self, dataset: str) -> PPCHConfig:
        """返回数据集的完整有效配置，未覆盖字段继承全局默认值。"""

        if dataset not in DATASETS:
            raise ExperimentError(f"未知数据集：{dataset}")
        for configured_dataset, dataset_config in self.dataset_ppch_configs:
            if configured_dataset == dataset:
                return dataset_config
        return self.ppch_config

    def malicious_count_for(self, dataset: str) -> int:
        """按显式数据集选择攻击人数。"""
        if dataset not in DATASETS:
            raise ExperimentError(f"未知数据集：{dataset}")
        return int(getattr(self, f"{dataset}_malicious_count"))

    def as_manifest_fragment(self) -> dict[str, Any]:
        return {
            "attacks": list(self.attacks),
            "bin_count": self.bin_count,
            "block_length": self.block_length,
            "bootstrap_resamples": self.bootstrap_resamples,
            "bootstrap_seed": self.bootstrap_seed,
            "bmaq_malicious_count": self.bmaq_malicious_count,
            "bmaq_worker_count": self.bmaq_worker_count,
            "stock_malicious_count": self.stock_malicious_count,
            "stock_split": self.stock_split,
            "stock_worker_count": self.stock_worker_count,
            "stock_split_size": self.stock_split_size,
            "bmaq_initialization": {"center_mix": self.bmaq_center_mix, "cold_first_score": self.bmaq_cold_first_score},
            "tgtd_group_counts": dict(self.tgtd_group_counts),
            "embargo_rounds": self.embargo_rounds,
            "ibrl_malicious_count": self.ibrl_malicious_count,
            "ibrl_worker_count": self.ibrl_worker_count,
            "minimum_coverage": self.minimum_coverage,
            "outer_fraction": self.outer_fraction,
            "outer_starts": list(self.outer_starts),
            "parallelism": self.parallelism,
            "blocks_per_fold": self.blocks_per_fold,
            "proof_mode": self.proof_mode,
            "trial_ids": list(self.trial_ids),
            "attack_parameters": self.attack_parameters.as_manifest_fragment(),
            "protocol": self.ppch_config.as_manifest_fragment(),
            "protocol_by_dataset": {
                dataset: self.ppch_config_for(dataset).as_manifest_fragment() for dataset in DATASETS
            },
        }


@dataclass(frozen=True)
class ExperimentRun:
    """一次运行产生的内存记录和已发布文件路径。"""

    round_metrics: tuple[RoundMetrics, ...]
    trial_metrics: tuple[TrialMetrics, ...]
    proof_failures: tuple[str, ...]
    output_directory: Path | None = None


def _ordered_parallel_map(
    worker: Callable[[TaskT], ResultT],
    tasks: Sequence[TaskT],
    *,
    parallelism: int,
) -> Iterable[ResultT]:
    """按输入顺序执行独立任务，避免并发调度改变制品行序。"""

    if isinstance(parallelism, bool) or not isinstance(parallelism, int):
        raise TypeError("parallelism 必须是整数")
    if parallelism < 1:
        raise ExperimentError("parallelism 至少为 1")
    if parallelism == 1:
        for task in tasks:
            yield worker(task)
        return
    with ProcessPoolExecutor(max_workers=parallelism) as executor:
        yield from executor.map(worker, tasks, chunksize=1)


@dataclass(frozen=True)
class BRPTDTrace:
    """一次 BRPTD 执行产生的攻击报告、分桶状态和验证轨迹。"""

    reports: FloatArray
    initial_reference: FloatArray
    exact_estimates: FloatArray
    bucket_estimates: FloatArray
    bucket_weights: tuple[FloatArray, ...]
    exact_scores: tuple[FloatArray, ...]
    proxy_scores: tuple[FloatArray, ...]
    verified: tuple[BoolArray, ...]
    valid_updates: tuple[bool, ...]
    proof_acceptance_rates: tuple[float, ...]
    malicious_mask: BoolArray
    proof_failures: tuple[str, ...]


@dataclass
class _ProofAuditor:
    mode: str
    dataset: str
    attack: str
    selected_trial_id: int
    trial_id: int
    bin_config: ResidualBinConfig
    failures: list[str] = field(default_factory=list)
    sampled_honest_done: bool = False
    sampled_malicious_done: bool = False

    def should_run_real(self, round_index: int, is_malicious: bool, present: bool, round_count: int) -> bool:
        if not present:
            return False
        if self.mode == "full":
            return True
        if self.mode != "sampled" or self.trial_id != self.selected_trial_id:
            return False
        if round_index == 0 and not is_malicious and not self.sampled_honest_done:
            self.sampled_honest_done = True
            return True
        if round_index == round_count - 1 and is_malicious and not self.sampled_malicious_done:
            self.sampled_malicious_done = True
            return True
        return False

    def verify(
        self,
        *,
        report: FloatArray,
        reference: FloatArray,
        worker_id: str,
        round_index: int,
        is_malicious: bool,
        present: bool,
        round_count: int,
    ) -> bool:
        """先执行整数契约，再按模式选择真实 Ristretto 证明。"""

        if not present:
            return False
        try:
            encoded_report = tuple(encode(float(value)) for value in report)
            encoded_truth = tuple(encode(float(value)) for value in reference)
            residual = exact_residual(encoded_report, encoded_truth, self.bin_config)
            bucket = compute_residual_bin(residual, self.bin_config)
            if not bucket.lower <= residual <= bucket.upper:
                return False
        except (OverflowError, ValueError) as error:
            self.failures.append(f"contract:{self.dataset}:{self.attack}:{round_index}:{worker_id}:{error}")
            return False
        if not self.should_run_real(round_index, is_malicious, present, round_count):
            return True
        try:
            # 真实证明仅服务研究一致性检查。密钥来自 testing 辅助，不构成部署密钥管理。
            from brptd.proofs import build_proof_context, verify_residual_bin
            from brptd.proofs.testing import (
                encrypt_measurements_deterministic,
                generate_test_keypair,
                prove_residual_bin_deterministic,
            )

            seed_material = f"{self.dataset}|{self.attack}|{self.trial_id}|{round_index}|{worker_id}".encode()
            seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
            keypair = generate_test_keypair(seed=seed)
            context = build_proof_context(
                task="brptd-experiment",
                dataset=self.dataset,
                worker=worker_id,
                round_id=round_index,
                truths=encoded_truth,
                etas=self.bin_config.etas,
                measurement_domains=self.bin_config.domains,
                delta_bin=self.bin_config.delta_bin,
                public_key=keypair.public_key,
            )
            encrypted = encrypt_measurements_deterministic(encoded_report, keypair.public_key, seed=seed + 1)
            proof = prove_residual_bin_deterministic(
                encrypted,
                encoded_truth,
                self.bin_config.etas,
                self.bin_config.domains,
                self.bin_config.delta_bin,
                keypair.public_key,
                context,
                seed=seed + 2,
            )
            result = verify_residual_bin(
                proof,
                encoded_truth,
                self.bin_config.etas,
                self.bin_config.domains,
                self.bin_config.delta_bin,
                keypair.public_key,
                context,
            )
            return result.label == bucket.label and result.lower == bucket.lower and result.upper == bucket.upper
        except Exception as error:
            self.failures.append(f"real-proof:{self.dataset}:{self.attack}:{round_index}:{worker_id}:{error}")
            return False


class _RoundFangEvaluator(FangEvaluator):
    """把当前桶残差 PP-CH 预览适配给 Fang，接口中没有攻击标签。"""

    def __init__(self, reference: FloatArray, bin_config: ResidualBinConfig) -> None:
        self._reference = np.array(reference, dtype=np.float64, copy=True)
        self._bin_config = bin_config

    def preview(self, reports: FloatArray, present: BoolArray, state: Any) -> AggregationPreview:
        if not isinstance(state, PPCHState):
            raise ExperimentError("Fang 预览状态必须为 PPCHState")
        _exact, proxy, _labels = compute_residual_scores(reports, present, self._reference, self._bin_config)
        decision = state.preview(
            tuple(float(value) for value in proxy),
            tuple(bool(value) for value in present),
            tuple(bool(value) for value in present),
        )
        estimate = weighted_update(reports, present, decision.final_weights, self._reference)
        return AggregationPreview(
            estimate=estimate, weights=np.asarray(decision.final_weights), valid_update=decision.valid_update
        )


def run_brptd_trace(
    *,
    base: BaseScenario,
    attack: str,
    malicious_count: int,
    trial_id: int,
    fold: int,
    block: int,
    proof_mode: str = "contract",
    bin_count: int = 8192,
    sample_real_proofs: bool = False,
    attack_parameters: AttackParameters = DEFAULT_ATTACK_PARAMETERS,
    ppch_config: PPCHConfig | None = None,
    center_mix: float = 0.0,
    cold_first_score: bool = False,
    initial_reference_override: FloatArray | None = None,
) -> BRPTDTrace:
    """执行 BRPTD 并保留供对比实验复用的完整分桶轨迹。"""

    if proof_mode not in PROOF_MODES:
        raise ExperimentError("未知 proof_mode")
    if attack not in ATTACKS:
        raise ExperimentError("仅接受五类主攻击")
    from .initialization import FirstScoreState, initialization_policy

    initialization_policy(center_mix, cold_first_score)
    return _run_brptd_trace_core(
        base=base,
        attack=attack,
        malicious_count=malicious_count,
        trial_id=trial_id,
        fold=fold,
        block=block,
        proof_mode=proof_mode,
        bin_count=bin_count,
        sample_real_proofs=sample_real_proofs,
        attack_parameters=attack_parameters,
        ppch_config=ppch_config,
        center_mix=center_mix,
        public_initialization=center_mix != 0.0 or cold_first_score,
        state_factory=FirstScoreState if cold_first_score else PPCHState,
        initial_reference_override=initial_reference_override,
    )


def _run_brptd_trace_core(
    *,
    base: BaseScenario,
    attack: str,
    malicious_count: int,
    trial_id: int,
    fold: int,
    block: int,
    proof_mode: str = "contract",
    bin_count: int = 8192,
    sample_real_proofs: bool = False,
    attack_parameters: AttackParameters = DEFAULT_ATTACK_PARAMETERS,
    ppch_config: PPCHConfig | None = None,
    reports_override: FloatArray | None = None,
    attack_active_mask: Sequence[bool] | None = None,
    state_factory: Callable[[int, PPCHConfig], PPCHState] | None = None,
    initial_reference_override: FloatArray | None = None,
    center_mix: float = 0.0,
    public_initialization: bool = False,
) -> BRPTDTrace:
    """固定主矩阵与独立长时序研究共用的逐轮数值和证明内核。

    默认路径保留原始攻击生成和状态机。显式覆盖报告只适用于非 Fang 攻击；
    Fang 每个活跃轮仍针对当前桶参考和当前状态优化，停攻轮继续提交诚实报告。
    """

    if proof_mode not in PROOF_MODES:
        raise ExperimentError("未知 proof_mode")
    if attack not in ATTACKS:
        raise ExperimentError("仅接受五类主攻击")
    if fold < 0 or block < 0:
        raise ExperimentError("fold 与 block 必须非负")
    if not isinstance(attack_parameters, AttackParameters):
        raise ExperimentError("attack_parameters 必须是 AttackParameters")
    if ppch_config is None:
        ppch_config = PPCHConfig()
    if not isinstance(ppch_config, PPCHConfig):
        raise ExperimentError("ppch_config 必须是 PPCHConfig")
    active = (True,) * base.round_count if attack_active_mask is None else tuple(attack_active_mask)
    if len(active) != base.round_count or any(not isinstance(value, (bool, np.bool_)) for value in active):
        raise ExperimentError("attack_active_mask 必须与场景轮数一致且只含布尔值")
    if state_factory is None:
        state_factory = PPCHState
    bin_config = ResidualBinConfig.from_standardized_domains(base.standardized_domains, bin_count=bin_count)
    malicious_mask = base.malicious_mask(malicious_count)
    reports_all: FloatArray | None
    if attack == "fang":
        if reports_override is not None:
            raise ExperimentError("Fang 必须逐轮优化，不接受 reports_override")
        reports_all = None
    elif reports_override is not None:
        reports_all = np.array(reports_override, dtype=np.float64, copy=True)
        if (
            reports_all.shape != base.honest_reports.shape
            or np.any(~np.isfinite(reports_all[base.present]))
            or np.any(~np.isnan(reports_all[~base.present]))
        ):
            raise ExperimentError("reports_override 必须保持原形状、有限到达报告和 NaN 缺席语义")
    else:
        reports_all = np.array(
            build_attack_scenario(base, attack, malicious_count, parameters=attack_parameters).reports,
            dtype=np.float64,
            copy=True,
        )
    if reports_all is not None and attack_active_mask is not None:
        inactive = ~np.asarray(active, dtype=np.bool_)
        reports_all[inactive] = base.honest_reports[inactive]
    initial_reports = base.honest_reports[0] if reports_all is None else reports_all[0]
    if initial_reference_override is None:
        from .initialization import mixed_initial_reference

        # 保留默认路径的原始回退语义；显式初始化只使用报告与公开域。
        exact_reference = (
            mixed_initial_reference(initial_reports, base.present[0], base.standardized_domains, center_mix)
            if public_initialization
            else compute_initial_reference(initial_reports, base.present[0], base.truth[0])
        )
    else:
        # 显式公开初值直接覆盖初始化，不能先求取含潜在真值回退的旧初值。
        exact_reference = np.array(initial_reference_override, dtype=np.float64, copy=True)
        lower, upper = np.asarray(base.standardized_domains, dtype=np.float64).T
        if (
            exact_reference.shape != (base.dimension,)
            or np.any(~np.isfinite(exact_reference))
            or np.any(exact_reference < lower)
            or np.any(exact_reference > upper)
        ):
            raise ExperimentError("initial_reference_override 必须维度匹配、有限且位于公开标准化域内")
    initial_reference = np.array(exact_reference, dtype=np.float64, copy=True)
    bucket_reference = np.array(exact_reference, dtype=np.float64, copy=True)
    exact_state = state_factory(base.worker_count, ppch_config)
    bucket_state = state_factory(base.worker_count, ppch_config)
    auditor = _ProofAuditor(
        proof_mode,
        base.dataset,
        attack,
        trial_id if sample_real_proofs else -1,
        trial_id,
        bin_config,
    )
    attacked_reports: list[FloatArray] = []
    exact_estimates: list[FloatArray] = []
    bucket_estimates: list[FloatArray] = []
    bucket_weights: list[FloatArray] = []
    exact_scores_by_round: list[FloatArray] = []
    proxy_scores_by_round: list[FloatArray] = []
    verified_by_round: list[BoolArray] = []
    valid_updates: list[bool] = []
    proof_acceptance_rates: list[float] = []

    for round_index in range(base.round_count):
        present = np.array(base.present[round_index], dtype=np.bool_, copy=True)
        if reports_all is None:
            reports = np.array(base.honest_reports[round_index], dtype=np.float64, copy=True)
            if active[round_index]:
                reports = optimize_fang_round(
                    reports=reports,
                    present=present,
                    truth=base.truth[round_index],
                    malicious_mask=malicious_mask,
                    standardized_domains=base.standardized_domains,
                    evaluator=_RoundFangEvaluator(bucket_reference, bin_config),
                    state=bucket_state,
                    step_size=attack_parameters.fang_step_size,
                    maximum_steps=attack_parameters.fang_maximum_steps,
                    tolerance=attack_parameters.fang_tolerance,
                )
        else:
            reports = np.array(reports_all[round_index], dtype=np.float64, copy=True)
        exact_scores, _exact_proxy, _labels = compute_residual_scores(reports, present, exact_reference, bin_config)
        _bucket_exact, proxy_scores, _labels = compute_residual_scores(reports, present, bucket_reference, bin_config)
        verified = np.zeros(base.worker_count, dtype=np.bool_)
        for worker_index in np.flatnonzero(present):
            verified[worker_index] = auditor.verify(
                report=reports[worker_index],
                reference=bucket_reference,
                worker_id=base.worker_ids[worker_index],
                round_index=round_index,
                is_malicious=bool(malicious_mask[worker_index]),
                present=True,
                round_count=base.round_count,
            )
        exact_decision = exact_state.update(
            tuple(float(value) for value in exact_scores),
            tuple(bool(value) for value in present),
            tuple(bool(value) for value in present),
        )
        bucket_decision = bucket_state.update(
            tuple(float(value) for value in proxy_scores),
            tuple(bool(value) for value in present),
            tuple(bool(value) for value in verified),
        )
        exact_reference = weighted_update(reports, present, exact_decision.final_weights, exact_reference)
        bucket_reference = weighted_update(reports, present, bucket_decision.final_weights, bucket_reference)
        attacked_reports.append(np.array(reports, dtype=np.float64, copy=True))
        exact_estimates.append(np.array(exact_reference, dtype=np.float64, copy=True))
        bucket_estimates.append(np.array(bucket_reference, dtype=np.float64, copy=True))
        bucket_weights.append(np.asarray(bucket_decision.final_weights, dtype=np.float64))
        exact_scores_by_round.append(np.array(exact_scores, dtype=np.float64, copy=True))
        proxy_scores_by_round.append(np.array(proxy_scores, dtype=np.float64, copy=True))
        verified_by_round.append(np.array(verified, dtype=np.bool_, copy=True))
        valid_updates.append(bucket_decision.valid_update)
        proof_acceptance_rates.append(proof_acceptance_rate(verified[present]) if np.any(present) else 0.0)
    if proof_mode == "sampled" and sample_real_proofs:
        if not auditor.sampled_honest_done:
            auditor.failures.append(f"sampled-proof:{base.dataset}:{attack}:honest-first-report-unavailable")
        if not auditor.sampled_malicious_done:
            auditor.failures.append(f"sampled-proof:{base.dataset}:{attack}:malicious-last-report-unavailable")
    return BRPTDTrace(
        reports=np.asarray(attacked_reports, dtype=np.float64),
        initial_reference=initial_reference,
        exact_estimates=np.asarray(exact_estimates, dtype=np.float64),
        bucket_estimates=np.asarray(bucket_estimates, dtype=np.float64),
        bucket_weights=tuple(bucket_weights),
        exact_scores=tuple(exact_scores_by_round),
        proxy_scores=tuple(proxy_scores_by_round),
        verified=tuple(verified_by_round),
        valid_updates=tuple(valid_updates),
        proof_acceptance_rates=tuple(proof_acceptance_rates),
        malicious_mask=np.array(malicious_mask, dtype=np.bool_, copy=True),
        proof_failures=tuple(auditor.failures),
    )


def execute_attack_scenario(
    *,
    base: BaseScenario,
    attack: str,
    malicious_count: int,
    trial_id: int,
    fold: int,
    block: int,
    proof_mode: str = "contract",
    bin_count: int = 8192,
    sample_real_proofs: bool = False,
    attack_parameters: AttackParameters = DEFAULT_ATTACK_PARAMETERS,
    ppch_config: PPCHConfig | None = None,
    center_mix: float = 0.0,
    cold_first_score: bool = False,
    initial_reference_override: FloatArray | None = None,
) -> ExperimentRun:
    """执行一个 15 轮 BRPTD 场景，并输出桶/精确内部对照指标。"""

    trace = run_brptd_trace(
        base=base,
        attack=attack,
        malicious_count=malicious_count,
        trial_id=trial_id,
        fold=fold,
        block=block,
        proof_mode=proof_mode,
        bin_count=bin_count,
        sample_real_proofs=sample_real_proofs,
        attack_parameters=attack_parameters,
        ppch_config=ppch_config,
        center_mix=center_mix,
        cold_first_score=cold_first_score,
        initial_reference_override=initial_reference_override,
    )
    rounds: list[RoundMetrics] = []
    exact_squared = 0.0
    bucket_squared = 0.0
    spearmans: list[float] = []
    shares: list[float] = []
    acceptances: list[float] = []
    valid_updates: list[bool] = []
    uncalculable_spearman = 0
    uncalculable_ratio = 0

    for round_index in range(base.round_count):
        present = base.present[round_index]
        exact_round = standardized_crse(trace.exact_estimates[round_index], base.truth[round_index])
        bucket_round = standardized_crse(trace.bucket_estimates[round_index], base.truth[round_index])
        exact_squared += exact_round * exact_round
        bucket_squared += bucket_round * bucket_round
        rank_indices = np.flatnonzero(present)
        ranking_exact = trace.exact_scores[round_index][rank_indices]
        ranking_proxy = trace.proxy_scores[round_index][rank_indices]
        spearman = worker_spearman(ranking_exact, ranking_proxy)
        if spearman is None:
            uncalculable_spearman += 1
        else:
            spearmans.append(spearman)
        share = malicious_weight_share(trace.bucket_weights[round_index], trace.malicious_mask)
        if share is not None:
            shares.append(share)
        acceptance = trace.proof_acceptance_rates[round_index]
        acceptances.append(acceptance)
        valid_updates.append(trace.valid_updates[round_index])
        ratio = crse_ratio(bucket_round, exact_round)
        if ratio is None:
            uncalculable_ratio += 1
        rounds.append(
            RoundMetrics(
                dataset=base.dataset,
                attack=attack,
                trial_id=trial_id,
                fold=fold,
                block=block,
                round_index=round_index,
                nominal_malicious_ratio=malicious_count / base.worker_count,
                actual_malicious_ratio=float(np.mean(trace.malicious_mask)),
                proof_mode=proof_mode,
                exact_crse=exact_round,
                bucket_crse=bucket_round,
                crse_ratio=ratio,
                exact_worker_ranks=average_ranks(ranking_exact),
                proxy_worker_ranks=average_ranks(ranking_proxy),
                spearman=spearman,
                malicious_weight_share=share,
                proof_acceptance_rate=acceptance,
                valid_update=trace.valid_updates[round_index],
            )
        )
    exact_trial = math.sqrt(exact_squared)
    bucket_trial = math.sqrt(bucket_squared)
    trial_ratio = crse_ratio(bucket_trial, exact_trial)
    if trial_ratio is None:
        uncalculable_ratio += 1
    trial = TrialMetrics(
        dataset=base.dataset,
        attack=attack,
        trial_id=trial_id,
        fold=fold,
        block=block,
        nominal_malicious_ratio=malicious_count / base.worker_count,
        actual_malicious_ratio=float(np.mean(trace.malicious_mask)),
        proof_mode=proof_mode,
        exact_crse=exact_trial,
        bucket_crse=bucket_trial,
        crse_ratio=trial_ratio,
        mean_spearman=float(np.mean(spearmans)) if spearmans else None,
        malicious_weight_share=float(np.mean(shares)) if shares else None,
        proof_acceptance_rate=float(np.mean(acceptances)),
        invalid_round_rate=invalid_round_rate(np.asarray(valid_updates, dtype=np.bool_)),
        uncalculable_spearman_count=uncalculable_spearman,
        uncalculable_ratio_count=uncalculable_ratio,
    )
    return ExperimentRun(tuple(rounds), (trial,), trace.proof_failures)


def _git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parents[3]
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _dependency_versions() -> dict[str, str]:
    names = ("numpy", "pandas", "scipy")
    output: dict[str, str] = {}
    for name in names:
        try:
            output[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            output[name] = "unavailable"
    return output


def _publish_run(
    *,
    output_directory: Path,
    config: ExperimentConfig,
    round_records: Sequence[RoundMetrics],
    trial_records: Sequence[TrialMetrics],
    proof_failures: Sequence[str],
    scenario_manifest: Sequence[Mapping[str, Any]],
) -> ExperimentRun:
    output_directory.mkdir(parents=True, exist_ok=True)
    summary = summarize_trial_metrics(
        trial_records,
        resamples=config.bootstrap_resamples,
        seed=config.bootstrap_seed,
    )
    write_round_metrics(output_directory / "round_metrics.csv", round_records)
    write_trial_metrics(output_directory / "trial_metrics.csv", trial_records)
    write_summary(output_directory / "summary.csv", summary)
    manifest = {
        "code_commit": _git_commit(),
        "config": config.as_manifest_fragment(),
        "dependency_versions": _dependency_versions(),
        "failure_reasons": list(proof_failures),
        "proof_mode": config.proof_mode,
        "scenarios": list(scenario_manifest),
        "source_data_hashes": {
            str(scenario["dataset"]): scenario["source_data_hashes"]
            for scenario in scenario_manifest
            if isinstance(scenario.get("dataset"), str) and isinstance(scenario.get("source_data_hashes"), Mapping)
        },
    }
    write_manifest(output_directory / "manifest.json", manifest)
    return ExperimentRun(tuple(round_records), tuple(trial_records), tuple(proof_failures), output_directory)


DEFAULT_EXPERIMENT_CONFIG = ExperimentConfig()


@dataclass(frozen=True)
class _AttackTrialTask:
    """一个场景内全部攻击的可序列化任务。"""

    scenario: InputScenario
    config: ExperimentConfig
    sample_real_proofs: bool = False


def _execute_attack_trial(task: _AttackTrialTask) -> ExperimentRun:
    rounds: list[RoundMetrics] = []
    trials: list[TrialMetrics] = []
    failures: list[str] = []
    item, config = task.scenario, task.config
    for attack in config.attacks:
        result = execute_attack_scenario(
            base=item.base,
            attack=attack,
            malicious_count=config.malicious_count_for(item.base.dataset),
            trial_id=item.trial_id,
            fold=item.fold,
            block=item.block,
            proof_mode=config.proof_mode,
            bin_count=config.bin_count,
            sample_real_proofs=task.sample_real_proofs,
            attack_parameters=config.attack_parameters,
            ppch_config=config.ppch_config_for(item.base.dataset),
            center_mix=config.bmaq_center_mix if item.base.dataset == "bmaq" else 0.0,
            cold_first_score=config.bmaq_cold_first_score if item.base.dataset == "bmaq" else False,
            initial_reference_override=item.initial_reference,
        )
        rounds.extend(result.round_metrics)
        trials.extend(result.trial_metrics)
        failures.extend(result.proof_failures)
    return ExperimentRun(tuple(rounds), tuple(trials), tuple(failures))


def run_attack_matrix(
    *,
    dataset: str,
    data_path: str | Path,
    output_directory: str | Path,
    config: ExperimentConfig = DEFAULT_EXPERIMENT_CONFIG,
) -> ExperimentRun:
    """由指定本地数据生成一次场景，在所有选定攻击下执行 BRPTD。"""

    inputs = scenarios_from_data(dataset=dataset, data_path=Path(data_path), config=config)
    if not inputs:
        raise ExperimentError("输入未产生任何场景")
    tasks = [_AttackTrialTask(item, config, index == 0) for index, item in enumerate(inputs)]
    scenarios = [
        {
            **item.metadata,
            "malicious_count": config.malicious_count_for(dataset),
            "actual_malicious_ratio": config.malicious_count_for(dataset) / item.base.worker_count,
        }
        for item in inputs
    ]
    rounds: list[RoundMetrics] = []
    trials: list[TrialMetrics] = []
    failures: list[str] = []
    for result in _ordered_parallel_map(_execute_attack_trial, tasks, parallelism=config.parallelism):
        rounds.extend(result.round_metrics)
        trials.extend(result.trial_metrics)
        failures.extend(result.proof_failures)
    expected_trials = len(inputs) * len(config.attacks)
    expected_rounds = sum(item.base.round_count for item in inputs) * len(config.attacks)
    if len(trials) != expected_trials or len(rounds) != expected_rounds:
        raise ExperimentError(
            f"攻击矩阵记录数量错误：trial={len(trials)}/{expected_trials}，round={len(rounds)}/{expected_rounds}"
        )
    return _publish_run(
        output_directory=Path(output_directory),
        config=config,
        round_records=rounds,
        trial_records=trials,
        proof_failures=failures,
        scenario_manifest=scenarios,
    )
