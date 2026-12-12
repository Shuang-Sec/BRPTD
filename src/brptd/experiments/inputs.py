"""显式本地输入、训练上下文与攻击前场景的共同构造入口。"""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from brptd.baselines import BaselineContext
from brptd.data import (
    BMAQ_SPEC,
    IBRL_SPEC,
    DataContractError,
    SparsePanel,
    TrainingTransform,
    build_clean_truth,
    build_fold_boundaries,
    fit_training_transform,
    load_bmaq,
    load_ibrl,
    restrict_to_active_prefix,
    select_fold_blocks,
    select_training_panel,
)
from brptd.data.stock import StockScenario, prepare_stock_data
from brptd.simulation import BaseScenario, build_base_scenario, derive_trial_seeds, stable_seed

if TYPE_CHECKING:
    from .runner import ExperimentConfig


@dataclass(frozen=True)
class InputScenario:
    """同一位置的算法输入和只读训练上下文；不保存任何攻击后报告。"""

    base: BaseScenario
    fold: int
    block: int
    trial_id: int
    metadata: Mapping[str, Any]
    baseline_context: BaselineContext
    initial_reference: npt.NDArray[np.float64] | None = None


def build_baseline_context(
    panel: SparsePanel,
    transform: TrainingTransform,
    *,
    training_indices: Sequence[int],
    evaluation_indices: Sequence[int],
    fold: int,
) -> BaselineContext:
    """仅训练观测进入拟合，历史观测严格早于本次评估开始。"""
    training, evaluation = tuple(training_indices), tuple(evaluation_indices)
    if not training or not evaluation or max(training) >= min(evaluation):
        raise DataContractError("训练与评估索引必须非空且严格按时间分离")
    if tuple(sorted(set(training))) != training or tuple(sorted(set(evaluation))) != evaluation:
        raise DataContractError("训练与评估索引必须严格递增")
    if min(training) < 0 or max(evaluation) >= panel.round_count:
        raise DataContractError("训练与评估索引越界")
    if panel.worker_ids != transform.selected_worker_ids:
        raise DataContractError("上下文 Worker 必须与训练面板相同")
    reports = (panel.values[list(training)] - transform.center) / transform.scale
    mask = panel.present[list(training)]
    centers = np.empty((len(training), panel.dimension), dtype=np.float64)
    previous = np.zeros(panel.dimension)
    for index, (values, arrived) in enumerate(zip(reports, mask, strict=True)):
        if np.any(arrived):
            previous = np.median(values[arrived], axis=0)
        centers[index] = previous
    seed = stable_seed("brptd/baseline-extension/public-training", panel.dataset_id, fold)
    rng = np.random.default_rng(stable_seed("brptd/baseline-extension/constraint-probe", panel.dataset_id, fold))
    synthetic = centers[:, None, :] + rng.normal(0.0, transform.sigma_h, size=reports.shape)
    lower, upper = np.asarray(transform.standardized_domains).T
    synthetic = np.clip(synthetic, lower, upper)
    synthetic[~mask] = np.nan
    start = evaluation[0]
    earliest = panel.timestamps[start] - timedelta(days=7)
    history_start = max(0, bisect_left(panel.timestamps, earliest) - 1)
    history = tuple(range(history_start, start))
    return BaselineContext(
        dataset=panel.dataset_id,
        features=panel.features,
        worker_ids=panel.worker_ids,
        timestamps=tuple(panel.timestamps[index] for index in evaluation),
        training_timestamps=tuple(panel.timestamps[index] for index in training),
        training_reports=reports,
        training_present=mask,
        training_synthetic_reports=synthetic,
        raw_center=transform.center,
        raw_scale=transform.scale,
        standardized_domains=transform.standardized_domains,
        seed=seed,
        history_timestamps=tuple(panel.timestamps[index] for index in history),
        history_reports=(panel.values[list(history)] - transform.center) / transform.scale,
        history_present=panel.present[list(history)],
        parameters={"fold": fold, "sampling_seconds": 300 if panel.dataset_id == "ibrl" else 3600},
    )


def _load_panel(dataset: str, data_path: Path) -> tuple[SparsePanel, tuple[Path, ...]]:
    """直接读取指定文件或目录，不搜索仓库默认位置。"""
    if dataset == "ibrl":
        paths = (data_path,) if data_path.is_file() else tuple(sorted(data_path.glob("*.txt")))
        if len(paths) != 1:
            raise DataContractError("IBRL data_path 必须指向单个 TXT 文件或恰含一个 TXT 的目录")
        return load_ibrl(paths[0]), paths
    if dataset == "bmaq":
        paths = tuple(sorted(data_path.rglob("*.csv"))) if data_path.is_dir() else (data_path,)
        if not paths:
            raise DataContractError("BMAQ data_path 必须指向站点 CSV 目录")
        return load_bmaq(paths), paths
    raise DataContractError(f"不支持的面板数据集：{dataset}")


def _source_data_hashes(paths: Sequence[Path], root: Path) -> dict[str, str]:
    result = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        name = path.relative_to(root).as_posix() if root.is_dir() else path.name
        result[name] = digest.hexdigest()
    return result


def _physical_interval(panel: SparsePanel, indices: Sequence[int]) -> dict[str, Any]:
    chosen = tuple(indices)
    return {
        "round_count": len(chosen),
        "time_start": panel.timestamps[chosen[0]].isoformat() if chosen else None,
        "time_end": panel.timestamps[chosen[-1]].isoformat() if chosen else None,
    }


def _transform_manifest(transform: TrainingTransform) -> dict[str, Any]:
    return {
        "center": transform.center.tolist(),
        "mad": transform.mad.tolist(),
        "scale": transform.scale.tolist(),
        "sigma_h": transform.sigma_h.tolist(),
        "sigma_m": transform.sigma_m.tolist(),
        "selected_worker_ids": list(transform.selected_worker_ids),
        "standardized_domains": [list(domain) for domain in transform.standardized_domains],
        "training_indices": list(transform.training_indices),
    }


def _with_group_count(context: BaselineContext, config: ExperimentConfig) -> BaselineContext:
    groups = dict(config.tgtd_group_counts)
    return replace(context, parameters={**context.parameters, "tgtd_group_count": groups.get(context.dataset, 5)})


def _stock_context(stock: StockScenario) -> BaselineContext:
    """复用前五个采集日校准报告，不读取 NASDAQ 或评估期报告。"""
    panel, transform = stock.training_panel, stock.training_transform
    reports = (panel.values - transform.center) / transform.scale
    return BaselineContext(
        dataset="stock",
        features=panel.features,
        worker_ids=panel.worker_ids,
        timestamps=tuple(datetime.fromisoformat(value) for value in stock.metadata["evaluation_dates"]),
        training_timestamps=panel.timestamps,
        training_reports=reports,
        training_present=panel.present,
        training_synthetic_reports=reports,
        raw_center=transform.center,
        raw_scale=transform.scale,
        standardized_domains=stock.base.standardized_domains,
        seed=stable_seed("brptd/baseline-extension/public-training", "stock", stock.ticker),
        parameters={
            "tgtd_group_count": 5,
            "tgtd_decay": 0.8,
            "training_probe_policy": "observed_calibration_copy_no_synthetic_probe",
            "calibration_policy": "first_five_collection_dates",
            "ticker": stock.ticker,
        },
    )


def scenarios_from_data(
    *,
    dataset: str,
    data_path: Path,
    config: ExperimentConfig,
    rounds: int | None = None,
    excluded: frozenset[int] = frozenset(),
) -> tuple[InputScenario, ...]:
    """为单个显式数据源创建场景和训练上下文，每次只读取源数据一次。

    IBRL 和 BMAQ 默认使用配置块长；rounds 可延长锚点后连续观测而不改变
    原始锚点选择。Stock 默认保留全部十六个评估日，rounds 可显式截取前缀。
    """
    if rounds is not None and (isinstance(rounds, bool) or not isinstance(rounds, int) or rounds <= 0):
        raise DataContractError("rounds 必须为正整数")
    if excluded and (dataset == "stock" or rounds not in (None, config.block_length)):
        raise DataContractError("按评价时刻排除仅适用于等长传感器块")
    path = Path(data_path)
    if not path.exists():
        raise DataContractError(f"data_path 不存在：{path}")
    if dataset == "stock":
        prepared = prepare_stock_data(
            path / "clean_stock.zip",
            path / "nasdaq_truth.zip",
            worker_count=config.stock_worker_count,
            split_size=config.stock_split_size,
        )
        items = []
        for stock in prepared.scenarios[config.stock_split]:
            base = stock.base
            context = _with_group_count(_stock_context(stock), config)
            if rounds is not None:
                if rounds > base.round_count:
                    raise DataContractError("Stock rounds 超出可用评估采集日")
                base = replace(
                    base,
                    truth=base.truth[:rounds],
                    present=base.present[:rounds],
                    honest_reports=base.honest_reports[:rounds],
                    honest_epsilon=base.honest_epsilon[:rounds],
                )
                context = replace(context, timestamps=context.timestamps[:rounds])
            metadata = {
                **stock.metadata,
                "source_data_hashes": stock.metadata["source_hashes"],
                "effective_protocol": config.ppch_config_for(dataset).as_manifest_fragment(),
                "round_count": base.round_count,
            }
            if base.round_count != stock.base.round_count:
                # 显式前缀的日期和汇总均描述实际执行区，完整源日期另行保留。
                metadata["source_dates"] = stock.metadata["dates"]
                metadata["source_evaluation_dates"] = stock.metadata["evaluation_dates"]
                metadata["evaluation_dates"] = stock.metadata["evaluation_dates"][: base.round_count]
                metadata["dates"] = stock.metadata["calibration_dates"] + metadata["evaluation_dates"]
                fractions = np.mean(base.present, axis=1)
                metadata["coverage"] = {
                    "calibration": stock.metadata["coverage"]["calibration"],
                    "evaluation": {
                        "present_count": int(np.count_nonzero(base.present)),
                        "possible_count": int(base.present.size),
                        "mean": float(np.mean(base.present)),
                        "minimum": float(np.min(fractions)),
                        "per_date": fractions.tolist(),
                        "per_source": np.mean(base.present, axis=0).tolist(),
                    },
                }
                for name in ("clipping", "reference_outside_domain"):
                    counts = stock.metadata[name]["per_date"][: 5 + base.round_count]
                    metadata[name] = {
                        "calibration_count": sum(counts[:5]),
                        "evaluation_count": sum(counts[5:]),
                        "total_count": sum(counts),
                        "per_date": counts,
                    }
            items.append(
                InputScenario(
                    base, 0, int(stock.metadata["block"]), stock.trial_id, metadata, context, stock.initial_reference
                )
            )
        return tuple(items)
    source, paths = _load_panel(dataset, path)
    hashes = _source_data_hashes(paths, path)
    worker_count = config.ibrl_worker_count if dataset == "ibrl" else config.bmaq_worker_count
    minimum_active = math.ceil(config.minimum_coverage * worker_count)
    raw = restrict_to_active_prefix(source, minimum_active_workers=minimum_active) if dataset == "ibrl" else source
    schedule = {
        "policy": "raw-arrival-active-prefix" if dataset == "ibrl" else "untrimmed",
        "source_round_count": source.round_count,
        "retained_round_count": raw.round_count,
        "minimum_active_workers": minimum_active,
        "retained_time": _physical_interval(raw, range(raw.round_count)),
        "source_time": _physical_interval(source, range(source.round_count)),
    }
    boundaries = build_fold_boundaries(
        raw.round_count,
        outer_starts=config.outer_starts,
        outer_fraction=config.outer_fraction,
        embargo_rounds=config.embargo_rounds,
    )
    spec = IBRL_SPEC if dataset == "ibrl" else BMAQ_SPEC
    items = []
    for boundary in boundaries:
        # BMAQ 完整站点面板保留原站序，避免身份随机流随覆盖率排序改变。
        panel = (
            raw
            if dataset == "bmaq" and worker_count == raw.worker_count
            else select_training_panel(raw, boundary.training_indices, worker_count)
        )
        fold = select_fold_blocks(
            panel,
            (boundary,),
            block_length=config.block_length,
            blocks_per_fold=config.blocks_per_fold,
            minimum_coverage=config.minimum_coverage,
            excluded=excluded,
        )[0]
        transform = fit_training_transform(panel, spec, boundary.training_indices)
        for block in fold.blocks:
            indices = tuple(range(block.indices[0], block.indices[0] + (rounds or config.block_length)))
            if not set(indices).issubset(boundary.outer_indices):
                raise DataContractError("请求轮数超出当前时间折评估区")
            block_panel = panel.take_rounds(indices)
            trial_id = config.trial_ids[len(items)]
            base = build_base_scenario(
                dataset=dataset,
                worker_ids=panel.worker_ids,
                truth=build_clean_truth(block_panel, transform),
                present=block_panel.present,
                standardized_domains=transform.standardized_domains,
                sigma_h=transform.sigma_h,
                seeds=derive_trial_seeds(dataset, boundary.fold_id, block.block_id, trial_id),
            )
            context = _with_group_count(
                build_baseline_context(
                    panel,
                    transform,
                    training_indices=boundary.training_indices,
                    evaluation_indices=indices,
                    fold=boundary.fold_id,
                ),
                config,
            )
            metadata = {
                **base.as_manifest_fragment(),
                "fold": boundary.fold_id,
                "block": block.block_id,
                "trial_id": trial_id,
                "source_data_hashes": hashes,
                "attack_report_seeds": {attack: base.attack_seed(attack) for attack in config.attacks},
                "effective_protocol": config.ppch_config_for(dataset).as_manifest_fragment(),
                "training_transform": _transform_manifest(transform),
                "availability_schedule": schedule,
                "physical_time": {
                    "block": _physical_interval(panel, indices),
                    "training": _physical_interval(panel, boundary.training_indices),
                    "embargo": _physical_interval(panel, boundary.embargo_indices),
                    "outer": _physical_interval(panel, boundary.outer_indices),
                },
                "timestamps": [stamp.isoformat() for stamp in block_panel.timestamps],
                "observation_indices": list(indices),
            }
            if excluded:
                metadata["excluded_indices"] = sorted(excluded)
            items.append(InputScenario(base, boundary.fold_id, block.block_id, trial_id, metadata, context))
    if len(items) != len(config.trial_ids):
        raise DataContractError("构造的时间块数量与 trial_ids 不符")
    return tuple(items)
