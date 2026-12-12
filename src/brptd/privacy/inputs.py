"""按原项目的时间折与随机流构造配对数据。只保留局部训练摘要以节省内存。"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from brptd.data import (
    DatasetSpec,
    SparsePanel,
    build_clean_truth,
    build_fold_boundaries,
    fit_training_transform,
    load_bmaq,
    restrict_to_active_prefix,
    select_fold_blocks,
    select_training_panel,
)
from brptd.data.ibrl import _build_panel, _parse_line
from brptd.numeric import encode
from brptd.simulation import BaseScenario, build_base_scenario, derive_trial_seeds

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Trial:
    split: str
    trial: int
    fold: int
    block: int
    training_end: int
    indices: tuple[int, ...]
    timestamps: tuple[str, ...]
    time_steps: tuple[int, ...]
    base: BaseScenario
    raw: Array
    center: Array
    scale: Array
    tolerance: int
    drift: int
    signed: Array
    magnitude: Array


def load_panel(root: Path, spec: DatasetSpec) -> tuple[SparsePanel, dict[str, str]]:
    """IBRL 流式解析以免在内存中额外保留两百多万条原始记录。"""
    ibrl = spec.dataset_id == "ibrl"
    files = sorted((root / spec.dataset_id).glob("*.txt" if ibrl else "*.csv"))
    hashes = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        hashes[path.name] = digest.hexdigest()
    if not ibrl:
        return load_bmaq(files), hashes
    if len(files) != 1:
        raise ValueError("IBRL 数据目录应仅含一个原始 TXT")
    with files[0].open(encoding="utf-8", errors="replace") as source:
        panel = _build_panel(row for i, line in enumerate(source, 1) if (row := _parse_line(line, i)) is not None)
    return restrict_to_active_prefix(panel, minimum_active_workers=40), hashes


def blocks(source: SparsePanel, spec: DatasetSpec) -> Iterator[Trial]:
    """先构造早期开发块，随后按既有评估编号和时间折复原 20 个评估块。"""
    ibrl = spec.dataset_id == "ibrl"
    seconds = 300 if ibrl else 3600
    for split, boundaries in (
        ("dev", build_fold_boundaries(source.round_count, outer_starts=(0.13, 0.19, 0.25, 0.31), outer_fraction=0.06)),
        ("eval", build_fold_boundaries(source.round_count)),
    ):
        for boundary in boundaries:
            train = boundary.training_indices
            panel = select_training_panel(source, train, 50) if ibrl else source
            fold = select_fold_blocks(panel, (boundary,))[0]
            tr = fit_training_transform(panel, spec, train)
            history = (panel.values[list(train)] - tr.center) / tr.scale
            valid = panel.present[list(train)].any(axis=1)
            centered = history[valid] - np.nanmedian(history[valid], axis=1, keepdims=True)
            # 对训练期从未到场的身份使用全体训练记录的汇总。
            signed = np.tile(np.nanmedian(centered, axis=(0, 1)), (panel.worker_count, 1))
            magnitude = np.tile(np.nanmedian(np.abs(centered), axis=(0, 1)), (panel.worker_count, 1))
            seen = np.any(panel.present[list(train)], axis=0)
            signed[seen] = np.nanmedian(centered[:, seen], axis=0)
            magnitude[seen] = np.nanmedian(np.abs(centered[:, seen]), axis=0)
            magnitude = np.maximum(magnitude, np.asarray(spec.resolutions) / tr.scale)
            steps = np.asarray(
                [
                    int((b - a).total_seconds() / seconds)
                    for a, b in zip(panel.timestamps[: len(train) - 1], panel.timestamps[1 : len(train)], strict=True)
                ]
            )
            increments = np.abs(np.diff(history[:, :, 0], axis=0)[steps == 1])
            drift = max(1, encode(float(np.nanquantile(increments, 0.95))))
            for block in fold.blocks:
                trial = (202600 if split == "eval" else 202500) + fold.fold_id * 5 + block.block_id
                clip = panel.take_rounds(block.indices)
                base = build_base_scenario(
                    dataset=panel.dataset_id,
                    worker_ids=panel.worker_ids,
                    truth=build_clean_truth(clip, tr),
                    present=clip.present,
                    standardized_domains=tr.standardized_domains,
                    sigma_h=tr.sigma_h,
                    seeds=derive_trial_seeds(panel.dataset_id, fold.fold_id, block.block_id, trial),
                )
                yield Trial(
                    split,
                    trial,
                    fold.fold_id,
                    block.block_id,
                    train[-1],
                    block.indices,
                    tuple(t.isoformat() for t in clip.timestamps),
                    tuple(int((t - clip.timestamps[0]).total_seconds() / seconds) for t in clip.timestamps),
                    base,
                    (clip.values - tr.center) / tr.scale,
                    tr.center,
                    tr.scale,
                    math.floor(spec.resolutions[0] / tr.scale[0] * 1_000_000),
                    drift,
                    signed,
                    magnitude,
                )
