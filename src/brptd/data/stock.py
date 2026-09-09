"""从本地 Stock ZIP 构造真实报告场景及可复查的数据审计。

前五个采集日仅用于选源、公开域与稳健尺度校准，后十六个采集日保留
真实报告和缺席。NASDAQ 参考价格始终独立保存，不参与诚实报告生成。
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from brptd.simulation.scenario import BaseScenario, TrialSeeds, derive_trial_seeds

from .models import DataContractError, DatasetSpec, FloatArray, SparsePanel
from .preprocess import TrainingTransform, fit_training_transform

STOCK_DATES = tuple(
    f"2011-07-{day:02d}" for day in (1, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29)
)
CALIBRATION_DATES = STOCK_DATES[:5]
EVALUATION_DATES = STOCK_DATES[5:]
EXCLUDED_SOURCES = ("nasdaq-com", "optimum", "screamingmedia", "scroli", "simple-stock-quotes")
SPLIT_NAMESPACE = "brptd/stock/split/20260907/"
_NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_PRICE = re.compile(rf"(?:(?:\$|usd)\s*)?(?P<price>{_NUMBER})(?:\s*usd)?", re.IGNORECASE)
_STOCKPICKR = re.compile(rf"\$\s*(?P<price>{_NUMBER})\s+{_NUMBER}\s*\|\s*{_NUMBER}\s*%")
_NONFINITE = re.compile(r"[+-]?(?:nan|inf(?:inity)?)", re.IGNORECASE)


@dataclass(frozen=True)
class StockScenario:
    """一只股票的真实报告基础场景、冻结初值和校准审计。"""

    base: BaseScenario
    ticker: str
    split: str
    trial_id: int
    initial_reference: FloatArray
    metadata: dict[str, Any]
    training_panel: SparsePanel
    training_transform: TrainingTransform

    def __post_init__(self) -> None:
        initial = np.array(self.initial_reference, dtype=np.float64, copy=True)
        if initial.shape != (self.base.dimension,) or not np.all(np.isfinite(initial)):
            raise DataContractError("initial_reference 必须是与场景同维的有限向量")
        if self.base.dataset != "stock" or not self.ticker or self.split not in {"dev", "test"}:
            raise DataContractError("StockScenario 的 dataset、ticker 或 split 非法")
        initial.setflags(write=False)
        object.__setattr__(self, "initial_reference", initial)


@dataclass(frozen=True)
class StockPreparedData:
    """冻结开发与测试股票场景及完整的输入审计。"""

    scenarios: dict[str, tuple[StockScenario, ...]]
    audit: dict[str, Any]


@dataclass(frozen=True)
class _StockArchives:
    """归一化后的 ZIP 内容，报价数组只保留参考并集中的股票。"""

    dates: tuple[str, ...]
    source_ids: tuple[str, ...]
    raw_tickers: tuple[str, ...]
    reference_tickers: tuple[str, ...]
    complete_reference_tickers: tuple[str, ...]
    reports: FloatArray
    reference: FloatArray
    audit: dict[str, Any]


def _parse_price(text: str, source: str) -> tuple[float | None, str | None, bool]:
    """将单字段解析为报价、失败原因及来源专属复合格式标志。"""

    cleaned = text.strip()
    if cleaned.casefold() in {"", "n/a", "null"}:
        return None, "missing", False
    compound = _STOCKPICKR.fullmatch(cleaned) if source == "stockpickr" else None
    matched = compound or _PRICE.fullmatch(cleaned)
    if matched is None:
        reason = "nonfinite" if _NONFINITE.fullmatch(cleaned) else "malformed"
        return None, reason, False
    value = float(matched.group("price").replace(",", ""))
    if not np.isfinite(value):
        return None, "nonfinite", compound is not None
    if value <= 0:
        return None, "nonpositive", compound is not None
    return value, None, compound is not None


def parse_price(text: str, source: str) -> float | None:
    """只接受完整价格字段；Stockpickr 允许明确的报价加涨跌幅格式。

    缺失、非正、非有限或其他格式一律返回 None，调用方据此保留 NaN。
    该规则不会从任意含数字的脏字符串中提取首个数字。
    """

    return _parse_price(text, source)[0]


def _fingerprint(path: Path) -> dict[str, Any]:
    """流式计算文件字节数与 SHA256，避免将原始 ZIP 全量复制到内存。"""

    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return {"byte_size": size, "sha256": digest.hexdigest()}


def _archive_rows(path: Path, kind: str) -> Iterator[tuple[int, str, int, list[str]]]:
    """按采集日流式读取固定槽位，报告重复文件与结构损坏的准确位置。"""

    clean = kind == "reports"
    expression = re.compile(
        r"clean_stock/stock-(\d{4}-\d{2}-\d{2})\.txt"
        if clean
        else r"nasdaq_truth/stock-(\d{4}-\d{2}-\d{2})-nasdaq-com\.txt"
    )
    expected_slots = 19 if clean else 18
    try:
        with zipfile.ZipFile(path) as archive:
            members: dict[str, zipfile.ZipInfo] = {}
            for member in archive.infolist():
                if member.is_dir():
                    continue
                matched = expression.fullmatch(member.filename)
                if matched is None:
                    raise DataContractError(f"{path.name} 含未约定文件：{member.filename}")
                date = matched.group(1)
                if date in members:
                    raise DataContractError(f"{path.name} 含重复日期文件：{date}")
                members[date] = member
            if set(members) != set(STOCK_DATES):
                missing = sorted(set(STOCK_DATES) - set(members))
                extra = sorted(set(members) - set(STOCK_DATES))
                raise DataContractError(f"{path.name} 日期不完整：缺少 {missing}，额外 {extra}")
            for day_index, date in enumerate(STOCK_DATES):
                member = members[date]
                # 原包含非 UTF-8 的币种字节；逐字节可逆解码避免破坏整个采集日。
                # 非美元币种仍由价格全串语法拒绝，不能删除币种后伪装成美元报价。
                with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="latin-1", newline="") as handle:
                    for line_number, line in enumerate(handle, start=1):
                        # 仅去换行，不能 strip 整行，否则最后的空 tab 槽会丢失。
                        fields = line.rstrip("\r\n").split("\t")
                        if len(fields) != expected_slots:
                            raise DataContractError(
                                f"字段槽数必须为 {expected_slots}，实际 {len(fields)}：{member.filename}:{line_number}"
                            )
                        yield day_index, member.filename, line_number, fields
    except (zipfile.BadZipFile, UnicodeError) as error:
        raise DataContractError(f"无法完整读取 {path.name}：{error}") from error


def _read_stock_archives(clean_path: Path, truth_path: Path) -> _StockArchives:
    """解析实际内容并审计；规模验证由正式 prepare 入口负责。"""

    reference_rows: defaultdict[str, FloatArray] = defaultdict(lambda: np.full(21, np.nan, dtype=np.float64))
    reference_failures: Counter[str] = Counter()
    report_failures: Counter[str] = Counter()
    failures_by_source: defaultdict[str, Counter[str]] = defaultdict(Counter)
    seen_reference: set[tuple[int, str]] = set()
    reference_count = 0
    for day, member, line_number, fields in _archive_rows(truth_path, "reference"):
        ticker = fields[0].strip().lower()
        if not ticker:
            raise DataContractError(f"reference ticker 为空：{member}:{line_number}")
        if (day, ticker) in seen_reference:
            raise DataContractError(f"重复 reference：{STOCK_DATES[day]} {ticker}，{member}:{line_number}")
        seen_reference.add((day, ticker))
        value, reason, _ = _parse_price(fields[2], "nasdaq-com")
        if reason is not None:
            reference_failures[reason] += 1
        reference_rows[ticker][day] = np.nan if value is None else value
        reference_count += 1
    if not reference_rows:
        raise DataContractError("NASDAQ 参考包没有任何股票记录")

    tickers = tuple(sorted(reference_rows))
    reference = np.stack([reference_rows[ticker] for ticker in tickers], axis=1)
    complete = tuple(ticker for index, ticker in enumerate(tickers) if np.all(np.isfinite(reference[:, index])))
    complete_set = set(complete)
    report_rows: dict[tuple[str, str], FloatArray] = {}
    raw_tickers: set[str] = set()
    raw_sources: set[str] = set()
    seen_reports: set[tuple[str, str]] = set()
    current_day = -1
    report_count, compound_count, complete_compound_count = 0, 0, 0
    for day, member, line_number, fields in _archive_rows(clean_path, "reports"):
        if day != current_day:
            seen_reports.clear()
            current_day = day
        source, ticker = fields[0].strip().lower(), fields[1].strip().lower()
        if not source or not ticker:
            raise DataContractError(f"source 或 ticker 为空：{member}:{line_number}")
        key = source, ticker
        if key in seen_reports:
            raise DataContractError(f"重复报告：{STOCK_DATES[day]} {source} {ticker}，{member}:{line_number}")
        seen_reports.add(key)
        raw_sources.add(source)
        raw_tickers.add(ticker)
        value, reason, compound = _parse_price(fields[3], source)
        if reason is not None:
            report_failures[reason] += 1
            failures_by_source[source][reason] += 1
        compound_count += int(compound)
        complete_compound_count += int(compound and ticker in complete_set)
        report_count += 1
        if ticker in reference_rows:
            if key not in report_rows:
                report_rows[key] = np.full(21, np.nan, dtype=np.float64)
            report_rows[key][day] = np.nan if value is None else value

    sources = tuple(sorted(raw_sources))
    source_index = {source: index for index, source in enumerate(sources)}
    ticker_index = {ticker: index for index, ticker in enumerate(tickers)}
    reports = np.full((21, len(sources), len(tickers)), np.nan, dtype=np.float64)
    for (source, ticker), values in report_rows.items():
        reports[:, source_index[source], ticker_index[ticker]] = values
    fingerprints = {"clean_stock.zip": _fingerprint(clean_path), "nasdaq_truth.zip": _fingerprint(truth_path)}
    audit: dict[str, Any] = {
        "archive_fingerprints": fingerprints,
        "source_hashes": {name: record["sha256"] for name, record in fingerprints.items()},
        "dates": list(STOCK_DATES),
        "date_semantics": "collection_day",
        "text_decoding": "latin-1_byte_preserving",
        "raw_source_count": len(sources),
        "raw_sources": list(sources),
        "raw_ticker_count": len(raw_tickers),
        "raw_date_count": len(STOCK_DATES),
        "report_row_count": report_count,
        "reference_row_count": reference_count,
        "duplicate_report_count": 0,
        "duplicate_reference_count": 0,
        "parse_failures": {"reports": dict(report_failures), "reference": dict(reference_failures)},
        "report_parse_failures_by_source": {
            source: dict(reasons) for source, reasons in sorted(failures_by_source.items())
        },
        "stockpickr_compound_count": compound_count,
        "stockpickr_compound_complete_reference_count": complete_compound_count,
        "reference_ticker_count": len(tickers),
        "reference_tickers": list(tickers),
        "complete_reference_tickers": list(complete),
        "incomplete_reference_tickers": sorted(set(tickers) - set(complete)),
    }
    return _StockArchives(
        STOCK_DATES, sources, tuple(sorted(raw_tickers)), tickers, complete, reports, reference, audit
    )


def split_stock_tickers(tickers: Sequence[str], *, split_size: int = 20) -> dict[str, tuple[str, ...]]:
    """按固定命名空间的 ticker 哈希选取互斥开发与测试集合。"""

    names = tuple(ticker.strip().lower() for ticker in tickers)
    if not names or not all(names) or len(set(names)) != len(names):
        raise DataContractError("ticker 必须非空且不可重复")
    if isinstance(split_size, bool) or not isinstance(split_size, int) or split_size < 1 or len(names) < 2 * split_size:
        raise DataContractError("ticker 数量不足以构造指定 split_size 的两个 split")
    ordered = sorted(names, key=lambda ticker: (hashlib.sha256((SPLIT_NAMESPACE + ticker).encode()).digest(), ticker))
    return {"dev": tuple(ordered[:split_size]), "test": tuple(ordered[split_size : 2 * split_size])}


def select_stock_sources(
    loaded: _StockArchives, development_tickers: Sequence[str], *, worker_count: int = 50
) -> tuple[str, ...]:
    """仅按开发股前五个采集日的有效率排序，并用来源标识打破并列。"""

    if not development_tickers or len(set(development_tickers)) != len(development_tickers):
        raise DataContractError("开发 ticker 必须非空且不可重复")
    try:
        ticker_indices = [loaded.reference_tickers.index(ticker) for ticker in development_tickers]
    except ValueError as error:
        raise DataContractError("开发 ticker 不在参考集合中") from error
    candidate_indices = [index for index, source in enumerate(loaded.source_ids) if source not in EXCLUDED_SOURCES]
    if (
        isinstance(worker_count, bool)
        or not isinstance(worker_count, int)
        or not 0 < worker_count <= len(candidate_indices)
    ):
        raise DataContractError("可用来源不足以构造指定 worker_count 的固定面板")
    coverage = np.isfinite(loaded.reports[:5, :, ticker_indices]).mean(axis=(0, 2))
    ordered = sorted(candidate_indices, key=lambda index: (-float(coverage[index]), loaded.source_ids[index]))
    return tuple(loaded.source_ids[index] for index in ordered[:worker_count])


def build_observed_base_scenario(
    *,
    worker_ids: Sequence[str],
    truth: npt.ArrayLike,
    reports: npt.ArrayLike,
    standardized_domains: Sequence[Sequence[float]],
    sigma_h: npt.ArrayLike,
    seeds: TrialSeeds,
) -> BaseScenario:
    """直接构造真实报告场景，独立验证缺席、公共域和观测残差关系。"""

    names = tuple(worker_ids)
    reference = np.asarray(truth, dtype=np.float64)
    observed = np.asarray(reports, dtype=np.float64)
    if reference.ndim != 2 or not reference.size:
        raise DataContractError("truth 必须为非空二维数组")
    if observed.shape != (reference.shape[0], len(names), reference.shape[1]):
        raise DataContractError("reports、truth 与 worker_ids 形状不匹配")
    if np.any(np.isinf(observed)):
        raise DataContractError("真实报告必须有限或为缺席 NaN")
    present = np.all(np.isfinite(observed), axis=2)
    if np.any(~np.isnan(observed[~present])):
        raise DataContractError("缺席报告必须逐维为 NaN")
    domains = tuple(tuple(float(value) for value in domain) for domain in standardized_domains)
    if len(domains) != reference.shape[1] or any(len(domain) != 2 for domain in domains):
        raise DataContractError("标准化域维度不匹配")
    normalized_domains = tuple((domain[0], domain[1]) for domain in domains)
    for dimension, (lower, upper) in enumerate(normalized_domains):
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise DataContractError("标准化域必须为有限递增区间")
        values = observed[:, :, dimension][present]
        if np.any(values < lower) or np.any(values > upper):
            raise DataContractError("真实报告超出标准化公共域，必须先显式裁剪并记录数量")
    epsilon = observed - reference[:, None, :]
    sigma = np.asarray(sigma_h, dtype=np.float64)
    permutation = tuple(int(index) for index in np.random.default_rng(seeds.identity_seed).permutation(len(names)))
    base = BaseScenario(
        dataset="stock",
        worker_ids=names,
        truth=reference,
        present=present,
        standardized_domains=normalized_domains,
        sigma_h=sigma,
        sigma_m=2.0 * sigma,
        identity_permutation=permutation,
        honest_epsilon=epsilon,
        honest_reports=observed,
        seeds=seeds,
    )
    if not np.array_equal(base.honest_epsilon, base.honest_reports - base.truth[:, None, :], equal_nan=True):
        raise DataContractError("真实场景 honest_epsilon 必须等于 reports - truth")
    return base


def _coverage(values: FloatArray) -> dict[str, Any]:
    """以固定来源数和完整采集日为分母统计覆盖，不剔除稀疏轮次。"""

    present = np.isfinite(values)
    per_date = np.mean(present, axis=1)
    return {
        "present_count": int(np.count_nonzero(present)),
        "possible_count": int(present.size),
        "mean": float(np.mean(present)),
        "minimum": float(np.min(per_date)),
        "per_date": per_date.tolist(),
        "per_source": np.mean(present, axis=0).tolist(),
    }


def _split_count(mask: npt.NDArray[np.bool_]) -> dict[str, Any]:
    """同时保存校准期、评估期及逐采集日计数。"""

    counts = mask.sum(axis=tuple(range(1, mask.ndim))) if mask.ndim > 1 else mask.astype(np.int64)
    return {
        "calibration_count": int(np.count_nonzero(mask[:5])),
        "evaluation_count": int(np.count_nonzero(mask[5:])),
        "total_count": int(np.count_nonzero(mask)),
        "per_date": counts.tolist(),
    }


def build_stock_scenario(
    *,
    ticker: str,
    split: str,
    trial_id: int,
    index: int,
    dates: Sequence[str],
    worker_ids: Sequence[str],
    reports: npt.ArrayLike,
    reference: npt.ArrayLike,
    source_hashes: Mapping[str, str],
) -> StockScenario:
    """以每股前五日校准构造后十六日场景，参考价格只使用同尺度映射。

    reports 的形状为采集日乘来源，reference 为一维采集日数组。诚实报告
    直接来自实测报价，不额外采样诚实噪声；sigma_m 仅用于后续恶意噪声。
    """

    if tuple(dates) != STOCK_DATES:
        raise DataContractError("Stock 日期必须为约定的 21 个采集日")
    if split not in {"dev", "test"}:
        raise DataContractError("split 必须为 dev 或 test")
    names = tuple(worker_ids)
    raw_reports = np.asarray(reports, dtype=np.float64)
    raw_reference = np.asarray(reference, dtype=np.float64)
    if not names or len(set(names)) != len(names) or raw_reports.shape != (21, len(names)):
        raise DataContractError("reports 与 worker_ids 形状不匹配或来源重复")
    if raw_reference.shape != (21,) or not np.all(np.isfinite(raw_reference)) or np.any(raw_reference <= 0):
        raise DataContractError("reference 必须含 21 个正有限参考价格")
    if np.any(np.isinf(raw_reports)) or np.any(raw_reports[np.isfinite(raw_reports)] <= 0):
        raise DataContractError("reports 必须是正有限报价或缺席 NaN")
    calibration = raw_reports[:5]
    invalid_days = np.flatnonzero(~np.any(np.isfinite(calibration), axis=1))
    if invalid_days.size:
        missing = [STOCK_DATES[int(day)] for day in invalid_days]
        raise DataContractError(f"{ticker} 校准期采集日不存在有效报告：{missing}")
    calibration_medians = np.nanmedian(calibration, axis=1)
    upper = float(2.0 * np.max(calibration_medians))
    spec = DatasetSpec("stock", ("last_price",), ((0.0, upper),), (0.01,))
    clipped = np.clip(raw_reports, 0.0, upper)
    present = np.isfinite(clipped)
    panel = SparsePanel(
        "stock",
        tuple(datetime.fromisoformat(date) for date in dates),
        names,
        spec.features,
        clipped[:, :, None],
        present,
    )
    transform = fit_training_transform(panel, spec, tuple(range(5)))
    standardized_reports = (clipped[:, :, None] - transform.center) / transform.scale
    standardized_reference = transform.standardize(raw_reference[:, None])
    initial = transform.standardize(np.array([np.nanmedian(clipped[4])], dtype=np.float64))
    seeds = derive_trial_seeds("stock", 0, index, trial_id)
    base = build_observed_base_scenario(
        worker_ids=names,
        truth=standardized_reference[5:],
        reports=standardized_reports[5:],
        standardized_domains=transform.standardized_domains,
        sigma_h=transform.sigma_h,
        seeds=seeds,
    )
    clipping_mask = np.isfinite(raw_reports) & ((raw_reports < 0.0) | (raw_reports > upper))
    reference_outside = (raw_reference < 0.0) | (raw_reference > upper)
    metadata: dict[str, Any] = {
        **base.as_manifest_fragment(),
        "ticker": ticker,
        "split": split,
        "trial_id": trial_id,
        "fold": 0,
        "block": index,
        "dates": list(dates),
        "date_semantics": "collection_day",
        "calibration_dates": list(CALIBRATION_DATES),
        "evaluation_dates": list(EVALUATION_DATES),
        "source_hashes": dict(source_hashes),
        "raw_domain": [0.0, upper],
        "calibration_daily_report_medians": calibration_medians.tolist(),
        "training_transform": {
            "center": transform.center.tolist(),
            "mad": transform.mad.tolist(),
            "scale": transform.scale.tolist(),
            "sigma_h": transform.sigma_h.tolist(),
            "sigma_m": transform.sigma_m.tolist(),
            "resolution_usd": 0.01,
            "training_indices": list(transform.training_indices),
            "selected_worker_ids": list(transform.selected_worker_ids),
        },
        "clipping": _split_count(clipping_mask),
        "reference_outside_domain": _split_count(reference_outside),
        "coverage": {"calibration": _coverage(raw_reports[:5]), "evaluation": _coverage(raw_reports[5:])},
        "initial_reference": initial.tolist(),
        "initial_reference_policy": "calibration_day_5_report_median",
        "honest_report_policy": "observed_reports_without_added_noise",
        "reference_policy": "external_nasdaq_last_price_unclipped",
    }
    return StockScenario(
        base, ticker, split, trial_id, initial, metadata, panel.take_rounds(tuple(range(5))), transform
    )


def prepare_stock_data(
    clean_path: Path, truth_path: Path, *, worker_count: int = 50, split_size: int = 20
) -> StockPreparedData:
    """读取本地同格式 ZIP，按训练期覆盖率及稳定哈希选择来源和股票。"""

    loaded = _read_stock_archives(clean_path, truth_path)
    splits = split_stock_tickers(loaded.complete_reference_tickers, split_size=split_size)
    selected = select_stock_sources(loaded, splits["dev"], worker_count=worker_count)
    source_indices = [loaded.source_ids.index(source) for source in selected]
    scenarios: dict[str, tuple[StockScenario, ...]] = {}
    for split, tickers in splits.items():
        items: list[StockScenario] = []
        for index, ticker in enumerate(tickers):
            ticker_index = loaded.reference_tickers.index(ticker)
            scenario = build_stock_scenario(
                ticker=ticker,
                split=split,
                trial_id=(202700 if split == "dev" else 202800) + index,
                index=index,
                dates=loaded.dates,
                worker_ids=selected,
                reports=loaded.reports[:, source_indices, ticker_index],
                reference=loaded.reference[:, ticker_index],
                source_hashes=loaded.audit["source_hashes"],
            )
            items.append(scenario)
        scenarios[split] = tuple(items)
    development_indices = [loaded.reference_tickers.index(ticker) for ticker in splits["dev"]]
    calibration_coverage = np.isfinite(loaded.reports[:5, :, development_indices]).mean(axis=(0, 2))
    audit = {
        **loaded.audit,
        "split_namespace": SPLIT_NAMESPACE,
        "splits": {split: list(tickers) for split, tickers in splits.items()},
        "excluded_sources": list(EXCLUDED_SOURCES),
        "selected_sources": list(selected),
        "source_selection_policy": "development_tickers_first_5_collection_days_coverage_then_source_id",
        "source_selection_coverage": {
            source: float(calibration_coverage[index]) for index, source in enumerate(loaded.source_ids)
        },
        "scenario_metadata": [scenario.metadata for items in scenarios.values() for scenario in items],
    }
    return StockPreparedData(scenarios, audit)
