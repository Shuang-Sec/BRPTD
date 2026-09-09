"""Stock 真实报价解析、校准隔离与完整性契约回归测试。"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import zipfile
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from brptd.data.models import DataContractError
from brptd.simulation.scenario import derive_trial_seeds

DATES = tuple(
    f"2011-07-{day:02d}" for day in (1, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29)
)


def _module() -> ModuleType:
    name = "brptd.data.stock"
    assert importlib.util.find_spec(name) is not None, "需要真实 Stock 数据加载模块"
    return importlib.import_module(name)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,234.50", 1234.5),
        (" $ 1,234.50 ", 1234.5),
        ("USD 23.45", 23.45),
        ("23.45 usd", 23.45),
        (" 23.45 ", 23.45),
        (".01", 0.01),
        ("+1.20", 1.2),
        ("N/A", None),
        ("NULL", None),
        ("", None),
        ("   ", None),
        ("0", None),
        ("-1.20", None),
        ("NaN", None),
        ("Infinity", None),
        ("1e309", None),
        ("price 42.00 trailing junk", None),
        ("42.00 1.00 | 2%", None),
        ("1,2,3", None),
    ],
)
def test_price_parser_accepts_complete_numeric_fields(text: str, expected: float | None) -> None:
    assert _module().parse_price(text, "ordinary") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("$343.26 7.59 | 2.26%", 343.26), ("$390.48 -1.34 | -0.34%", 390.48)],
)
def test_stockpickr_compound_price_is_source_specific(text: str, expected: float) -> None:
    assert _module().parse_price(text, "stockpickr") == expected
    assert _module().parse_price(text, "ordinary") is None
    assert _module().parse_price(text + " junk", "stockpickr") is None


def _observed(**overrides: Any) -> Any:
    parameters: dict[str, Any] = {
        "worker_ids": ("a", "b"),
        "truth": np.array([[2.0], [20.0]]),
        "reports": np.array([[[1.0], [np.nan]], [[3.0], [4.0]]]),
        "standardized_domains": ((0.0, 5.0),),
        "sigma_h": np.array([0.1]),
        "seeds": derive_trial_seeds("stock", 0, 0, 202700),
    }
    parameters.update(overrides)
    return _module().build_observed_base_scenario(**parameters)


def test_observed_builder_preserves_reports_and_external_truth() -> None:
    base = _observed()
    np.testing.assert_array_equal(base.honest_reports[:, :, 0], [[1.0, np.nan], [3.0, 4.0]])
    np.testing.assert_array_equal(base.truth[:, 0], [2.0, 20.0])
    np.testing.assert_array_equal(base.present, [[True, False], [True, True]])
    np.testing.assert_array_equal(base.honest_epsilon[:, :, 0], [[-1.0, np.nan], [-17.0, -16.0]])
    np.testing.assert_array_equal(base.sigma_m, 2 * base.sigma_h)
    expected = tuple(np.random.default_rng(base.seeds.identity_seed).permutation(2))
    assert base.identity_permutation == expected
    assert not base.honest_reports.flags.writeable
    assert not base.honest_epsilon.flags.writeable


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"reports": np.ones((2, 2))}, "形状"),
        ({"reports": np.array([[[1.0], [float("inf")]], [[3.0], [4.0]]])}, "有限"),
        ({"reports": np.array([[[1.0], [6.0]], [[3.0], [4.0]]])}, "域"),
        ({"truth": np.array([[np.nan], [3.0]])}, "truth"),
        ({"sigma_h": np.array([0.0])}, "sigma_h"),
        ({"standardized_domains": ((5.0, 0.0),)}, "域"),
        ({"worker_ids": ("a", "a")}, "worker_ids"),
        ({"truth": np.array([2.0, 20.0])}, "truth"),
        ({"standardized_domains": ()}, "域"),
        ({"standardized_domains": ((0.0, float("inf")),)}, "域"),
    ],
)
def test_observed_builder_rejects_invalid_contracts(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _observed(**overrides)


def test_observed_builder_rejects_partially_missing_vector() -> None:
    with pytest.raises(DataContractError, match="缺席"):
        _observed(
            truth=np.ones((2, 2)),
            reports=np.array([[[1.0, np.nan], [2.0, 2.0]], [[3.0, 3.0], [4.0, 4.0]]]),
            standardized_domains=((0.0, 5.0), (0.0, 5.0)),
            sigma_h=np.array([0.1, 0.1]),
        )


def _scenario(**overrides: Any) -> Any:
    reports = np.tile(np.array([[9.0, 10.0, 11.0]]), (21, 1))
    reports[5, 0] = 100.0
    reports[6, 1] = np.nan
    reference = np.full(21, 10.0)
    reference[5] = 100.0
    parameters: dict[str, Any] = {
        "ticker": "tiny",
        "split": "dev",
        "trial_id": 202700,
        "index": 0,
        "dates": DATES,
        "worker_ids": ("a", "b", "c"),
        "reports": reports,
        "reference": reference,
        "source_hashes": {"clean_stock.zip": "a" * 64, "nasdaq_truth.zip": "b" * 64},
    }
    parameters.update(overrides)
    return _module().build_stock_scenario(**parameters)


def test_stock_scenario_clips_reports_but_keeps_reference_and_real_residuals() -> None:
    scenario = _scenario()
    base = scenario.base
    transform = scenario.metadata["training_transform"]
    center, scale = transform["center"][0], transform["scale"][0]
    assert center == 10.0
    assert scale == pytest.approx(1.4826)
    assert scenario.metadata["raw_domain"] == [0.0, 20.0]
    assert base.round_count == 16
    assert base.worker_count == 3
    assert base.honest_reports[0, 0, 0] * scale + center == pytest.approx(20.0)
    assert base.truth[0, 0] * scale + center == pytest.approx(100.0)
    assert not base.present[1, 1]
    assert np.isnan(base.honest_reports[1, 1, 0])
    np.testing.assert_allclose(base.honest_epsilon, base.honest_reports - base.truth[:, None, :], equal_nan=True)
    np.testing.assert_array_equal(scenario.initial_reference, [0.0])
    assert not scenario.initial_reference.flags.writeable
    assert scenario.metadata["clipping"]["evaluation_count"] == 1
    assert scenario.metadata["reference_outside_domain"]["evaluation_count"] == 1
    assert scenario.metadata["calibration_dates"] == list(DATES[:5])
    assert scenario.metadata["evaluation_dates"] == list(DATES[5:])
    assert scenario.metadata["coverage"]["evaluation"]["present_count"] == 47
    assert base.seeds == derive_trial_seeds("stock", 0, 0, 202700)
    json.dumps(scenario.metadata, allow_nan=False)


def test_calibration_and_initial_reference_ignore_evaluation_and_all_truth_values() -> None:
    original = _scenario()
    reports = np.tile(np.array([[9.0, 10.0, 11.0]]), (21, 1))
    reports[5:] = 5000.0
    changed = _scenario(reports=reports, reference=np.linspace(1000.0, 2000.0, 21))
    assert original.metadata["training_transform"] == changed.metadata["training_transform"]
    assert original.metadata["raw_domain"] == changed.metadata["raw_domain"]
    np.testing.assert_array_equal(original.initial_reference, changed.initial_reference)
    np.testing.assert_array_equal(original.base.sigma_h, changed.base.sigma_h)


def test_zero_mad_uses_cent_resolution() -> None:
    scenario = _scenario(reports=np.full((21, 3), 10.0))
    assert scenario.metadata["training_transform"]["scale"] == [0.01]
    np.testing.assert_array_equal(scenario.base.sigma_h, [1.0])


@pytest.mark.parametrize("initial", [[0.0, 0.0], [np.nan]])
def test_stock_scenario_freezes_a_valid_initial_vector(initial: list[float]) -> None:
    with pytest.raises(DataContractError, match="initial_reference"):
        replace(_scenario(), initial_reference=np.asarray(initial))


def test_stock_scenario_requires_a_nonempty_ticker() -> None:
    with pytest.raises(DataContractError, match="ticker"):
        _scenario(ticker="")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"reports": np.full((20, 3), 10.0)}, "形状"),
        ({"reference": np.full(20, 10.0)}, "reference"),
        ({"reference": np.full(21, np.nan)}, "reference"),
        ({"reports": np.full((21, 3), np.nan)}, "校准"),
        ({"reports": np.full((21, 3), -1.0)}, "正"),
        ({"split": "unknown"}, "split"),
        ({"dates": DATES[:-1]}, "日期"),
    ],
)
def test_stock_scenario_rejects_incomplete_inputs(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(DataContractError, match=message):
        _scenario(**overrides)


def _stock_row(source: str, ticker: str, value: str) -> str:
    fields = [""] * 19
    fields[0], fields[1], fields[3] = source, ticker, value
    return "\t".join(fields) + "\n"


def _truth_row(ticker: str, value: str) -> str:
    fields = [""] * 18
    fields[0], fields[2] = ticker, value
    return "\t".join(fields) + "\n"


def _archives(
    root: Path,
    *,
    duplicate: str | None = None,
    malformed: str | None = None,
    missing_day: bool = False,
    complete: bool = False,
) -> tuple[Path, Path]:
    clean_path, truth_path = root / "clean_stock.zip", root / "nasdaq_truth.zip"
    with zipfile.ZipFile(clean_path, "w") as archive:
        for index, date in enumerate(DATES):
            if missing_day and index == 20:
                continue
            rows = [
                _stock_row("alpha", "aaa", "10.0"),
                _stock_row("beta", "aaa", "N/A" if index == 1 else "11.0"),
                _stock_row("nasdaq-com", "aaa", "10.0"),
                _stock_row("stockpickr", "aaa", "$10.00 1.00 | 10.00%"),
                _stock_row("alpha", "bbb", "12.0"),
                _stock_row("alpha", "only_report", "NULL"),
                _stock_row("beta", "only_report", "dirty 9.0"),
                _stock_row("stockpickr", "only_report", "-1"),
                _stock_row("nasdaq-com", "only_report", "nan"),
            ]
            if duplicate == "clean" and index == 0:
                rows.append(rows[0])
            if malformed == "clean" and index == 0:
                rows[0] = rows[0].rstrip("\t\n") + "\n"
            archive.writestr(f"clean_stock/stock-{date}.txt", "".join(rows))
    with zipfile.ZipFile(truth_path, "w") as archive:
        for index, date in enumerate(DATES):
            rows = [_truth_row("aaa", "10.5"), _truth_row("bbb", "N/A" if index == 20 and not complete else "12.0")]
            if duplicate == "truth" and index == 0:
                rows.append(rows[0])
            if malformed == "truth" and index == 0:
                rows[0] = rows[0].rstrip("\t\n") + "\n"
            archive.writestr(f"nasdaq_truth/stock-{date}-nasdaq-com.txt", "".join(rows))
    return clean_path, truth_path


def test_zip_reader_preserves_terminal_slots_nan_and_complete_reference_set(tmp_path: Path) -> None:
    clean, truth = _archives(tmp_path)
    loaded = _module()._read_stock_archives(clean, truth)
    assert loaded.dates == DATES
    assert loaded.source_ids == ("alpha", "beta", "nasdaq-com", "stockpickr")
    assert loaded.reference_tickers == ("aaa", "bbb")
    assert loaded.complete_reference_tickers == ("aaa",)
    assert loaded.raw_tickers == ("aaa", "bbb", "only_report")
    assert loaded.reports.shape == (21, 4, 2)
    assert np.isnan(loaded.reports[1, 1, 0])
    assert loaded.reports[0, 3, 0] == 10.0
    audit = loaded.audit
    assert audit["raw_source_count"] == 4
    assert audit["raw_ticker_count"] == 3
    assert audit["raw_date_count"] == 21
    assert audit["report_row_count"] == 189
    assert audit["reference_row_count"] == 42
    assert audit["duplicate_report_count"] == 0
    assert audit["duplicate_reference_count"] == 0
    assert audit["parse_failures"]["reports"] == {"missing": 22, "malformed": 21, "nonpositive": 21, "nonfinite": 21}
    assert audit["parse_failures"]["reference"] == {"missing": 1}
    assert audit["stockpickr_compound_count"] == 21
    assert audit["source_hashes"]["clean_stock.zip"] == hashlib.sha256(clean.read_bytes()).hexdigest()
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("kind", ["clean", "truth"])
def test_zip_reader_rejects_duplicate_cells(tmp_path: Path, kind: str) -> None:
    with pytest.raises(DataContractError, match=r"重复.*2011-07-01.*aaa"):
        _module()._read_stock_archives(*_archives(tmp_path, duplicate=kind))


@pytest.mark.parametrize("kind", ["clean", "truth"])
def test_zip_reader_requires_full_tab_schema(tmp_path: Path, kind: str) -> None:
    with pytest.raises(DataContractError, match=r"槽.*stock-2011-07-01"):
        _module()._read_stock_archives(*_archives(tmp_path, malformed=kind))


def test_zip_reader_requires_exact_collection_days(tmp_path: Path) -> None:
    with pytest.raises(DataContractError, match=r"日期.*2011-07-29"):
        _module()._read_stock_archives(*_archives(tmp_path, missing_day=True))


def test_zip_reader_rejects_unexpected_member(tmp_path: Path) -> None:
    clean, truth = _archives(tmp_path)
    with zipfile.ZipFile(clean, "a") as archive:
        archive.writestr("unexpected.txt", "unrelated")
    with pytest.raises(DataContractError, match="未约定文件"):
        _module()._read_stock_archives(clean, truth)


def test_zip_reader_rejects_duplicate_date_member(tmp_path: Path) -> None:
    clean, truth = _archives(tmp_path)
    with zipfile.ZipFile(clean, "a") as archive:
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("clean_stock/stock-2011-07-01.txt", _stock_row("other", "aaa", "10"))
    with pytest.raises(DataContractError, match="重复日期"):
        _module()._read_stock_archives(clean, truth)


def test_zip_reader_accepts_directory_entries(tmp_path: Path) -> None:
    clean, truth = _archives(tmp_path)
    with zipfile.ZipFile(clean, "a") as archive:
        archive.writestr("clean_stock/", "")
    assert _module()._read_stock_archives(clean, truth).audit["raw_date_count"] == 21


def test_zip_reader_rejects_damaged_zip(tmp_path: Path) -> None:
    clean, truth = _archives(tmp_path)
    clean.write_bytes(b"damaged zip")
    with pytest.raises(DataContractError, match="无法完整读取"):
        _module()._read_stock_archives(clean, truth)


def test_zip_reader_preserves_legacy_currency_bytes_as_invalid_prices(tmp_path: Path) -> None:
    """原包中的单字节非美元币种不会破坏文件读取或被剥成美元数值。"""

    clean, truth = _archives(tmp_path)
    with zipfile.ZipFile(clean, "w") as archive:
        for date in DATES:
            raw = _stock_row("marketwatch", "aaa", "CURRENCY10.0").encode().replace(b"CURRENCY", b"\x80")
            archive.writestr(f"clean_stock/stock-{date}.txt", raw)
    loaded = _module()._read_stock_archives(clean, truth)
    assert np.all(np.isnan(loaded.reports))
    assert loaded.audit["parse_failures"]["reports"] == {"malformed": 21}


def test_stockpickr_audit_distinguishes_all_tickers_from_complete_reference_set(tmp_path: Path) -> None:
    clean, truth = _archives(tmp_path)
    with zipfile.ZipFile(clean, "w") as archive:
        for date in DATES:
            rows = [_stock_row("stockpickr", ticker, "$10.00 1.00 | 10.00%") for ticker in ("aaa", "bbb", "outside")]
            archive.writestr(f"clean_stock/stock-{date}.txt", "".join(rows))
    loaded = _module()._read_stock_archives(clean, truth)
    assert loaded.audit["stockpickr_compound_count"] == 63
    assert loaded.audit["stockpickr_compound_complete_reference_count"] == 21


def test_zip_reader_rejects_empty_reference_archive(tmp_path: Path) -> None:
    clean, truth = _archives(tmp_path)
    with zipfile.ZipFile(truth, "w") as archive:
        for date in DATES:
            archive.writestr(f"nasdaq_truth/stock-{date}-nasdaq-com.txt", "")
    with pytest.raises(DataContractError, match="没有任何股票记录"):
        _module()._read_stock_archives(clean, truth)


@pytest.mark.parametrize("source", ["", "alpha"])
def test_zip_reader_rejects_missing_report_identifiers(tmp_path: Path, source: str) -> None:
    clean, truth = _archives(tmp_path)
    with zipfile.ZipFile(clean, "w") as archive:
        for date in DATES:
            archive.writestr(f"clean_stock/stock-{date}.txt", _stock_row(source, "", "10"))
    with pytest.raises(DataContractError, match="source 或 ticker 为空"):
        _module()._read_stock_archives(clean, truth)


def test_zip_reader_rejects_missing_reference_identifier(tmp_path: Path) -> None:
    clean, truth = _archives(tmp_path)
    with zipfile.ZipFile(truth, "w") as archive:
        for date in DATES:
            archive.writestr(f"nasdaq_truth/stock-{date}-nasdaq-com.txt", _truth_row("", "10"))
    with pytest.raises(DataContractError, match="reference ticker 为空"):
        _module()._read_stock_archives(clean, truth)


def test_ticker_split_uses_only_fixed_identifier_hash() -> None:
    module = _module()
    tickers = ("zz", "aa", "bb", "cc", "dd")
    ordered = sorted(
        tickers, key=lambda ticker: hashlib.sha256(("brptd/stock/split/20260907/" + ticker).encode()).digest()
    )
    assert module.split_stock_tickers(tickers, split_size=2) == {"dev": tuple(ordered[:2]), "test": tuple(ordered[2:4])}
    assert module.split_stock_tickers(tuple(reversed(tickers)), split_size=2) == module.split_stock_tickers(
        tickers, split_size=2
    )


@pytest.mark.parametrize("tickers", [(), ("",), ("aaa", "AAA")])
def test_ticker_split_rejects_empty_or_duplicate_ids(tickers: tuple[str, ...]) -> None:
    with pytest.raises(DataContractError, match="ticker"):
        _module().split_stock_tickers(tickers, split_size=1)


@pytest.mark.parametrize("size", [0, -1, True, 3])
def test_ticker_split_rejects_invalid_sizes(size: int) -> None:
    with pytest.raises(DataContractError, match="split_size"):
        _module().split_stock_tickers(("a", "b", "c", "d"), split_size=size)


def test_source_ranking_uses_only_development_calibration(tmp_path: Path) -> None:
    loaded = _module()._read_stock_archives(*_archives(tmp_path))
    ranking = _module().select_stock_sources(loaded, ("aaa",), worker_count=3)
    assert ranking == ("alpha", "stockpickr", "beta")
    loaded.reports[5:] = np.nan
    loaded.reports[:, :, 1] = np.nan
    assert _module().select_stock_sources(loaded, ("aaa",), worker_count=3) == ranking


@pytest.mark.parametrize("tickers", [(), ("aaa", "aaa"), ("absent",)])
def test_source_ranking_rejects_invalid_development_ids(tmp_path: Path, tickers: tuple[str, ...]) -> None:
    loaded = _module()._read_stock_archives(*_archives(tmp_path))
    with pytest.raises(DataContractError, match="开发 ticker"):
        _module().select_stock_sources(loaded, tickers, worker_count=3)


@pytest.mark.parametrize("count", [0, True, 4])
def test_source_ranking_rejects_invalid_worker_count(tmp_path: Path, count: int) -> None:
    loaded = _module()._read_stock_archives(*_archives(tmp_path))
    with pytest.raises(DataContractError, match="worker_count"):
        _module().select_stock_sources(loaded, ("aaa",), worker_count=count)


def test_prepare_accepts_local_synthetic_archives_and_preserves_source_selection(tmp_path: Path) -> None:
    prepared = _module().prepare_stock_data(*_archives(tmp_path, complete=True), worker_count=3, split_size=1)
    assert set(prepared.scenarios) == {"dev", "test"}
    assert all(len(items) == 1 for items in prepared.scenarios.values())
    assert all(item.base.honest_reports.shape == (16, 3, 1) for items in prepared.scenarios.values() for item in items)
    assert "nasdaq-com" not in prepared.audit["selected_sources"]
    json.dumps(prepared.audit, allow_nan=False)


def test_prepare_reports_insufficient_sources(tmp_path: Path) -> None:
    with pytest.raises(DataContractError, match="worker_count"):
        _module().prepare_stock_data(*_archives(tmp_path, complete=True), worker_count=4, split_size=1)
