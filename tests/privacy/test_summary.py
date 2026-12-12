"""验证候选选择不访问评估结果，及统计配对断言。"""

import sys
from pathlib import Path

import pytest

from brptd.privacy.__main__ import main
from brptd.privacy.replay import Record
from brptd.privacy.run import save
from brptd.privacy.summary import summarize


def test_dev_only_selection_with_all_four_scenarios(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data: list[Record] = []
    for split in ("dev", "eval"):
        for trial in range(20):
            for k in (0, 8, 16, 32):
                for ratio in (0.0, 0.1, 0.3, 0.5):
                    eligible = k > 8 or split == "eval" or ratio != 0.5
                    data.append(
                        dict(
                            dataset="ibrl",
                            split=split,
                            trial=trial,
                            nominal_ratio=ratio,
                            dimensions=1,
                            K=k,
                            side="none",
                            crse_ratio=1.01 if eligible else 1.10,
                            invalid=0,
                            two_guess_rate=0.02,
                            static_last_two_guess_rate=0.5,
                        )
                    )
    selected = summarize(data, tmp_path)
    assert len(selected) == 2
    assert selected[0]["selected_K"] == 16
    assert selected[1]["selected_K"] == "none"
    assert (tmp_path / "curve.csv").is_file()
    with pytest.raises(ValueError, match="配对"):
        summarize(data[:-1], tmp_path)
    with pytest.raises(ValueError, match="配对"):
        summarize([*data, data[-1]], tmp_path)
    for dataset in ("ibrl", "bmaq"):
        folder = tmp_path / dataset
        folder.mkdir()
        save(folder / "trials.csv", [dict(item, dataset=dataset) for item in data])
    monkeypatch.setattr(sys, "argv", ["privacy", "--output", str(tmp_path), "--summarize-only"])
    main()
    assert (tmp_path / "ibrl" / "selection.csv").read_text() == (tmp_path / "selection.csv").read_text()
