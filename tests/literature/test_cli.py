"""极小合成数据验证离线文件重放入口。"""

import csv
import sys
from pathlib import Path

import pytest

from brptd.data import IBRL_SPEC
from brptd.literature.__main__ import main
from brptd.literature.categorical import BUDGETS, DATASETS, METHODS
from brptd.literature.continuous import run


def test_binary_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for dataset in DATASETS:
        source = tmp_path / "datasets" / dataset
        source.mkdir(parents=True)
        normal = "question,worker,answer\n0,0,1\n0,1,1\n1,0,0\n1,1,0\n"
        (source / "answer.csv").write_text(normal, encoding="utf-8")
        (source / "truth.csv").write_text("question,truth\n0,1\n1,0\n", encoding="utf-8")
        for method in METHODS:
            folder = tmp_path / "outputPoisonAnswer" / dataset / method / "EM"
            folder.mkdir(parents=True)
            for b in BUDGETS:
                name = f"mW_5-answerPercent_{b}-knowPercent_1.0-s_1.csv"
                (folder / name).write_text(normal + "".join(f"1,{j},1\n" for j in range(2, 7)), encoding="utf-8")
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["literature", "--subpac", str(tmp_path), "--output", str(out)])
    main()
    with (out / "subpac" / "original_order.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 252
    with (out / "subpac" / "permutations.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 60
    with pytest.raises(FileExistsError):
        main()


def test_invalid_source_rejected_before_expensive_computation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["literature", "--output", str(tmp_path)])
    with pytest.raises(SystemExit):
        main()
    with pytest.raises(ValueError, match="IBRL"):
        run(tmp_path, tmp_path / "out", IBRL_SPEC, 1)
    folder = tmp_path / "ibrl"
    folder.mkdir()
    (folder / "input.txt").write_text("not a sensor row\n", encoding="utf8")
    with pytest.raises(ValueError, match="IBRL"):
        run(tmp_path, tmp_path / "bad", IBRL_SPEC, 1)
