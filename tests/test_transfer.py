"""阻断评价时段复用、错误选参和当前诊断的历史污染。"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from brptd import transfer as study
from brptd.data import build_fold_boundaries, select_fold_blocks
from brptd.evaluation.matrix import Case, cases
from brptd.evaluation.matrix import evaluate as reference
from brptd.robustness import PPCHStages, PPCHState
from tests.data.test_pipeline import _panel
from tests.evaluation.test_matrix import demo


def test_exclusion_does_not_join_nonadjacent_times() -> None:
    b = build_fold_boundaries(100, outer_starts=(0.4,), outer_fraction=0.5)
    (fold,) = select_fold_blocks(_panel(), b, block_length=5, blocks_per_fold=2, excluded=frozenset([43, 49]))
    assert [x.indices for x in fold.blocks] == [tuple(range(44, 49)), tuple(range(50, 55))]


def test_optional_first_scores_can_be_previewed_without_changing_initialization() -> None:
    from brptd.experiments.initialization import FirstScoreState

    state = FirstScoreState(3)
    scores, mask = [0.0, 0.5, 0.75], [True] * 3
    before = state.preview(scores, mask, mask)
    assert before.sliding_weights == pytest.approx([1.0, 2 / 3, 4 / 7])
    alt = state.preview(scores, mask, mask, stages=PPCHStages(history=False))
    assert alt.sliding_weights == (1.0,) * 3
    assert state.update(scores, mask, mask) == before


def test_one_step_uses_history_without_changing_it() -> None:
    state = PPCHState(5)
    mask = [True] * 5
    state.update([0.1, 0.5, 1.0, 1.2, 4.0], mask, mask)
    previous = state.clone()
    scores = [0.5, 0.6, 0.7, 0.8, 0.9]
    one = state.preview(scores, mask, mask, stages=PPCHStages(history=False))
    assert len(set(one.raw_weights)) == 1
    assert state.history == previous.history and state.previous_weights == previous.previous_weights
    actual = state.update(scores, mask, mask)
    assert actual == previous.update(scores, mask, mask) and actual != one


def test_archive_matches_default_paths_and_trim_counts(tmp_path: Path) -> None:
    item = demo()
    case = Case("bias", 30)
    result = reference(item, case)
    outcomes = {r["method"]: r for r in study.evaluate(item, case, {k: 25 for k in study.STAGES})}
    assert {r["reports_sha256"] for r in outcomes.values()} == {result["reports_sha256"]}
    for method, arm in (
        ("full_35", "C1H1S1"),
        ("no_cook_35", "C0H1S1"),
        ("no_sw_35", "C1H1S0"),
        ("no_hampel_35", "C1H0S1"),
        ("no_memory_35", "no_memory"),
        ("iptd_15", "iptd"),
        ("trim_20", "trim20"),
    ):
        assert outcomes[method]["estimates"] == result["methods"][arm]["estimates"]
    # 10 人每侧去掉 4 人后只剩中间两人。
    np.testing.assert_allclose(outcomes["trim_40"]["estimates"], outcomes["median"]["estimates"])
    assert outcomes["step_no_sw"]["estimates"][0] == pytest.approx(outcomes["full_35"]["estimates"][0])
    original = replace(item, metadata={"attack_report_seeds": {"bias": 0}})
    new = study.redraw(original, 203001)
    np.testing.assert_array_equal(new.base.truth, item.base.truth)
    assert new.base.seeds != item.base.seeds
    assert new.metadata["attack_report_seeds"]["bias"] == new.base.attack_seed("bias")
    rows = study.execute((new,), tmp_path, {}, 1)
    assert len(rows) == len(cases("main")) * 43
    with np.load(tmp_path / "203001-bias-30.npz") as z:
        assert np.linalg.norm(z["estimates"][0] - z["truth"]) == pytest.approx(
            next(r["crse"] for r in rows if r["method"] == "mean" and r["attack"] == "bias" and r["pct"] == 30)
        )


def test_only_development_can_determine_the_choice() -> None:
    choices = study.evaluate(demo(), Case("bias", 30), {})
    rows = [
        dict(
            dataset="ibrl",
            trial=i,
            attack=c.attack,
            pct=c.pct,
            method=m["method"],
            crse=1.0 if (m["method"] == "median") == (0 < c.pct < 50) else 2.0,
        )
        for i in study.config("ibrl", "dev").trial_ids
        for c in cases("main")
        for m in choices
    ]
    assert study.choose(rows)["external"] == "median"
    with pytest.raises(ValueError, match="独立"):
        study.choose([*rows, dict(rows[43], dataset="bmaq")])
    with pytest.raises(ValueError, match="非开发"):
        study.choose([*rows, dict(rows[0], trial=203100)])
    with pytest.raises(ValueError, match="重复"):
        study.choose([*rows, rows[43]])
    with pytest.raises(ValueError, match="不全"):
        study.choose(rows[:43] + rows[44:])


def test_empty_or_invalid_prior_never_passes(tmp_path: Path) -> None:
    folder = tmp_path / "matrix/main-ibrl"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"inputs": []}))
    with pytest.raises(ValueError, match="不匹配"):
        study.excluded_times(tmp_path, "ibrl")
    for split in ("long", "short"):
        assert not set(study.config("ibrl", split).trial_ids).intersection(study.config("ibrl", "dev").trial_ids)


def test_development_freeze_is_bound_to_the_archived_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 仅替代私有的面板构造；保留选参、读写、重放和校验。
    for folder, count in (("matrix/main-ibrl", 100), ("matrix/cibp-ibrl", 15), ("fleet", 25)):
        base = tmp_path / folder
        base.mkdir(parents=True)
        f = base / ("ibrl.json" if folder == "fleet" else "manifest.json")
        f.write_text(json.dumps(dict(inputs=[dict(dataset="ibrl", observation_indices=list(range(count)))] * 20)))
    item = demo()
    inputs = tuple(
        replace(
            item,
            block=i,
            metadata={"attack_report_seeds": {"bias": 1}, "observation_indices": list(range(100 + i * 8, 108 + i * 8))},
            trial_id=203000 + i,
        )
        for i in range(5)
    )
    monkeypatch.setattr(study, "scenarios_from_data", lambda **kwargs: inputs)
    monkeypatch.setattr(sys, "argv", ["transfer", *([str(tmp_path)] * 3), "ibrl", "dev", "--jobs", "2"])
    study.main()
    choice = tmp_path / "ibrl-dev" / "selection.json"
    doc = json.loads(choice.read_bytes())
    assert doc["external"] in study.EXTERNAL
    with (choice.parent / "trials.csv").open("a") as stream:
        stream.write("extra trial")
    with pytest.raises(ValueError, match="版本不一致"):
        study.run(tmp_path, tmp_path, tmp_path, "ibrl", "long", 2)
    choice.write_text("{}")
    with pytest.raises(ValueError, match="选参表"):
        study.run(tmp_path, tmp_path, tmp_path, "ibrl", "long", 2)
    assert not (tmp_path / "ibrl-long").exists()


def test_frozen_choice_and_hindsight_use_different_comparators(tmp_path: Path) -> None:
    import csv

    from brptd.transfer_report import read, report

    folder = tmp_path / "ibrl-long"
    folder.mkdir()
    manifest = folder / "manifest.json"
    plan = dict(external="mean", selected={**dict.fromkeys(study.STAGES, 35), "trim": 20, "iptd": 15})
    manifest.write_text(json.dumps({"selection": plan}))
    names = [*study.EXTERNAL, *(k + "_35" for k in study.STAGES), "step_no_sw", "step_no_cook", "step_no_hampel"]
    path = folder / "trials.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        fields = ["dataset", "trial", "fold", "block", "attack", "pct", "method", "invalid", "reports_sha256", "crse"]
        w.writerow(fields)
        for i in range(32):
            for c in cases("main"):
                # 在 4 档内，均值与中位数各在一半格取胜；其余方法误差为 2。
                for name in names:
                    val = {"mean": 1 if c.pct <= 20 else 5, "median": 5 if c.pct <= 20 else 1}.get(name, 2)
                    w.writerow(["ibrl", 203100 + i, i % 8 // 2, i % 2, c.attack, c.pct, name, 0, "same", val])
    (folder / "sha256.json").write_text(json.dumps({f.name: study.digest(f) for f in (manifest, path)}))
    output = report(*read(folder))
    result = {r["comparison"]: r for r in output if r["scope"] == "primary" and r["design"] == "default"}
    assert result["deployment"]["gain"] == pytest.approx(100 / 3)
    assert result["best_fixed"]["gain"] == 0
    assert result["best_per_cell"]["gain"] == -100
    assert result["deployment"]["lo"] == result["deployment"]["hi"]
    # 即便重新生成文件摘要，篡改的输入配对、跨折记录或漏掉最后一项也不能通过。
    lines = path.read_text().splitlines()
    for sample, reason in (
        (lines[1].replace("same", "changed"), "配对"),
        (lines[1].replace("203100", "203110"), "索引"),
        (lines[2], "重复"),
        ("", "不完整"),
    ):
        text = "\n".join([lines[0], sample, *lines[2:]])
        path.write_text(text)
        (folder / "sha256.json").write_text(json.dumps({f.name: study.digest(f) for f in (manifest, path)}))
        with pytest.raises(ValueError, match=reason):
            read(folder)
    path.write_text("")
    with pytest.raises(ValueError, match="校验"):
        read(folder)
