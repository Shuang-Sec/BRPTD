"""对独立时段的重放，分别计算冻结对照、逐格最优与机制差值。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from brptd.analysis import Doc, draws, write
from brptd.experiments.round_core import FloatArray
from brptd.risk_profile import FAMILIES, GRID, INDEX, PCTS
from brptd.transfer import EXTERNAL, SPLITS, STAGES, digest


def read(folder: Path) -> tuple[list[str], FloatArray, Doc]:
    hashes = json.loads((folder / "sha256.json").read_bytes())
    if any(hashes[k] != digest(folder / k) for k in ("manifest.json", "trials.csv")):
        raise ValueError("未通过结果校验")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    ds, split = folder.name.split("-")
    offset, starts, _, n, length = SPLITS[split]
    blocks = len(starts) * n
    plan = manifest["selection"]
    selected = plan["selected"]
    names = [
        *EXTERNAL,
        *(f"{k}_35" for k in STAGES),
        "step_no_cook",
        "step_no_hampel",
        "step_no_sw",
        *(f"{k}_{selected[k]}" for k in STAGES if selected[k] != 35),
    ]
    cube = np.full((4, 4, n, len(GRID), len(names)), np.nan)
    checks: dict[tuple[int, int], str] = {}
    with (folder / "trials.csv").open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            trial = int(r["trial"])
            rep, i = divmod(trial - offset, blocks)
            f, b = divmod(i, n)
            if rep not in range(4) or (ds, f, b) != (r["dataset"], int(r["fold"]), int(r["block"])):
                raise ValueError("试验索引与折不匹配")
            j = GRID.index((r["attack"], int(r["pct"])))
            idx = (rep, f, b, j, names.index(r["method"]))
            if (
                not 0 <= int(r["invalid"]) <= length
                or checks.setdefault((trial, j), r["reports_sha256"]) != r["reports_sha256"]
            ):
                raise ValueError("无效轮次或配对不符")
            v = float(r["crse"])
            if not np.isnan(cube[idx]) or not np.isfinite(v) or v < 0:
                raise ValueError("重复或非法结果")
            cube[idx] = v
    if not np.isfinite(cube).all():
        raise ValueError("不完整矩阵")
    return names, cube.mean(axis=2), plan


def report(names: list[str], traces: FloatArray, plan: Doc) -> list[Doc]:
    """四次重放在折内等权，不把四次实现视为四倍时间样本。"""
    rows = []
    point = traces.mean(axis=1)
    folds = traces.mean(axis=0)
    samples = np.concatenate([folds.mean(axis=0, keepdims=True), folds[draws(4)].mean(axis=1), point])
    external = len(EXTERNAL)
    sel = plan["selected"]
    default = "full_35"
    tuned = f"full_{sel['full']}"
    comparisons = [("default", default, k, k) for k in names]
    comparisons += [("tuned", tuned, k, f"{k}_{sel[k]}") for k in STAGES]
    for kind, base in (("default", default), ("tuned", tuned)):
        comparisons.extend(
            (kind, base, key, other)
            for key, other in (
                ("deployment", plan["external"]),
                ("trim", f"trim_{sel['trim']}"),
                ("iptd", f"iptd_{sel['iptd']}"),
            )
        )

    def add(scope: str, kind: str, label: str, base: str, name: str, x: FloatArray, y: FloatArray) -> None:
        if np.any(y <= 0):
            raise ValueError("对照为零，不能解释百分比")
        delta = y - x
        gain = 100 * delta / y
        lo, hi = np.percentile(gain[1:-4], [2.5, 97.5])
        dl, dh = np.percentile(delta[1:-4], [2.5, 97.5])
        rows.append(
            dict(
                scope=scope,
                design=kind,
                rule=base,
                comparison=label,
                alternative=name,
                ppch=x[0],
                other=y[0],
                difference=delta[0],
                diff_lo=dl,
                diff_hi=dh,
                gain=gain[0],
                lo=lo,
                hi=hi,
                **{f"repeat_{k + 1}": v for k, v in enumerate(gain[-4:])},
            )
        )

    primary = INDEX[:4].ravel()
    groups = {
        "primary": primary,
        "all": INDEX.ravel(),
        "half": INDEX[-1],
        "clean": np.array([GRID.index(("clean", 0))]),
        **{family: INDEX[:4, j] for j, family in enumerate(FAMILIES)},
        **{f"max_{p}": INDEX[i] for i, p in enumerate(PCTS)},
        **{f"{a}_{pct}": np.array([j]) for j, (a, pct) in enumerate(GRID) if pct},
    }
    for scope, indices in groups.items():
        block = samples[:, indices]
        risk = scope.startswith("max_")
        scores = block.max(axis=1) if risk else block.mean(axis=1)
        for kind, base, key, name in comparisons:
            add(scope, kind, key, base, name, scores[:, names.index(base)], scores[:, names.index(name)])
        best = scores[:, :external]
        for kind, base in (("default", default), ("tuned", tuned)):
            ref = scores[:, names.index(base)]
            add(scope, kind, "best_fixed", base, names[int(best[0].argmin())], ref, best.min(axis=1))
            if len(indices) > 1 and not risk:
                add(scope, kind, "best_per_cell", base, "varies", ref, block[:, :, :external].min(axis=2).mean(axis=1))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    for panel in ("ibrl", "bmaq"):
        for split in ("long", "short"):
            tag = panel + "-" + split
            result = report(*read(a.root / tag))
            write(a.out / (tag + ".csv"), result)
            print(tag, len(result))


if __name__ == "__main__":
    main()
