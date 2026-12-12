"""严格分离传感器重放环境、无标签的连续估计与事后评分。"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path

import numpy as np

from brptd.analysis import Doc, write
from brptd.baselines import BASELINE_NAMES, BaselineContext, run_baseline
from brptd.evaluation.batch import fingerprint
from brptd.evaluation.matrix import K, check_blocks, initial, packed
from brptd.evaluation.replay import Panel, classical, frozen
from brptd.experiments.inputs import InputScenario, _load_panel, scenarios_from_data
from brptd.experiments.round_core import BoolArray, FloatArray, weighted_update
from brptd.fleet import factors
from brptd.numeric import ResidualBinConfig
from brptd.robustness import PPCHConfig, PPCHStages, PPCHState
from brptd.simulation import stable_seed
from brptd.transfer import STAGES, config, digest, excluded_times, redraw

BATCH = ("rctd", "tdadp")
MODES = ("clean", "switch", "subtle", "half")
BACKGROUNDS = ("equal", "fleet", "observed")
REPEATS = 16
_POOL: list[tuple[InputScenario, FloatArray]] = []


def streams(item: InputScenario, observed: FloatArray, background: str) -> tuple[dict[str, FloatArray], Doc]:
    """环境独自持有变化日程和干净轨迹。不同方法共用一个只读数组。"""
    b = item.base
    if b.round_count != 100 or observed.shape != b.honest_reports.shape or background not in BACKGROUNDS:
        raise ValueError("需要同尺寸的百轮面板和已注册背景")
    seed = stable_seed("brptd/stream", b.dataset, item.trial_id)
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(b.standardized_domains).T
    n = b.worker_count
    starts = [int(rng.integers(8, 19))]
    lengths = rng.integers(13, 20, size=3).tolist()
    starts.extend([starts[0] + lengths[0], starts[0] + sum(lengths[:2]) + int(rng.integers(4, 9))])
    ratios = rng.permutation([10, 20, 30, 40])[:3].tolist()
    order = rng.permutation(n)
    styles = rng.permutation(["level", "ramp", "intermittent"]).tolist()
    if background == "observed":
        raw = observed.copy()
    else:
        scale = factors(item.baseline_context.training_reports, b.sigma_h, seed)[background]
        eps = rng.normal(0.0, b.sigma_h, size=observed.shape)
        raw = b.truth[:, None, :] + eps * scale[None, :, None]
    result = {}
    for mode in MODES:
        values = raw.copy()
        if mode != "clean":
            for j, (a, m, p, style) in enumerate(zip(starts, lengths, ratios, styles, strict=True)):
                count = (n * (50 if mode == "half" else p) + 50) // 100
                t = np.arange(m)
                profile = {"level": np.ones(m), "ramp": (t + 1) / m, "intermittent": (t % 3 != 2)}[style]
                shift = np.ones(b.dimension) * 1.8
                if mode == "subtle":
                    shift = np.where(np.arange(b.dimension) % 2 == j % 2, (-1.0) ** j * 0.45, 0.0)
                values[a : a + m, order[:count]] += profile[:, None, None] * shift
        x = np.clip(values, lo, hi)
        x[~b.present] = np.nan
        x.flags.writeable = False
        result[mode] = x
    return result, dict(starts=starts, lengths=lengths, ratios=ratios, styles=styles, seed=seed, order=order.tolist())


def online(
    x: FloatArray, mask: BoolArray, x0: FloatArray, bins: ResidualBinConfig, cfg: PPCHConfig, stages: PPCHStages
) -> tuple[FloatArray, list[bool]]:
    """数值代理每次只编码一轮。状态对象只读已验证的分箱分数和到报布尔位。"""
    state = PPCHState(mask.shape[1], cfg, stages=stages)
    ref = x0.copy()
    y = np.empty((len(x), len(ref)))
    valid = []
    for t, (values, arrived) in enumerate(zip(x, mask, strict=True)):
        row = Panel(values[None, :, :], arrived[None, :], bins)
        scores = row.scores(0, ref)[1]
        active = arrived.tolist()
        d = state.update(scores.tolist(), active, active)
        ref = weighted_update(values, arrived, d.raw_weights, ref)
        y[t] = ref
        valid.append(d.valid_update)
    return y, valid


def predict(
    x: FloatArray, mask: BoolArray, x0: FloatArray, bins: ResidualBinConfig, context: BaselineContext
) -> tuple[dict[str, FloatArray], dict[str, list[bool]]]:
    traces = classical(x, mask, x0)
    valid = {name: [bool(row.any()) for row in mask] for name in traces}
    for name in BASELINE_NAMES:
        r = run_baseline(name, x, mask, x0, context=context)
        traces[name] = r.estimates
        valid[name] = list(r.valid_updates)
    cfg = frozen(context.dataset)
    for name in ("full", "no_cook", "no_hampel", "no_sw"):
        traces[name], valid[name] = online(x, mask, x0, bins, cfg, STAGES[name])
    for name, alt in [
        ("shared", PPCHConfig(minimum_scale=0.35)),
        ("presence", replace(cfg, normalize_history_by_presence=True)),
        ("quality", replace(cfg, history_hampel_mix=0.5)),
    ]:
        traces[name], valid[name] = online(x, mask, x0, bins, alt, STAGES["full"])
    return traces, valid


def block(job: tuple[int, int, str, Path]) -> list[Doc]:
    idx, rep, background, out = job
    source, observed = _POOL[idx]
    item = redraw(source, source.trial_id + rep * len(_POOL))
    b = item.base
    data, plan = streams(item, observed, background)
    bins = ResidualBinConfig.from_standardized_domains(b.standardized_domains, K)
    rows = []
    clean: dict[str, FloatArray] = {}
    start = plan["starts"][0]
    end = plan["starts"][-1] + plan["lengths"][-1]
    for mode, x in data.items():
        h = hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
        preds, valid = predict(x, b.present, initial(item), bins, item.baseline_context)
        if mode == "clean":
            clean = preds
        for name, y in preds.items():
            if not np.isfinite(y).all() or y.shape != b.truth.shape:
                raise ValueError("估计无效")
            delta = np.linalg.norm(y - clean[name], axis=1)
            if name not in BATCH and np.any(delta[:start] != 0):
                raise ArithmeticError(f"共同前缀改变: {name}")
            err = np.linalg.norm(y - b.truth, axis=1)
            rows.append(
                dict(
                    dataset=b.dataset,
                    fold=item.fold,
                    trial=item.trial_id,
                    background=background,
                    mode=mode,
                    method=name,
                    crse=float(np.linalg.norm(err)),
                    q95=float(np.percentile(err, 95)),
                    change=float(np.linalg.norm(delta)),
                    post5=float(delta[end : end + 5].mean()),
                    late5=float(delta[-5:].mean()),
                    prefix=float(delta[:start].max()),
                    invalid=valid[name].count(False),
                    reports_sha256=h,
                )
            )
        np.savez_compressed(
            out / f"{item.trial_id}-{background}-{mode}.npz",
            reports=x,
            present=b.present,
            truth=b.truth,
            methods=list(preds),
            estimates=np.stack(list(preds.values())),
            valid=np.array(list(valid.values())),
            plan=json.dumps(plan),
        )
    return rows


def collect(raw: Path, prior: Path, d: str) -> list[tuple[InputScenario, FloatArray]]:
    used = excluded_times(prior, d)
    for part in ("dev", "long", "short"):
        entries = json.loads((prior / "transfer" / f"{d}-{part}" / "manifest.json").read_bytes())["inputs"]
        if len(entries) != {"dev": 5, "long": 32, "short": 48}[part] or any(i["dataset"] != d for i in entries):
            raise ValueError("旧时间清单不完整")
        used = used.union(t for i in entries for t in i["observation_indices"])
    starts, fraction = ((0.16, 0.21, 0.26, 0.31), 0.05) if d == "ibrl" else ((0.20, 0.40, 0.60, 0.80), 0.15)
    cfg = replace(
        config(d, "long"),
        outer_starts=starts,
        outer_fraction=fraction,
        blocks_per_fold=1,
        trial_ids=tuple(range(205000, 205004)),
    )
    items = scenarios_from_data(dataset=d, data_path=raw / d, config=cfg, excluded=used)
    check_blocks(items)
    panel = _load_panel(d, raw / d)[0]
    pairs = []
    for i in items:
        index = i.metadata["observation_indices"]
        sub = panel.take_rounds(index).restrict_workers(i.base.worker_ids)
        if used.intersection(index) or not np.array_equal(sub.present, i.base.present):
            raise ValueError("日期或身份错位")
        c = i.baseline_context
        obs = (sub.values - c.raw_center) / c.raw_scale
        np.testing.assert_allclose(
            np.nanmedian(np.where(sub.present[..., None], obs, np.nan), axis=1), i.base.truth, atol=1e-10
        )
        pairs.append((i, obs))
    return pairs


def run(raw: Path, prior: Path, out: Path, panel: str, jobs: int) -> None:
    global _POOL
    items = collect(raw, prior, panel)
    out = out / panel
    out.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__).with_name(name + ".py") for name in ("stream", "fleet", "transfer")]
    (out / "manifest.json").write_bytes(
        packed(
            dict(
                inputs=[dict(i.metadata) for i, _ in items],
                repeats=REPEATS,
                core=fingerprint(),
                source={p.name: digest(p) for p in files},
                K=K,
            )
        )
    )
    tasks = [(i, r, b, out) for r in range(REPEATS) for i in range(len(items)) for b in BACKGROUNDS]
    rows = []
    _POOL = items
    try:
        with mp.get_context("fork").Pool(jobs) as pool:
            for n, res in enumerate(pool.imap(block, tasks), 1):
                rows.extend(res)
                if n % 12 == 0:
                    print(panel, n, len(tasks), flush=True)
    finally:
        _POOL = []
    write(out / "trials.csv", rows)
    (out / "sha256.json").write_bytes(packed({p.name: digest(p) for p in out.iterdir()}))
    print(panel, "COMPLETE", len(rows), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "prior", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("panel", choices=("ibrl", "bmaq"))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    run(a.raw, a.prior, a.out, a.panel, a.jobs)


if __name__ == "__main__":
    main()
