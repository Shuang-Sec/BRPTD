"""跨节点成对比较。扩容只复用出勤轨迹，独立生成测量误差。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from brptd.evaluation.replay import Panel, Row, frozen, replay
from brptd.experiments.round_core import BoolArray, FloatArray, IntArray
from brptd.numeric import ResidualBinConfig
from brptd.simulation import BaseScenario, build_attack_scenario, build_base_scenario, stable_seed

POLICIES = ("spread", "random", "concentrated")
ROUND_KEYS = ("valid", "mu", "eb", "mu_bound", "eb_bound", "generic", "same_prior", "no_honest", "h_weight", "b_weight")
NODE_KEYS = (
    "h_assigned",
    "b_assigned",
    "h_arrived",
    "b_arrived",
    "h_verified",
    "b_verified",
    "h_cook",
    "b_cook",
    "h_hampel_zero",
    "b_hampel_zero",
    "h_partial",
    "b_partial",
    "h_history_zero",
    "b_history_zero",
    "h_positive",
    "b_positive",
    "h_weight",
    "b_weight",
    "m0",
    "s0",
    "m1",
    "s1",
    "A",
    "B",
    "C",
    "R",
    "width",
    "u",
    "keep",
    "eb_num",
)


@dataclass(frozen=True)
class Spec:
    n: int
    fns: int
    attack: str
    pct: int


def plan() -> tuple[Spec, ...]:
    """规模主网格、200 人高密度比例网格和 1000 人集中情形。"""
    out = []
    for n in (50, 200, 500, 1000):
        for fns in sorted({5, n // 50}):
            out.append(Spec(n, fns, "clean", 0))
            for attack in ("bias", "drift"):
                ratios = (10, 20, 25, 30, 40, 45, 50, 55) if n == 200 or (n == 1000 and fns == 20) else (10, 30, 50)
                out.extend(Spec(n, fns, attack, pct) for pct in ratios)
    return tuple(out)


def expand(base: BaseScenario, n: int) -> BaseScenario:
    """按独立随机排列逐批复用出勤列。新工人之间的测量噪声独立，保留真实缺席的相关性。"""
    if n == base.worker_count:
        return base
    rng = np.random.default_rng(stable_seed("presence", base.seeds.identity_seed, n))
    size = base.worker_count
    workers = np.concatenate([rng.permutation(size) for _ in range((n + size - 1) // size)])[:n]
    return build_base_scenario(
        dataset=base.dataset,
        worker_ids=[f"sim{i}" for i in range(n)],
        truth=base.truth,
        present=base.present[:, workers],
        standardized_domains=base.standardized_domains,
        sigma_h=base.sigma_h,
        seeds=base.seeds,
    )


def layout(bad: BoolArray, fns: int, policy: str, seed: int) -> IntArray:
    """每节点名额相同。随机分配与身份无关，集中时优先填满一个节点。"""
    n = len(bad)
    if fns < 1 or n % fns or policy not in POLICIES:
        raise ValueError("未知分配方式或节点容量不能整除")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    if policy == "random":
        return order % fns
    rank = np.concatenate((order[bad[order]], order[~bad[order]]))
    groups = np.empty(n, dtype=np.int64)
    if policy == "spread":
        groups[rank] = np.arange(n) % fns
    else:
        groups[rank] = np.arange(n) // (n // fns)
    return groups


def _columns(rows: list[Row], keys: tuple[str, ...]) -> FloatArray:
    return np.asarray([[r.get(k) for k in keys] for r in rows], dtype=np.float64)


def trial(base: BaseScenario, spec: Spec, folder: Path) -> Path:
    """节点编号与每轮指标均落盘，逐轮误差按统一估计时刻复算。"""
    if base.worker_count != spec.n:
        raise ValueError("工人数量不匹配")
    name = f"n{spec.n}-j{spec.fns}-{spec.attack}-{spec.pct:02d}.npz"
    path = folder / name
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if not np.array_equal(old["truth"], base.truth) or old["nodes"].shape[2] != spec.fns:
                raise ValueError("归档与当前输入不符")
        return path
    count = (spec.n * spec.pct + 50) // 100
    bad = base.malicious_mask(count)
    x = build_attack_scenario(base, spec.attack, count).reports if count else base.honest_reports
    p = Panel(x, base.present, ResidualBinConfig.from_standardized_domains(base.standardized_domains, 8192))
    x0 = np.clip(np.zeros(base.dimension), *np.asarray(base.standardized_domains).T)
    seed = stable_seed("layout", base.seeds.identity_seed, spec.n, spec.fns)
    groups = [layout(bad, spec.fns, policy, seed) for policy in POLICIES]
    estimates = []
    rounds = []
    nodes = []
    for assignment in groups:
        z = replay(p, x0, bad, frozen(base.dataset), groups=assignment)
        estimates.append(z.estimates)
        rounds.append(_columns(z.rounds, ROUND_KEYS))
        nodes.append(_columns(z.nodes, NODE_KEYS).reshape(base.round_count, spec.fns, -1))
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(
        tmp,
        truth=base.truth,
        groups=groups,
        policies=POLICIES,
        malicious=bad,
        estimates=estimates,
        rounds=rounds,
        nodes=nodes,
        round_keys=ROUND_KEYS,
        node_keys=NODE_KEYS,
    )
    tmp.replace(path)
    return path
