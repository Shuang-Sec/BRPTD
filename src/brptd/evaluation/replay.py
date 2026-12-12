"""同一批测量的数值重放。仅用模拟身份生成错报及事后诊断，PP-CH 不接收身份。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from brptd.experiments.round_core import BoolArray, FloatArray, IntArray, weighted_update
from brptd.numeric import ResidualBinConfig, encode
from brptd.robustness import PPCHConfig, PPCHDecision, PPCHStages, PPCHState

Row = dict[str, float | None]


def frozen(dataset: str) -> PPCHConfig:
    """固定公开主方案的参数，各序列不再按测试表现调参。"""
    k, alpha, beta = {"ibrl": (4.5, 1.0, 1.25), "bmaq": (6.0, 1.0, 1.0), "stock": (3.0, 0.7, 1.7)}[dataset]
    return PPCHConfig(cook_k=k, minimum_scale=0.35, window_length=5, decay=0.8, alpha=alpha, beta=beta)


def _encode(values: FloatArray, cfg: ResidualBinConfig) -> IntArray:
    """在安全整数范围内批量量化，接近半整数的输入交还十进制定点实现。"""
    scale = cfg.fixed_point.measurement_scale
    v = values * scale
    if not np.all(np.isfinite(v)) or np.any(np.abs(v) > 2**51):
        raise ValueError("只支持有限且可精确量化的输入")
    rounded = np.rint(v)
    ties = 0.5 - np.abs(v - rounded) <= 4 * np.spacing(np.maximum(1.0, np.abs(v)))
    if ties.any():
        rounded[ties] = [encode(float(x), scale) for x in values[ties]]
    low, high = np.asarray(cfg.domains).T
    if np.any(rounded < low) or np.any(rounded > high):
        raise ValueError("报告或参考值越界")
    return rounded.astype(np.int64)


class Panel:
    """固定密文对应的定点测量。每条重放轨迹按自己的上一轮估计重新分箱。"""

    def __init__(self, reports: FloatArray, present: BoolArray, cfg: ResidualBinConfig):
        if cfg.err_max > 2**52 or cfg.fixed_point.measurement_scale > 2**51:
            raise ValueError("超过批量评估支持的精确整数范围")
        if reports.shape != (*present.shape, len(cfg.domains)) or present.ndim != 2 or present.dtype != np.bool_:
            raise ValueError("报告和出席掩码不匹配")
        self.cfg = cfg
        self.reports = reports
        self.present = present
        self.encoded = np.zeros(reports.shape, dtype=np.int64)
        self.encoded[present] = _encode(reports[present], cfg)
        self.eta = np.array(cfg.etas, dtype=np.int64)

    def proxy(self, labels: IntArray) -> FloatArray:
        return np.asarray(
            np.minimum((labels + 1) * self.cfg.delta_bin - 1, self.cfg.err_max) / self.cfg.normalization_scale
        )

    def scores(self, t: int, ref: FloatArray) -> tuple[FloatArray, FloatArray, IntArray]:
        if ref.shape != (self.reports.shape[2],):
            raise ValueError("参考向量维数不匹配")
        reference = _encode(ref, self.cfg)
        delta = self.encoded[t] - reference
        delta[~self.present[t]] = 0
        err = np.abs(delta) @ self.eta
        labels = err // self.cfg.delta_bin
        proxy = self.proxy(labels)
        proxy[~self.present[t]] = 0
        return err / self.cfg.normalization_scale, proxy, labels


def classical(reports: FloatArray, present: BoolArray, initial: FloatArray) -> dict[str, FloatArray]:
    """按当轮实际出席人数逐维对称截尾，缺席整轮沿用各自上次估计。"""
    traces: dict[str, FloatArray] = {
        k: np.empty((len(reports), len(initial))) for k in ("mean", "median", "trim05", "trim10", "trim20")
    }
    for t, active in enumerate(present):
        if not active.any():
            for trace in traces.values():
                trace[t] = trace[t - 1] if t else initial
            continue
        ordered = np.sort(reports[t, active], axis=0)
        n = len(ordered)
        traces["mean"][t] = ordered.mean(axis=0)
        traces["median"][t] = np.median(ordered, axis=0)
        for pct in (5, 10, 20):
            g = n * pct // 100
            traces[f"trim{pct:02d}"][t] = ordered[g : n - g].mean(axis=0)
    return traces


@dataclass
class Trace:
    estimates: FloatArray
    rounds: list[Row]
    nodes: list[Row]


def _audit(
    bad: BoolArray,
    arrived: BoolArray,
    accepted: BoolArray,
    false: BoolArray,
    scores: FloatArray,
    exact: FloatArray,
    d: PPCHDecision,
    cfg: PPCHConfig,
    maximum: float,
    eligible: bool,
) -> Row:
    """统计互斥的筛除原因，并由诚实报告区间和历史下界核验条件界。"""
    w = np.asarray(d.raw_weights)
    sw = np.asarray(d.sliding_weights)
    survive = np.asarray(d.survivors)
    hampel = np.asarray(d.hampel_weights)
    row: Row = dict(m0=d.stage1_center, s0=d.stage1_scale, m1=d.stage2_center, s1=d.stage2_scale)
    for group, mask in (("h", ~bad), ("b", bad)):
        a = mask & accepted
        s = mask & survive
        for key, cond in (
            ("assigned", mask),
            ("arrived", mask & arrived),
            ("false", mask & false),
            ("verified", a),
            ("cook", a & ~survive),
            ("hampel_zero", s & (hampel == 0)),
            ("partial", s & (hampel > 0) & (hampel < 1)),
            ("history_zero", s & (hampel > 0) & (sw == 0)),
            ("positive", mask & (w > 0)),
        ):
            row[f"{group}_{key}"] = int(cond.sum())
        row[f"{group}_weight"] = float(w[mask].sum())
    honest = accepted & ~bad
    b = int((bad & accepted).sum())
    n = int(accepted.sum())
    h_s = int((survive & ~bad).sum())
    b_s = int((survive & bad).sum())
    row.update(eb_num=float(w[bad] @ exact[bad]), strict_majority=int(n > 2 * b), survivor_majority=int(h_s > b_s))
    # 仅对单侧、完整、经过门控、上端点代理的分支作条件检验。基于真实标签，非事前认证。
    A, C = 0.0, maximum
    if eligible and n > 2 * b:
        R = float(scores[honest].max())
        width = R - float(scores[honest].min())
        scale = max(1.4826 * width, cfg.minimum_scale)
        q = math.sqrt(cfg.cook_k / n) * ((1 - cfg.minimum_leverage) / cfg.minimum_leverage) ** (
            cfg.leverage_exponent / 2
        )
        # 第一层诚实过半即够约束 Cook 上限，第二层另查幸存者条件。
        C = min(maximum, R + scale * (min(q, cfg.hampel_c) if h_s > b_s else q))
        u = float(sw[honest].min())
        keep = max(0, (n + 3) // 4 - b)
        q_min = math.sqrt(cfg.cook_k / n) * ((1 - cfg.maximum_leverage) / cfg.maximum_leverage) ** (
            cfg.leverage_exponent / 2
        )
        if width <= cfg.minimum_scale * min(q_min, cfg.hampel_a):
            keep = n - b
        A = keep * u**cfg.alpha
        row.update(R=R, width=width, u=u, keep=keep)
        if np.any(exact[(w > 0) & bad] > C + 1e-10) or w[~bad].sum() + 1e-10 < A:
            raise ArithmeticError("节点条件界越界")
    row.update(A=A, B=b, C=C)
    return row


def _sum(rows: list[Row], key: str) -> float:
    return sum(float(r[key] or 0) for r in rows)


def _merge(nodes: list[Row], eligible: bool, maximum: float) -> Row:
    row: Row = {k: _sum(nodes, k) for k in nodes[0] if k.startswith(("b_", "h_"))}
    honest, bad = _sum(nodes, "h_weight"), _sum(nodes, "b_weight")
    w = honest + bad
    row.update(
        valid=int(w > 0),
        mu=bad / w if w else None,
        eb=_sum(nodes, "eb_num") / w if w else None,
        no_honest=int(honest == 0),
        mu_bound=None,
        eb_bound=None,
        generic=None,
        same_prior=None,
    )
    if w:
        row["generic"] = maximum * bad / w
    A, B = _sum(nodes, "A"), _sum(nodes, "B")
    if eligible and A > 0:
        mu_bound = B / (A + B)
        cap = max(float(r["C"] or 0) for r in nodes)
        bc = sum(float(r["B"] or 0) * float(r["C"] or 0) for r in nodes)
        bound = min(mu_bound * cap, bc / A)
        if not w or bad / w > mu_bound + 1e-10 or _sum(nodes, "eb_num") / w > bound + 1e-10:
            raise ArithmeticError("全局条件界越界")
        row.update(mu_bound=mu_bound, eb_bound=bound, same_prior=mu_bound * maximum)
    return row


def replay(
    panel: Panel,
    initial: FloatArray,
    bad: BoolArray,
    cfg: PPCHConfig,
    *,
    stages: PPCHStages | None = None,
    groups: IntArray | None = None,
    verify: bool = True,
    cover: Panel | None = None,
    start: int = 5,
    exact_scores: bool = False,
) -> Trace:
    """计算数值契约下的轨迹，关闭验证时照收声明。不能将验证标志作为密码学实测。"""
    t_max, n, m = panel.reports.shape
    if n == 0 or bad.shape != (n,) or bad.dtype != np.bool_:
        raise ValueError("身份掩码无效")
    if groups is None:
        groups = np.zeros(n, dtype=np.int64)
    if (
        groups.shape != (n,)
        or groups.dtype.kind not in "iu"
        or not np.array_equal(np.unique(groups), np.arange(len(np.unique(groups))))
    ):
        raise ValueError("节点编号应是从零开始的连续整数")
    if cover and (exact_scores or cover.cfg != panel.cfg or not np.array_equal(panel.present, cover.present)):
        raise ValueError("错报重放要求同出席、同分箱设置")
    eligible = (
        verify
        and (stages is None or stages == PPCHStages())
        and not exact_scores
        and cfg.lower_tail_strength == 0
        and cfg.hampel_z_max >= cfg.hampel_c
    )
    partitions = [np.flatnonzero(groups == j) for j in range(int(groups.max()) + 1)]
    states = [PPCHState(len(idx), cfg, stages=stages) for idx in partitions]
    ref = initial.copy()
    estimates = np.empty((t_max, m), dtype=np.float64)
    rounds: list[Row] = []
    nodes: list[Row] = []
    maximum = panel.cfg.err_max / panel.cfg.normalization_scale
    for t in range(t_max):
        present = panel.present[t]
        exact, proxy, labels = panel.scores(t, ref)
        false = np.zeros(n, dtype=bool)
        if cover and t >= start:
            false = present & bad & (labels > 0)
            cover_labels = cover.scores(t, ref)[2]
            proxy[false] = panel.proxy(np.minimum(labels[false] - 1, cover_labels[false]))
        accepted = present & ~false if verify else present
        scores = exact if exact_scores else proxy
        weights = np.zeros(n)
        local: list[Row] = []
        for j, (idx, state) in enumerate(zip(partitions, states, strict=True)):
            d = state.update(scores[idx].tolist(), present[idx].tolist(), accepted[idx].tolist())
            weights[idx] = d.raw_weights
            r = _audit(
                bad[idx], present[idx], accepted[idx], false[idx], scores[idx], exact[idx], d, cfg, maximum, eligible
            )
            r.update(t=t + 1, fn=j)
            local.append(r)
        nodes.extend(local)
        row = _merge(local, eligible, maximum)
        row.update(t=t + 1)
        rounds.append(row)
        # 各雾节点只提供未归一化分子和权重和，在全局统一归一化。
        ref = weighted_update(panel.reports[t], present, weights.tolist(), ref)
        estimates[t] = ref
    return Trace(estimates, rounds, nodes)
