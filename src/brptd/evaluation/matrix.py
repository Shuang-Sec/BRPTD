"""按固定输入生成五类数值场景、两类 CIBP 和无攻击对照，落盘配对轨迹。"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from brptd.baselines import BASELINE_NAMES, run_baseline
from brptd.experiments.inputs import InputScenario
from brptd.experiments.round_core import FloatArray
from brptd.experiments.runner import run_brptd_trace
from brptd.numeric import ResidualBinConfig
from brptd.robustness import PPCHStages
from brptd.simulation import ATTACKS, CIBP_PAYLOADS, build_attack_scenario, build_cibp_scenario

from .replay import Panel, Trace, classical, frozen, replay

Doc = dict[str, Any]
K = 8192


@dataclass(frozen=True)
class Case:
    attack: str
    pct: int


def cases(suite: str) -> tuple[Case, ...]:
    attacks = {"main": ATTACKS, "cibp": CIBP_PAYLOADS}[suite]
    return (Case("clean", 0), *(Case(a, p) for a in attacks for p in (10, 20, 30, 40, 50)))


def check_blocks(items: tuple[InputScenario, ...]) -> None:
    """传感器时间块不得共享时间点。股票以代码为单位，不宣称采集日期独立。"""
    seen: set[int] = set()
    for item in items:
        if item.base.dataset == "stock":
            continue
        indices = item.metadata["observation_indices"]
        if len(set(indices)) != item.base.round_count or seen.intersection(indices):
            raise ValueError("评估时间重叠或长度错误")
        seen.update(indices)


def initial(item: InputScenario) -> FloatArray:
    if item.initial_reference is not None:
        return item.initial_reference.copy()
    return np.clip(np.zeros(item.base.dimension), *np.asarray(item.base.standardized_domains).T)


def reports_for(item: InputScenario, case: Case, count: int) -> FloatArray:
    """一次生成后共用，避免随基线切换而暗中改变测量。"""
    base = item.base
    if case.attack == "clean":
        return base.honest_reports
    if case.attack in CIBP_PAYLOADS:
        return build_cibp_scenario(base, case.attack, count).reports
    if case.attack == "fang":
        return run_brptd_trace(
            base=base,
            attack="fang",
            malicious_count=count,
            trial_id=item.trial_id,
            fold=item.fold,
            block=item.block,
            proof_mode="contract",
            bin_count=K,
            ppch_config=frozen(base.dataset),
            initial_reference_override=initial(item),
        ).reports
    return build_attack_scenario(base, case.attack, count).reports


def result(
    truth: FloatArray,
    estimates: FloatArray,
    valid: list[bool],
    burst: int,
    trace: Trace | None = None,
    *,
    keep_nodes: bool = False,
) -> Doc:
    """保留全程与爆发段逐轮误差，无效轮沿用估计的误差仍计入。"""
    errors = np.linalg.norm(estimates - truth, axis=1)
    doc: Doc = {
        "crse": float(np.linalg.norm(errors)),
        "errors": errors.tolist(),
        "valid": valid,
        "burst_crse": float(np.linalg.norm(errors[burst:])) if burst else None,
        "rmse": float(np.linalg.norm(errors) / math.sqrt(truth.size)),
        "estimates": estimates.tolist(),
    }
    if trace:
        doc["rounds"] = trace.rounds
        if keep_nodes:
            doc["nodes"] = trace.nodes
    return doc


def evaluate(item: InputScenario, case: Case) -> Doc:
    base = item.base
    n_bad = (case.pct * base.worker_count + 50) // 100
    bad = base.malicious_mask(n_bad)
    reports = reports_for(item, case, n_bad)
    x0 = initial(item)
    burst = 5 if case.attack in CIBP_PAYLOADS else 0
    cfg = frozen(base.dataset)
    bins = ResidualBinConfig.from_standardized_domains(base.standardized_domains, K)
    p = Panel(reports, base.present, bins)
    methods: Doc = {}
    for key, y in classical(reports, base.present, x0).items():
        methods[key] = result(base.truth, y, [bool(x.any()) for x in base.present], burst)
    for name in BASELINE_NAMES:
        ext = run_baseline(name, reports, base.present, x0, context=item.baseline_context)
        methods[name] = result(base.truth, ext.estimates, list(ext.valid_updates), burst)

    def record(name: str, trace: Trace) -> None:
        methods[name] = result(
            base.truth,
            trace.estimates,
            [bool(r["valid"]) for r in trace.rounds],
            burst,
            trace,
            keep_nodes=name == "C1H1S1",
        )

    for cook, hampel, history in itertools.product([False, True], repeat=3):
        arm = f"C{int(cook)}H{int(hampel)}S{int(history)}"
        record(arm, replay(p, x0, bad, cfg, stages=PPCHStages(cook, hampel, history)))
    record("no_memory", replay(p, x0, bad, cfg, stages=PPCHStages(history=False, leverage=False)))
    record("exact", replay(p, x0, bad, cfg, exact_scores=True))
    record("unchecked", replay(p, x0, bad, cfg, verify=False))
    if methods["unchecked"]["estimates"] != methods["C1H1S1"]["estimates"]:
        raise ArithmeticError("一致声明开关改变了数值轨迹")
    if not np.allclose(methods["C0H0S0"]["estimates"], methods["mean"]["estimates"], atol=1e-12, rtol=1e-12):
        raise ArithmeticError("全关闭与对照均值不一致")
    if burst:
        cover = Panel(base.honest_reports, base.present, bins)
        for verify, label in ((True, "reject_false"), (False, "accept_false")):
            record(label, replay(p, x0, bad, cfg, verify=verify, cover=cover, start=burst))
            record(
                label + "_mean",
                replay(
                    p, x0, bad, cfg, verify=verify, cover=cover, start=burst, stages=PPCHStages(False, False, False)
                ),
            )
    return {
        "trial": item.trial_id,
        "dataset": base.dataset,
        "fold": item.fold,
        "block": item.block,
        "n": base.worker_count,
        "m": base.dimension,
        "t": base.round_count,
        "n_bad": n_bad,
        "case": asdict(case),
        "K": K,
        "delta": bins.delta_bin,
        "max": bins.err_max,
        "initial": x0.tolist(),
        "truth": base.truth.tolist(),
        "methods": methods,
        "reports_sha256": hashlib.sha256(reports.astype("<f8", copy=False).tobytes()).hexdigest(),
    }


def packed(doc: Doc) -> bytes:
    return json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def write_case(item: InputScenario, case: Case, output: Path) -> Path:
    """临时文件写完后原子替换。恢复运行时拒绝无法解压或内容不匹配的记录。"""
    dest = output / f"{item.trial_id}-{case.attack}-{case.pct:02d}.json.gz"
    if dest.exists():
        doc = json.loads(gzip.decompress(dest.read_bytes()))
        if doc["trial"] != item.trial_id or doc["case"] != asdict(case) or doc["dataset"] != item.base.dataset:
            raise ValueError("留存记录与输入不符")
        return dest
    tmp = dest.with_suffix(".pending")
    tmp.write_bytes(gzip.compress(packed(evaluate(item, case)), compresslevel=3, mtime=0))
    tmp.replace(dest)
    return dest
