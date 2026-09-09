"""七项公开外部基线的注册表与统一调度入口。"""

from __future__ import annotations

from collections.abc import Callable

import numpy.typing as npt

from .context import BaselineContext
from .contracts import BaselineError, BaselineTrace, BoolArray, FloatArray, validate_inputs
from .iptd import run_iptd
from .methods import run_blind, run_eptd, run_opttf, run_rctd, run_tdadp
from .tgtd import run_tgtd

BASELINE_NAMES = ("opttf", "tdadp", "eptd", "blind", "rctd", "tgtd", "iptd")
CONTEXT_BASELINE_NAMES = ("tgtd",)

BaselineMethod = Callable[[FloatArray, BoolArray, FloatArray], BaselineTrace]
_METHODS: dict[str, BaselineMethod] = {
    "opttf": run_opttf,
    "tdadp": run_tdadp,
    "eptd": run_eptd,
    "blind": run_blind,
    "rctd": run_rctd,
    "iptd": run_iptd,
}


def run_baseline(
    name: str,
    reports: npt.ArrayLike,
    present: npt.ArrayLike,
    initial_reference: npt.ArrayLike,
    *,
    context: BaselineContext | None = None,
) -> BaselineTrace:
    """按名称运行基线，TGTD 通过公开上下文获取身份、时刻和分组参数。

    IP-TD 只使用传入报告的因果前缀，训练与历史上下文不进入距离计算。
    各方法保留自身权重语义；BLIND 和 TGTD 返回的轮权重为 None。
    """

    if name not in BASELINE_NAMES:
        raise BaselineError(f"未知基线：{name}")
    if name in CONTEXT_BASELINE_NAMES and not isinstance(context, BaselineContext):
        raise BaselineError(f"基线 {name} 需要 BaselineContext，请通过 context 提供公开上下文")
    report_array, present_array, reference_array = validate_inputs(reports, present, initial_reference)
    if name == "tgtd":
        assert context is not None
        return run_tgtd(report_array, present_array, reference_array, context=context)
    return _METHODS[name](report_array, present_array, reference_array)
