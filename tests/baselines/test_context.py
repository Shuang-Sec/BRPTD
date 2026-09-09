"""公开基线上下文的时间边界和不可变性回归。"""

import pickle
from collections.abc import MutableMapping
from dataclasses import replace
from datetime import datetime, timedelta
from typing import cast

import numpy as np
import pytest

from brptd.baselines.context import BaselineContext
from brptd.baselines.contracts import BaselineError


def make_context() -> BaselineContext:
    start = datetime(2020, 1, 1)
    return BaselineContext(
        dataset="ibrl",
        features=("a", "b"),
        worker_ids=("w0", "w1"),
        timestamps=(start + timedelta(hours=3), start + timedelta(hours=4)),
        training_timestamps=(start, start + timedelta(hours=1)),
        training_reports=np.ones((2, 2, 2)),
        training_present=np.ones((2, 2), dtype=bool),
        training_synthetic_reports=np.ones((2, 2, 2)),
        raw_center=np.array([10.0, 20.0]),
        raw_scale=np.array([2.0, 4.0]),
        standardized_domains=((-5.0, 10.0), (-5.0, 10.0)),
        seed=7,
    )


def test_context_copies_and_freezes_training_arrays() -> None:
    context = make_context()
    with pytest.raises(ValueError):
        context.training_reports[0, 0, 0] = 99
    with pytest.raises(TypeError):
        cast(MutableMapping[str, object], context.assets)["hidden"] = object()
    np.testing.assert_array_equal(context.to_raw(np.array([1.0, 2.0])), [12.0, 28.0])


def test_context_rejects_training_or_history_from_evaluation() -> None:
    context = make_context()
    with pytest.raises(BaselineError, match="训练"):
        replace(context, training_timestamps=context.timestamps)
    with pytest.raises(BaselineError, match="历史"):
        replace(
            context,
            history_timestamps=context.timestamps,
            history_reports=np.ones((2, 2, 2)),
            history_present=np.ones((2, 2), dtype=bool),
        )


def test_context_checks_mask_shapes_and_domains() -> None:
    context = make_context()
    with pytest.raises(BaselineError):
        replace(context, training_present=np.ones((1, 2), dtype=bool))
    with pytest.raises(BaselineError):
        replace(context, raw_scale=np.zeros(2))
    with pytest.raises(BaselineError):
        replace(context, standardized_domains=((0.0, 0.0), (0.0, 1.0)))


def test_context_fingerprint_excludes_evaluation_and_runtime_assets() -> None:
    context = make_context()
    later = tuple(item + timedelta(days=1) for item in context.timestamps)
    changed = replace(context, timestamps=later, assets={"model": object()})
    assert context.training_fingerprint() == changed.training_fingerprint()
    assert context.training_fingerprint() != replace(context, seed=8).training_fingerprint()


def test_context_can_cross_process_boundary_without_losing_freeze() -> None:
    context = make_context()
    loaded = pickle.loads(pickle.dumps(context))
    assert loaded.training_fingerprint() == context.training_fingerprint()
    assert not loaded.training_reports.flags.writeable
