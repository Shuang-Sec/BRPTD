"""复验沿用原时间块，不将重复生成的噪声当作更多时间折。"""

import pytest

from brptd.experiments.runner import ExperimentConfig
from brptd.replication import design


@pytest.mark.parametrize("dataset", ["ibrl", "bmaq"])
def test_repeats_have_disjoint_seeds_but_the_same_folds(dataset: str) -> None:
    base = ExperimentConfig()
    used = set(base.trial_ids)
    for rep in range(1, 5):
        config = design(dataset, rep)
        assert len(config.trial_ids) == len(set(config.trial_ids)) == len(base.trial_ids)
        assert used.isdisjoint(config.trial_ids)
        used.update(config.trial_ids)
        assert (config.outer_starts, config.outer_fraction) == (base.outer_starts, base.outer_fraction)
        assert config.block_length == 100
    with pytest.raises(ValueError):
        design(dataset, 0)


def test_stock_has_no_hundred_round_panel() -> None:
    with pytest.raises(ValueError):
        design("stock", 1)
