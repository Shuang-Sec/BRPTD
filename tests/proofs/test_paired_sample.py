"""在与配对实验相同的确定性输入和初值上核实分箱与原生接口一致。"""

from importlib import import_module

import numpy as np
import pytest

from brptd.numeric import ResidualBinConfig
from brptd.proofs.paired_sample import validate


@pytest.mark.parametrize("value", [0.0, 1.75])
def test_sample_matches_proxy_and_zero_eligibility(value: float) -> None:
    pytest.importorskip("brptd_ristretto_backend")
    key = bytes(import_module("brptd_ristretto_backend").generate_demo_keypair(None)[0])
    cfg = ResidualBinConfig.from_standardized_domains([(-3, 3)], 8192)
    row = validate(np.array([value]), np.zeros(1), np.zeros(1), cfg, key, "test")
    assert row["accepted"] == 1
    assert row["changed"] == int(value != 0)
    assert row["rejected"] == row["changed"]
    assert row["packet_bytes"] > 0
