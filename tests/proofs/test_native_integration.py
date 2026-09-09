"""已构建 Ristretto255 扩展的 Python 端到端回归。

该测试在独立解释器中运行，避免 ``test_residual_bin.py`` 的后端 stub 污染真实
扩展导入。未构建扩展时跳过，构建验收命令会强制执行本测试。
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(
    importlib.util.find_spec("brptd_ristretto_backend") is not None,
    "需要先构建 native/ristretto_backend PyO3 扩展",
)
class NativeProofIntegrationTests(unittest.TestCase):
    def test_native_positive_and_public_input_tampering(self) -> None:
        root = Path(__file__).resolve().parents[2]
        script = r"""
import numpy as np

from brptd.experiments.cibp import execute_cibp_scenario, generate_cibp_proof_samples
from brptd.proofs import (
    ProofVerificationError,
    ResidualBinProof,
    build_proof_context,
    verify_residual_bin,
    verify_residual_bin_submission,
)
from brptd.proofs.testing import (
    encrypt_measurements_deterministic,
    generate_test_keypair,
    prove_residual_bin_deterministic,
)
from brptd.simulation import build_base_scenario, build_cibp_scenario, derive_trial_seeds

keypair = generate_test_keypair(seed=20260910)
measurements = (26, 65, 72)
truths = (25, 80, 60)
etas = (4, 1, 1)
domains = ((24, 27), (60, 85), (55, 75))
context = build_proof_context(
    task="native-integration",
    dataset="fixture",
    worker="worker-0",
    round_id=0,
    truths=truths,
    etas=etas,
    measurement_domains=domains,
    delta_bin=8,
    public_key=keypair.public_key,
)
batch = encrypt_measurements_deterministic(measurements, keypair.public_key, seed=20260911)
proof = prove_residual_bin_deterministic(
    batch, truths, etas, domains, 8, keypair.public_key, context, seed=20260912
)
result = verify_residual_bin(proof, truths, etas, domains, 8, keypair.public_key, context)
assert (result.label, result.lower, result.upper, result.proxy) == (3, 24, 31, 31)
bound = verify_residual_bin_submission(
    proof, batch.ciphertexts, truths, etas, domains, 8, keypair.public_key, context
)
assert bound == result
replacement = encrypt_measurements_deterministic((25, 80, 60), keypair.public_key, seed=20260913)
try:
    verify_residual_bin_submission(
        proof, replacement.ciphertexts, truths, etas, domains, 8, keypair.public_key, context
    )
except ProofVerificationError as error:
    assert "ciphertext binding mismatch" in str(error)
else:
    raise AssertionError("replacement ciphertexts were accepted")

for changed in (
    dict(truths=(26, 80, 60)),
    dict(etas=(5, 1, 1)),
    dict(measurement_domains=((23, 27), (60, 85), (55, 75))),
    dict(context=context + b" "),
    dict(public_key=bytes([keypair.public_key[0] ^ 1]) + keypair.public_key[1:]),
):
    arguments = {
        "truths": truths,
        "etas": etas,
        "measurement_domains": domains,
        "delta_bin": 8,
        "public_key": keypair.public_key,
        "context": context,
    }
    arguments.update(changed)
    try:
        verify_residual_bin(proof, **arguments)
    except ProofVerificationError:
        pass
    else:
        raise AssertionError("modified public input was accepted")

tampered = bytearray(proof.payload)
tampered[-1] ^= 1
try:
    verify_residual_bin(ResidualBinProof(bytes(tampered)), truths, etas, domains, 8, keypair.public_key, context)
except ProofVerificationError:
    pass
else:
    raise AssertionError("modified proof bytes were accepted")

rounds = 15
base = build_base_scenario(
    dataset="ibrl",
    worker_ids=tuple(f"w{index}" for index in range(8)),
    truth=np.column_stack((np.linspace(0.0, 1.4, rounds), np.linspace(1.0, 2.4, rounds))),
    present=np.ones((rounds, 8), dtype=np.bool_),
    standardized_domains=((-10.0, 10.0), (-10.0, 10.0)),
    sigma_h=np.array([0.08, 0.12]),
    seeds=derive_trial_seeds("ibrl", 0, 0, 202600),
)
scenario = build_cibp_scenario(base, "cibp_bias", 3)
cibp_run = execute_cibp_scenario(
    scenario=scenario,
    nominal_malicious_ratio=0.3,
    trial_id=202600,
    fold=0,
    block=0,
    proof_mode="sampled",
)
samples = generate_cibp_proof_samples(
    scenario=scenario,
    run=cibp_run,
    trial_id=202600,
    nominal_malicious_ratio=0.3,
)
assert len(samples) == 3
by_type = {sample.sample_type: sample for sample in samples}
assert by_type["honest_positive"].proof_on_status == "accepted"
assert by_type["forged_binding_negative"].proof_on_status == "rejected"
assert by_type["forged_binding_negative"].proof_off_status == "accepted"
assert "ciphertext binding mismatch" in by_type["forged_binding_negative"].failure_reason
assert by_type["consistent_poison_positive"].proof_on_status == "accepted"
"""
        environment = dict(os.environ)
        # Python 源码来自公开包目录，原生扩展由当前解释器的安装环境提供。
        environment["PYTHONPATH"] = str(root / "src")
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(0, completed.returncode, completed.stderr)


if __name__ == "__main__":
    unittest.main()
