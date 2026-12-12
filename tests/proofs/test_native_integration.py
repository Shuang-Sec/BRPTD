"""已构建 Ristretto255 扩展的 Python 端到端回归。

该测试在独立解释器中运行，避免 ``test_residual_bin.py`` 的后端 stub 污染真实
扩展导入。未构建扩展时跳过，构建验收命令会强制执行本测试。
"""

from __future__ import annotations

import csv
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("brptd_ristretto_backend") is not None,
    "需要先构建 native/ristretto_backend PyO3 扩展",
)
class NativeProofIntegrationTests(unittest.TestCase):
    def test_acceptance_csv_preserves_denominator(self) -> None:
        from brptd.proofs.validation import main

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "raw" / "acceptance.csv"
            with patch.object(sys, "argv", ["validation", "--output", str(output), "--repetitions", "1"]):
                main()
            with output.open(encoding="utf-8", newline="") as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual([int(row["M"]) for row in records], [1, 2])
            for row in records:
                self.assertEqual(row["wrong_bin_rejected"], "1")
                self.assertEqual(row["consistent_bias_accepted"], "1")

    def test_native_acceptance_controls(self) -> None:
        from brptd.proofs.validation import validate_public_domains

        results = validate_public_domains(repetitions=2)
        self.assertEqual([row["M"] for row in results], [1, 1, 2, 2])
        for row in results:
            self.assertGreater(row["label"], 0)
            self.assertEqual(row["consistent_bias_accepted"], 1)
            self.assertEqual(row["wrong_bin_rejected"], 1)
            self.assertEqual(row["ciphertext_replacement_rejected"], 1)
            self.assertEqual(row["domain_proof_omission_rejected"], 1)
        with self.assertRaises(ValueError):
            validate_public_domains(repetitions=0)

    def test_report_benchmark_matches_serialized_lengths(self) -> None:
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "micro"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(root / "native/ristretto_backend/benchmark.py"),
                    "--output",
                    str(output),
                    "--dimensions",
                    "1",
                    "3",
                    "--repeats",
                    "2",
                    "--warmup",
                    "1",
                ],
                cwd=root,
                env={**os.environ, "PYTHONPATH": os.pathsep.join((str(root / "src"), os.getenv("PYTHONPATH", "")))},
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with (output / "samples.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            for row in rows:
                count = int(row["M"])
                # (-10,10) 和默认尺度给出 32 位测量域与 64 位残差。
                self.assertEqual(int(row["domain_range_proof_bytes"]), 32 * (9 + 2 * {1: 6, 3: 8}[count]))
                self.assertEqual(int(row["residual_range_proof_bytes"]), 32 * (9 + 2 * {1: 9, 3: 10}[count]))
                self.assertEqual(int(row["packet_bytes"]), 28 + 64 * count + int(row["proof_bytes"]))
                self.assertGreater(int(row["prove_ns"]), 0)
                self.assertGreater(int(row["verify_ns"]), 0)
            with (output / "summary.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual([int(row["M"]) for row in csv.DictReader(stream)], [1, 3])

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
        # 保留本次构建的隔离 wheel 路径，避免子进程退回系统中的旧扩展。
        environment["PYTHONPATH"] = os.pathsep.join(
            path for path in (str(root / "src"), environment.get("PYTHONPATH")) if path
        )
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
