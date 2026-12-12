"""使用公开合成测量验证协议的接收与拒绝条件，全程在本地内存运行。"""

from __future__ import annotations

import argparse
import csv
from importlib import import_module
from pathlib import Path

from brptd.numeric import ResidualBinConfig, compute_residual_bin, encode, exact_residual
from brptd.proofs import (
    ProofVerificationError,
    ResidualBinProof,
    build_proof_context,
    encrypt_measurements,
    prove_residual_bin,
    verify_residual_bin_submission,
)


def _case(m: int, trial: int, key: bytes) -> dict[str, int]:
    domains = ((-10, 10), (20, 40))[:m]
    config = ResidualBinConfig.from_standardized_domains(domains, etas=(2, 3)[:m], bin_count=8192)
    truths = (encode(0), encode(30))[:m]
    # 四种域内偏差覆盖两侧端点和内部值，保证正确标签严格大于零。
    shift = (-10, -1, 1, 10)[trial % 4]
    measurements = (encode(shift), encode(30 - shift))[:m]
    expected = compute_residual_bin(exact_residual(measurements, truths, config), config)
    context = build_proof_context(
        task="domain-acceptance",
        dataset=f"synthetic-{m}d",
        worker="worker",
        round_id=trial,
        truths=truths,
        etas=config.etas,
        measurement_domains=config.domains,
        delta_bin=config.delta_bin,
        public_key=key,
    )
    batch = encrypt_measurements(measurements, key)
    params = (truths, config.etas, config.domains, config.delta_bin, key, context)
    proof = prove_residual_bin(batch, *params)
    verified = verify_residual_bin_submission(proof, batch.ciphertexts, *params)
    if (verified.label, verified.lower, verified.upper) != (expected.label, expected.lo, expected.hi):
        raise AssertionError("正确偏报的已验证区间与定点结果不符")

    # 按 BRPTDBP1 固定头部与后端解析的分段长度构造独立负对照。
    packet = proof.payload
    meta = dict(import_module("brptd_ristretto_backend").inspect_residual_bin_report(packet))
    if not packet.startswith(b"BRPTDBP1") or meta["header_bytes"] != 28 or verified.label == 0:
        raise AssertionError("固定报文格式或对照条件发生变化")
    wrong_bin = packet[:12] + bytes(8) + packet[20:]
    end = len(packet) - meta["residual_range_proof_bytes"]
    start = end - meta["domain_range_proof_bytes"]
    omitted = packet[:20] + bytes(4) + packet[24:start] + packet[end:]
    replacement = encrypt_measurements(truths, key)
    row = {
        "M": m,
        "trial": trial,
        "shift": shift,
        "label": verified.label,
        "consistent_bias_accepted": 1,
    }
    for name, candidate, submitted in (
        ("wrong_bin", wrong_bin, batch.ciphertexts),
        ("ciphertext_replacement", packet, replacement.ciphertexts),
        ("domain_proof_omission", omitted, batch.ciphertexts),
    ):
        try:
            verify_residual_bin_submission(ResidualBinProof(candidate), submitted, *params)
        except ProofVerificationError as error:
            if name == "ciphertext_replacement" and error.reason != "ciphertext binding mismatch":
                raise AssertionError("密文替换未在外部绑定步骤被拒绝") from error
            row[f"{name}_rejected"] = 1
        else:
            raise AssertionError(f"负对照意外通过，类型为 {name}")
    return row


def validate_public_domains(*, repetitions: int = 32) -> list[dict[str, int]]:
    """每份新随机证明对应一个正对照和三个负对照。"""

    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    key = bytes(import_module("brptd_ristretto_backend").generate_demo_keypair(None)[0])
    return [_case(m, trial, key) for m in (1, 2) for trial in range(repetitions)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=32)
    args = parser.parse_args()
    rows = validate_public_domains(repetitions=args.repetitions)
    output: Path = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已验证 {len(rows)} 份独立证明及每份对应的三个负对照")


if __name__ == "__main__":
    main()
