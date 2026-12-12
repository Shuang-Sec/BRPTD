"""用真实扩展逐条测量核心证明，保留原始纳秒和序列化字节数。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

from brptd.numeric import ResidualBinConfig, compute_residual_bin, encode, exact_residual
from brptd.proofs import build_proof_context, encrypt_measurements, prove_residual_bin, verify_residual_bin_submission

DEFAULT_DIMENSIONS = (1, 2, 3, 4, 8, 10, 16, 32)
TIMERS = ("encrypt", "prove", "verify")


def _measure(m: int, trial: int, key: bytes) -> dict[str, int]:
    # 固定公开负载，真实加密和证明均由后端获取新随机数。计时不含构造配置和真值。
    config = ResidualBinConfig.from_standardized_domains([(-10, 10)] * m, bin_count=8192)
    truths = (0,) * m
    measurements = tuple(encode((index % 7 - 3) / 10) for index in range(m))
    expected = compute_residual_bin(exact_residual(measurements, truths, config), config)
    context = build_proof_context(
        task="proof-benchmark",
        dataset="synthetic",
        worker="worker",
        round_id=trial,
        truths=truths,
        etas=config.etas,
        measurement_domains=config.domains,
        delta_bin=config.delta_bin,
        public_key=key,
    )
    parameters = (truths, config.etas, config.domains, config.delta_bin, key, context)
    start = perf_counter_ns()
    batch = encrypt_measurements(measurements, key)
    encrypted = perf_counter_ns()
    proof = prove_residual_bin(batch, *parameters)
    proved = perf_counter_ns()
    verified = verify_residual_bin_submission(proof, batch.ciphertexts, *parameters)
    finished = perf_counter_ns()
    if (verified.label, verified.lower, verified.upper, verified.proxy) != (
        expected.label,
        expected.lo,
        expected.hi,
        expected.hi,
    ):
        raise ValueError("后端与定点残差契约不一致")
    backend = import_module("brptd_ristretto_backend")
    fields = dict(backend.inspect_residual_bin_report(proof.payload))
    parts = {name: int(value) for name, value in fields.items() if name.endswith("_bytes")}
    proof_bytes = sum(
        parts[name]
        for name in (
            "residual_commitment_bytes",
            "composed_proof_bytes",
            "domain_range_proof_bytes",
            "residual_range_proof_bytes",
        )
    )
    if not (
        len(proof.payload) == parts["packet_bytes"] == parts["header_bytes"] + parts["ciphertext_bytes"] + proof_bytes
    ):
        raise ValueError("核心报告字节数无法对账")
    # 此固定负载的两组位宽分别是 32、64，聚合长度向上补齐到 2 的幂。
    domain_depth = 5 + (2 * m - 1).bit_length()
    residual_depth = 6 + (4 * m + 1).bit_length()
    if (
        parts["domain_range_proof_bytes"] != 32 * (9 + 2 * domain_depth)
        or parts["residual_range_proof_bytes"] != 32 * (9 + 2 * residual_depth)
        or parts["residual_commitment_bytes"] != 64 * m
        or parts["composed_proof_bytes"] != 32 * (6 * m + 1)
        or parts["ciphertext_bytes"] != 64 * m
        or parts["header_bytes"] != 28
    ):
        raise ValueError("实测报文分量与当前固定负载的理论公式不一致")
    return {
        "M": m,
        "trial": trial,
        "K": config.bin_count,
        "delta_bin": config.delta_bin,
        "encrypt_ns": encrypted - start,
        "prove_ns": proved - encrypted,
        "verify_ns": finished - proved,
        "proof_bytes": proof_bytes,
        **parts,
    }


def _summary(rows: list[dict[str, int]]) -> dict[str, int | float]:
    summary: dict[str, int | float] = {"M": rows[0]["M"], "n": len(rows)}
    for timer in TIMERS:
        values = sorted(row[f"{timer}_ns"] / 1_000_000 for row in rows)
        summary[f"{timer}_mean_ms"] = statistics.mean(values)
        summary[f"{timer}_median_ms"] = statistics.median(values)
        summary[f"{timer}_p95_ms"] = values[math.ceil(0.95 * len(values)) - 1]
    for field, value in rows[0].items():
        if field.endswith("_bytes") or field in ("K", "delta_bin"):
            if any(row[field] != value for row in rows):
                raise ValueError(f"相同维度的 {field} 不一致")
            summary[field] = value
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dimensions", type=int, nargs="+", default=DEFAULT_DIMENSIONS)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or min(args.dimensions) < 1:
        parser.error("维度和重复次数应为正数，预热次数不能为负")
    if len(set(args.dimensions)) != len(args.dimensions):
        parser.error("维度不能重复")
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=False)
    backend = import_module("brptd_ristretto_backend")
    key = bytes(backend.generate_demo_keypair(None)[0])
    samples: list[dict[str, int]] = []
    summaries: list[dict[str, int | float]] = []
    for m in args.dimensions:
        for trial in range(args.warmup):
            _measure(m, trial, key)
        rows = [_measure(m, trial + args.warmup, key) for trial in range(args.repeats)]
        samples.extend(rows)
        summaries.append(_summary(rows))
        print(f"M={m}，已校验 {len(rows)} 份计时报告", flush=True)
    for name, records in (("samples", samples), ("summary", summaries)):
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    sources = [Path(__file__), Path(__file__).with_name("src") / "lib.rs", Path(__file__).with_name("Cargo.lock")]
    metadata = {
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "os": platform.system(),
        "dimensions": args.dimensions,
        "warmup_per_dimension": args.warmup,
        "samples_per_dimension": args.repeats,
        "p95": "nearest rank",
        "clock": "perf_counter_ns",
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "includes": "Python API, OS randomness, both range proofs, representation/OR, ciphertext binding",
        "excludes": "setup, context creation, BLS, network, screening, aggregation, threshold decryption, BSGS",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
