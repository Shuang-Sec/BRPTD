"""在配对归档中验证每块首个爆发轮两类样本，逐项接入真实原生证明。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from brptd.analysis import write
from brptd.evaluation.matrix import Case, K, initial, reports_for
from brptd.evaluation.replay import Panel, frozen, replay
from brptd.experiments.inputs import scenarios_from_data
from brptd.experiments.round_core import FloatArray
from brptd.experiments.runner import ExperimentConfig
from brptd.numeric import ResidualBinConfig, encode
from brptd.proofs import (
    ProofVerificationError,
    ResidualBinProof,
    build_proof_context,
    encrypt_measurements,
    prove_residual_bin,
    verify_residual_bin_submission,
)
from brptd.simulation import CIBP_PAYLOADS


def validate(
    x: FloatArray, cover: FloatArray, reference: FloatArray, bins: ResidualBinConfig, key: bytes, context_id: str
) -> dict[str, int]:
    mask = np.ones((1, 2), dtype=bool)
    p = Panel(np.stack((x, cover))[None, :, :], mask, bins)
    _, _, labels = p.scores(0, reference)
    correct = int(labels[0])
    claimed = min(int(labels[1]), correct - 1) if correct else 0
    truth = tuple(encode(float(v)) for v in reference)
    ctx = build_proof_context(
        task="paired-sampling",
        dataset=context_id,
        worker="sample",
        round_id=6,
        truths=truth,
        etas=bins.etas,
        measurement_domains=bins.domains,
        delta_bin=bins.delta_bin,
        public_key=key,
    )
    batch = encrypt_measurements(tuple(encode(float(v)) for v in x), key)
    params = (truth, bins.etas, bins.domains, bins.delta_bin, key, ctx)
    proof = prove_residual_bin(batch, *params)
    accepted = verify_residual_bin_submission(proof, batch.ciphertexts, *params)
    packet = proof.payload
    if (
        not packet.startswith(b"BRPTDBP1")
        or accepted.label != correct
        or int.from_bytes(packet[12:20], "little") != correct
    ):
        raise ValueError("原生分箱与评估分箱不符")
    rejected = 0
    if claimed != correct:
        # 对同一份报文仅改变声明，保持密文及其余证明字节不变。
        control = ResidualBinProof(packet[:12] + claimed.to_bytes(8, "little") + packet[20:])
        try:
            verify_residual_bin_submission(control, batch.ciphertexts, *params)
        except ProofVerificationError:
            rejected = 1
        else:
            raise ValueError("错误声明被接收")
    return {"accepted": 1, "changed": int(claimed != correct), "rejected": rejected, "packet_bytes": len(packet)}


def sample(data: Path, root: Path, dataset: str) -> list[dict[str, Any]]:
    """固定 30% 组，先匹配归档报告摘要和估计轨迹，再对第六轮首个在场样本生成证明。"""
    length = 16 if dataset == "stock" else 15
    cfg = ExperimentConfig(block_length=length, proof_mode="contract", ppch_config=frozen(dataset))
    items = scenarios_from_data(dataset=dataset, data_path=data / dataset, config=cfg, rounds=length)
    key = bytes(import_module("brptd_ristretto_backend").generate_demo_keypair(None)[0])
    rows = []
    for item in items:
        base = item.base
        count = (base.worker_count * 30 + 50) // 100
        bad = base.malicious_mask(count)
        bins = ResidualBinConfig.from_standardized_domains(base.standardized_domains, K)
        for payload in CIBP_PAYLOADS:
            path = root / f"cibp-{dataset}" / f"{item.trial_id}-{payload}-30.json.gz"
            doc = json.loads(gzip.decompress(path.read_bytes()))
            reports = reports_for(item, Case(payload, 30), count)
            if hashlib.sha256(reports.astype("<f8", copy=False).tobytes()).hexdigest() != doc["reports_sha256"]:
                raise ValueError("报告摘要不一致")
            result = replay(Panel(reports, base.present, bins), initial(item), bad, frozen(dataset))
            if not np.array_equal(result.estimates, doc["methods"]["C1H1S1"]["estimates"]):
                raise ValueError("估计轨迹不一致")
            for label, mask in (("honest", ~bad), ("biased", bad)):
                pool = np.flatnonzero(mask & base.present[5])
                record: dict[str, Any] = dict(
                    dataset=dataset,
                    payload=payload,
                    trial=item.trial_id,
                    group=label,
                    eligible=len(pool),
                    accepted=0,
                    changed=0,
                    rejected=0,
                    packet_bytes=0,
                )
                if pool.size:
                    i = int(pool[0])
                    record.update(
                        validate(
                            reports[5, i],
                            base.honest_reports[5, i],
                            result.estimates[4],
                            bins,
                            key,
                            f"{dataset}-{item.trial_id}-{payload}-{label}",
                        )
                    )
                rows.append(record)
        print(dataset, item.trial_id, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in ("stock", "ibrl", "bmaq"):
        write(args.out / f"{name}.csv", sample(args.raw, args.matrix, name))
    print("SAMPLES_COMPLETE", flush=True)
