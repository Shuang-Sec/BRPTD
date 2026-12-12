"""多雾节点、真实加密和门限合成的单进程计时，网络与持久化不在范围内。

full 逐份生成并核验原生证明。no_zk 是同负载下单独测其余组件的基准，
使用工人声明的分箱，不提供残差核验保证。两种模式均使用真实 BLS 签名。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import struct
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns as now
from typing import Any

from brptd.costs.group import Committee, SignedSearch, combine, weighted
from brptd.numeric import FixedPointConfig, ResidualBinConfig, compute_residual_bin, exact_residual
from brptd.proofs import (
    ResidualBinProof,
    build_proof_context,
    encrypt_measurements,
    prove_residual_bin,
    verify_residual_bin_submission,
)
from brptd.robustness import PPCHState

FX = 1000
FW = 1000
DOMAIN = 2
HEADER = struct.Struct(">IIQ")


class Signers:
    """按报告分别签名和验签。Charm 在一个进程中共用一个配对群实例。"""

    def __init__(self, n: int) -> None:
        self.group = import_module("charm.toolbox.pairinggroup").PairingGroup("MNT224")
        self.scheme = import_module("charm.schemes.pksig.pksig_bls04").BLS01(self.group)
        self.keys = [self.scheme.keygen() for _ in range(n)]

    def sign(self, index: int, packet: bytes) -> bytes:
        digest = hashlib.sha256(packet).hexdigest()
        return bytes(self.group.serialize(self.scheme.sign(self.keys[index][1]["x"], digest)))

    def verify(self, index: int, packet: bytes, sig: bytes) -> bool:
        digest = hashlib.sha256(packet).hexdigest()
        return bool(self.scheme.verify(self.keys[index][0], self.group.deserialize(sig), digest))


def _signature_message(context: bytes, packet: bytes) -> bytes:
    return b"BRPTD/worker/v1" + hashlib.sha256(context).digest() + packet


def _integer(x: float) -> int:
    return (1 if x >= 0 else -1) * int(abs(x) + 0.5)


class Experiment:
    """顺序模拟全部参与角色，各 FN 独立维护历史，按未局部归一的权重汇总。"""

    def __init__(self, n: int, m: int, f: int, mode: str) -> None:
        if mode not in ("no_zk", "full") or m < 1 or f < 2 or n % f != 0 or n < f:
            raise ValueError("参数要求 M>0、N 可被 FN 数整除且至少 2 个 FN")
        self.mode, self.n, self.m, self.f = mode, n, m, f
        self.q = 3 if f >= 4 else 2
        self.members = 5 if f >= 4 else 3
        start = now()
        self.committee = Committee(self.q, self.members)
        self.pk = self.committee.public_key
        key_end = now()
        self.ring = Signers(n + f)
        sign_end = now()
        self.config = ResidualBinConfig.from_standardized_domains(
            [(-DOMAIN, DOMAIN)] * m, bin_count=8192, fixed_point=FixedPointConfig(measurement_scale=FX)
        )
        self.states = [PPCHState(n // f) for _ in range(f)]
        self.reference = (0,) * m
        start_table = now()
        self.bsgs = SignedSearch(DOMAIN * FX * FW * n)
        self.setup = dict(
            setup_ns=now() - start,
            key_share_ns=key_end - start,
            signature_key_ns=sign_end - key_end,
            table_ns=now() - start_table,
            bound=self.bsgs.bound,
            table_entries=self.bsgs.width,
        )

    def context(self, uid: int, t: int) -> bytes:
        return build_proof_context(
            task="round-costs",
            dataset="synthetic",
            worker=str(uid),
            round_id=t,
            truths=self.reference,
            etas=self.config.etas,
            measurement_domains=self.config.domains,
            delta_bin=self.config.delta_bin,
            public_key=self.pk,
        )

    def _report(self, uid: int, t: int, values: tuple[int, ...]) -> tuple[dict[str, int], bytes, float]:
        start = now()
        ctx = self.context(uid, t)
        expected = compute_residual_bin(exact_residual(values, self.reference, self.config), self.config)
        args = (self.reference, self.config.etas, self.config.domains, self.config.delta_bin, self.pk, ctx)
        before_enc = now()
        batch = encrypt_measurements(values, self.pk)
        enc = now()
        body = prove_residual_bin(batch, *args).payload if self.mode == "full" else batch.ciphertexts
        proved = now()
        packet = HEADER.pack(uid, t, expected.label) + body
        sig = self.ring.sign(uid, _signature_message(ctx, packet))
        signed = now()
        # FN 重建本地上下文并解析单份已签名报文。原生报告已含密文，不重复传输。
        context = self.context(uid, t)
        if not self.ring.verify(uid, _signature_message(context, packet), sig):
            raise ValueError("工人签名失败")
        verified = now()
        worker, round_id, label = HEADER.unpack_from(packet)
        if worker != uid or round_id != t or label >= self.config.bin_count:
            raise ValueError("工人身份、轮次或分箱越界")
        payload = packet[HEADER.size :]
        if self.mode == "full":
            ct = payload[28 : 28 + 64 * self.m]
            verdict = verify_residual_bin_submission(ResidualBinProof(payload), ct, *args[:-1], context)
            if verdict.label != label or verdict.proxy != expected.hi:
                raise ValueError("签名标签和密文承诺不一致")
            proxy = verdict.proxy
        else:
            ct = payload
            proxy = min((label + 1) * self.config.delta_bin - 1, self.config.err_max)
        finish = now()
        return (
            dict(
                worker_id=uid,
                bytes=len(packet) + len(sig),
                signature_bytes=len(sig),
                body_bytes=len(body),
                worker_ns=signed - start,
                context_bin_ns=before_enc - start,
                encrypt_ns=enc - before_enc,
                prove_ns=proved - enc if self.mode == "full" else 0,
                sign_pack_ns=signed - proved,
                fn_sigcheck_ns=verified - signed,
                fn_parse_verify_ns=finish - verified,
                fn_check_ns=finish - signed,
            ),
            ct,
            proxy / self.config.fixed_point.normalization_scale,
        )

    def execute(self, t: int) -> tuple[dict[str, int], list[dict[str, int]], list[dict[str, int]]]:
        # 单独生成输入，正负混合；每个工人每轮一个完整 M 维报告。
        n, m, f = self.n, self.m, self.f
        data = [tuple(((i * 139 + j * 167 + t * 97 + i * j * 7) % 1201) - 600 for j in range(m)) for i in range(n)]
        workers: list[dict[str, int]] = []
        fogs: list[dict[str, int]] = []
        local: list[tuple[bytes, bytes]] = []
        weights: list[int] = []
        start = now()
        count = n // f
        for j, state in enumerate(self.states):
            packets = []
            scores = []
            for uid in range(j * count, (j + 1) * count):
                item, ct, proxy = self._report(uid, t, data[uid])
                workers.append(item)
                packets.append(ct)
                scores.append(proxy)
            before = now()
            mask = [True] * count
            dec = state.update(scores, mask, mask)
            group_weights = [_integer(w * FW) for w in dec.raw_weights]
            weights.extend(group_weights)
            after_filter = now()
            partial_sum = weighted(packets, group_weights)
            after_agg = now()
            packet = HEADER.pack(j, t, sum(group_weights)) + partial_sum
            signature = self.ring.sign(n + j, b"BRPTD/fog/v1" + packet)
            local.append((packet, signature))
            end = now()
            verify = sum(row["fn_check_ns"] for row in workers[-count:])
            fogs.append(
                dict(
                    fog_id=j,
                    received=count,
                    positive=sum(w > 0 for w in group_weights),
                    fog_ns=end - before + verify,
                    verify_ns=verify,
                    ppch_history_ns=after_filter - before,
                    ciphertext_weight_add_ns=after_agg - after_filter,
                    fn_sign_ns=end - after_agg,
                    bytes=len(packet) + len(signature),
                )
            )
        oc_start = now()
        ciphertexts = []
        weight_sum = 0
        for j, (packet, signature) in enumerate(local):
            if not self.ring.verify(n + j, b"BRPTD/fog/v1" + packet, signature):
                raise ValueError("雾节点签名失败")
            idx, tick, w_total = HEADER.unpack_from(packet)
            if idx != j or tick != t:
                raise ValueError("雾节点身份或轮次不符")
            weight_sum += w_total
            ciphertexts.append(packet[HEADER.size :])
        if weight_sum <= 0:
            raise ValueError("零总权重，不能更新")
        oc_checked = now()
        aggregate = weighted(ciphertexts, [1] * f)
        oc_agg = now()
        # 首份由 OC 本地提供。前 q 个成员按固定顺序工作，不把串行时间解释为网络等待时间。
        shares = {i: self.committee.partial(i, aggregate) for i in range(1, self.q + 1)}
        split_end = now()
        points = combine(aggregate, shares, self.q)
        composed = now()
        recovered = []
        steps = 0
        for p in points:
            recovered.append(self.bsgs.recover(p))
            steps += self.bsgs.steps
        recovery = now()
        self.reference = tuple(_integer(x / weight_sum) for x in recovered)
        finish = now()
        plain = [sum(w * row[k] for w, row in zip(weights, data, strict=True)) for k in range(m)]
        error = max(abs(x - y) for x, y in zip(recovered, plain, strict=True))
        if error or sum(weights) != weight_sum:
            raise ValueError("密文更新与定点明文不一致")
        worker_time = sum(x["worker_ns"] for x in workers)
        fog_time = sum(x["fog_ns"] for x in fogs)
        covered = worker_time + fog_time + finish - oc_start
        result = dict(
            participants=n,
            objects=m,
            fogs=f,
            threshold=self.q,
            members=self.members,
            verified_signatures=n + f,
            verified_proofs=n if self.mode == "full" else 0,
            positive_weights=sum(w > 0 for w in weights),
            weight_sum=weight_sum,
            total_ns=finish - start,
            covered_ns=covered,
            other_ns=finish - start - covered,
            worker_sum_ns=worker_time,
            fn_sum_ns=fog_time,
            slowest_fn_ns=max(x["fog_ns"] for x in fogs),
            oc_sigcheck_ns=oc_checked - oc_start,
            oc_agg_ns=oc_agg - oc_checked,
            partial_decrypt_ns=split_end - oc_agg,
            combine_ns=composed - split_end,
            search_ns=recovery - composed,
            normalize_ns=finish - recovery,
            worker_bytes=sum(x["bytes"] for x in workers),
            fog_bytes=sum(x["bytes"] for x in fogs),
            quorum_core_bytes=(len(aggregate) + 32 * m) * (self.q - 1),
            max_integer_error=error,
            max_abs_integer=max(map(abs, recovered)),
            search_steps=steps,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        return result, workers, fogs


def _export(path: Path, rows: list[dict[str, int]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def run(target: Path, n: int, m: int, f: int, mode: str, repeats: int) -> None:
    """保存逐工人、逐雾和每轮观测；成功记录最后写入，不复用未完成输出。"""
    if repeats < 1:
        raise ValueError("重复次数至少为 1")
    target.mkdir(parents=True, exist_ok=False)
    run_state = Experiment(n, m, f, mode)
    totals: list[dict[str, int]] = []
    workers: list[dict[str, int]] = []
    fogs: list[dict[str, int]] = []
    for t in range(1, repeats + 1):
        result, w, fg = run_state.execute(t)
        totals.append(dict(t=t, **result))
        workers.extend(dict(t=t, **item) for item in w)
        fogs.extend(dict(t=t, **item) for item in fg)
    _export(target / "rounds.csv", totals)
    _export(target / "workers.csv", workers)
    _export(target / "fogs.csv", fogs)
    record: dict[str, Any] = dict(
        mode=mode,
        N=n,
        M=m,
        F=f,
        rounds=repeats,
        fx=FX,
        fw=FW,
        domain=DOMAIN,
        K=8192,
        numerator_domain=run_state.config.err_max,
        delta_bin=run_state.config.delta_bin,
        setup=run_state.setup,
        full_report_check_count=sum(x["verified_proofs"] for x in totals),
        complete=True,
    )
    (target / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--fog", type=int, required=True)
    parser.add_argument("--mode", choices=["full", "no_zk"], required=True)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    run(args.output, args.n, args.m, args.fog, args.mode, args.repeats)


if __name__ == "__main__":
    main()
