"""分开记录 BLS 的单次与整批耗时，并对 BSGS 恢复上界做实测。"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter_ns as now

from brptd.costs.group import SignedSearch, message
from brptd.costs.round_costs import DOMAIN, FW, FX, HEADER, Signers, _export, _signature_message


def batch_signatures(batch: int, repeats: int) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    """同一批公钥，逐条签名与验签。第 0 批为预热，按实际字节数构造等长合成输入。"""
    if min(batch, repeats) <= 0:
        raise ValueError("签名批量和重复次数须为正")
    ring = Signers(batch)
    batches = []
    observations = []
    for j in range(repeats + 1):
        packets = [
            _signature_message(
                b"micro",
                HEADER.pack(i, j, 0) + hashlib.shake_256(HEADER.pack(i, j, 0)).digest(1788),
            )
            for i in range(batch)
        ]
        signatures = []
        times = []
        start = now()
        for i, packet in enumerate(packets):
            t = now()
            signature = ring.sign(i, packet)
            times.append(now() - t)
            signatures.append(signature)
        signed = now()
        checks = []
        for i, (packet, sig) in enumerate(zip(packets, signatures, strict=True)):
            t = now()
            valid = ring.verify(i, packet, sig)
            checks.append(now() - t)
            if not valid:
                raise ValueError("验签失败")
        end = now()
        batches.append(dict(batch=j, count=batch, sign_ns=signed - start, verify_ns=end - signed))
        for i, packet in enumerate(packets):
            observations.append(
                dict(
                    batch=j,
                    id=i,
                    sign_ns=times[i],
                    verify_ns=checks[i],
                    packet_bytes=len(packet),
                    signature_bytes=len(signatures[i]),
                    verified=1,
                )
            )
    return batches, observations


def bounds(n: int, fx: int, fw: int, domain: int) -> list[dict[str, int]]:
    """独立生成目标点，报告建表时间、两个界内端点和紧邻界外点的查找时间。"""
    bound = n * fx * fw * domain
    t = now()
    search = SignedSearch(bound)
    setup = now() - t
    rows = []
    for x in (0, -bound, bound, -bound - 1, bound + 1):
        target = message(x)
        t = now()
        try:
            y = search.recover(target)
        except ValueError as exc:
            if abs(x) <= bound or "不在公开的整数恢复范围" not in str(exc):
                raise
            accepted = 0
        else:
            accepted = 1
            if y != x or abs(x) > bound:
                raise ValueError("超界或不一致的恢复值")
        end = now()
        rows.append(
            dict(
                N=n,
                fx=fx,
                fw=fw,
                domain=domain,
                bound=bound,
                entries=search.width,
                setup_ns=setup,
                input=x,
                accepted=accepted,
                giant_index=search.steps,
                search_ns=end - t,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--participants", nargs="+", type=int, default=[50, 200, 500, 1000])
    parser.add_argument("--high-precision", action="store_true", help="额外测试域 ±10、测量尺度 10⁶ 下的 50 人搜索边界")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    batches, observations = batch_signatures(args.batch, args.repeats)
    _export(args.output / "batches.csv", batches)
    _export(args.output / "signatures.csv", observations)
    rows = [row for n in args.participants for row in bounds(n, FX, FW, DOMAIN)]
    if args.high_precision:
        rows.extend(bounds(50, 1_000_000, FW, 10))
    _export(args.output / "bounds.csv", rows)


if __name__ == "__main__":
    main()
