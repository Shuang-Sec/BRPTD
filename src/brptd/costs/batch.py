"""逐批实测单维密文加法、带权乘加和门限解密。"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns as now

from brptd.costs.group import Committee, SignedSearch, combine, weighted
from brptd.costs.round_costs import DOMAIN, FW, FX, _export
from brptd.proofs import encrypt_measurements


def benchmark(count: int, repeats: int) -> list[dict[str, int]]:
    """第 0 批预热。逐次使用新鲜加密随机数，初始化和建表单列在整轮实验。"""
    if min(count, repeats) <= 0:
        raise ValueError("批量和重复次数须为正")
    committee = Committee(3, 5)
    bsgs = SignedSearch(count * DOMAIN * FX * FW)
    results = []
    units = [1] * count
    for i in range(repeats + 1):
        values = [(j * 139 + (i + 1) * 97) % 1201 - 600 for j in range(count)]
        weights = [(j * 171 + i * 17) % (FW - 1) + 2 for j in range(count)]
        begin = now()
        packets = [encrypt_measurements((x,), committee.public_key).ciphertexts for x in values]
        encrypted = now()
        unweighted = weighted(packets, units)
        summed = now()
        aggregate = weighted(packets, weights)
        aggregated = now()
        s1 = committee.partial(1, aggregate)
        first = now()
        s2 = committee.partial(2, aggregate)
        second = now()
        s3 = committee.partial(3, aggregate)
        third = now()
        points = combine(aggregate, {1: s1, 2: s2, 3: s3}, 3)
        composed = now()
        decoded = bsgs.recover(points[0])
        end = now()
        plain = sum(w * x for w, x in zip(weights, values, strict=True))
        shares = {k: committee.partial(k, unweighted) for k in (1, 2, 3)}
        simple = bsgs.recover(combine(unweighted, shares, 3)[0])
        error = max(abs(plain - decoded), abs(simple - sum(values)))
        if error:
            raise ValueError("整数聚合不一致")
        results.append(
            dict(
                batch=i,
                count=count,
                encrypt_ns=encrypted - begin,
                agg_ns=summed - encrypted,
                weighted_ns=aggregated - summed,
                partial1_ns=first - aggregated,
                partial2_ns=second - first,
                partial3_ns=third - second,
                combine_ns=composed - third,
                search_ns=end - composed,
                decrypt_total_ns=end - aggregated,
                weighted_sum=decoded,
                error=error,
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    _export(args.output, benchmark(args.batch, args.repeats))


if __name__ == "__main__":
    main()
