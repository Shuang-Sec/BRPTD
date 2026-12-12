"""单机模拟门限份额计算与有界整数恢复，无网络或生产密钥。

各逻辑成员独立采样多项式。单进程计算并检查 Feldman 等式，
不提供分布式传输、恶意参与者处置、认证授权服务或密钥隔离。
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import secrets
from collections.abc import Sequence
from ctypes.util import find_library
from functools import lru_cache

from brptd.numeric import RISTRETTO_SCALAR_ORDER as Q

ZERO = bytes(32)


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    name = find_library("sodium")
    if not name:
        raise RuntimeError("需要 libsodium 及其 Ristretto255 接口")
    lib = ctypes.CDLL(name)
    if lib.sodium_init() < 0:
        raise RuntimeError("libsodium 初始化失败")
    if lib.crypto_scalarmult_ristretto255_bytes() != 32 or lib.crypto_core_ristretto255_hashbytes() != 64:
        raise RuntimeError("Ristretto255 编码不匹配")
    return lib


def _call(func: str, *args: bytes) -> bytes:
    buf = ctypes.create_string_buffer(32)
    if getattr(_library(), func)(buf, *args) != 0:
        raise ValueError(f"群运算失败 {func}")
    return buf.raw


def _point(p: bytes) -> bytes:
    if not isinstance(p, bytes) or len(p) != 32:
        raise ValueError("压缩点必须有 32 字节")
    return p


def _add(a: bytes, b: bytes) -> bytes:
    return _call("crypto_core_ristretto255_add", _point(a), _point(b))


def _sub(a: bytes, b: bytes) -> bytes:
    return _call("crypto_core_ristretto255_sub", _point(a), _point(b))


def _mul(s: int, p: bytes | None = None) -> bytes:
    n = s % Q
    if not n or p == ZERO:
        return ZERO
    raw = n.to_bytes(32, "little")
    if p is None:
        return _call("crypto_scalarmult_ristretto255_base", raw)
    return _call("crypto_scalarmult_ristretto255", raw, _point(p))


@lru_cache(maxsize=1)
def _message_base() -> bytes:
    return _call("crypto_core_ristretto255_from_hash", hashlib.sha512(b"BRPTD/Ristretto/message-base/v1").digest())


def message(value: int) -> bytes:
    """与原生后端一致的明文点，负数按群阶规约。"""
    return _mul(value, _message_base())


def _points(packet: bytes) -> list[bytes]:
    if not packet or len(packet) % 64:
        raise ValueError("向量密文每维为两个压缩点")
    return [packet[k : k + 32] for k in range(0, len(packet), 32)]


def weighted(packets: Sequence[bytes], weights: Sequence[int]) -> bytes:
    """每维分开相加，跨雾节点时对已有局部和使用单位权重。"""
    if not packets or len(packets) != len(weights):
        raise ValueError("密文与权重数量不匹配")
    total = [ZERO] * len(_points(packets[0]))
    for packet, w in zip(packets, weights, strict=True):
        points = _points(packet)
        if len(points) != len(total) or w < 0:
            raise ValueError("维度不一致或权重为负")
        if not w:
            continue
        for i, p in enumerate(points):
            total[i] = _add(total[i], p if w == 1 else _mul(w, p))
    return b"".join(total)


class Committee:
    """诚实成员下的联合指数密钥和份额，仅为开销实验生成临时数据。"""

    def __init__(self, threshold: int, members: int) -> None:
        if not 2 <= threshold <= members:
            raise ValueError("委员会规模不足")
        self.public_key = ZERO
        self._shares = dict.fromkeys(range(1, members + 1), 0)
        for _ in range(members):
            coeff = [secrets.randbelow(Q - 1) + 1 for _ in range(threshold)]
            commits = list(map(_mul, coeff))
            self.public_key = _add(self.public_key, commits[0])
            for i in self._shares:
                y = sum(c * pow(i, j, Q) for j, c in enumerate(coeff)) % Q
                check = ZERO
                for j, commit in enumerate(commits):
                    check = _add(check, _mul(pow(i, j, Q), commit))
                if check != _mul(y):
                    raise ValueError("份额与系数承诺不一致")
                self._shares[i] = (self._shares[i] + y) % Q
        if self.public_key == ZERO:
            raise ValueError("拒绝单位元公钥")

    def partial(self, index: int, packet: bytes) -> bytes:
        """每个份额按维对全局聚合密文的第一分量作标量乘。"""
        return b"".join(_mul(self._shares[index], p) for p in _points(packet)[::2])


def combine(packet: bytes, shares: dict[int, bytes], threshold: int) -> tuple[bytes, ...]:
    """从不同成员的部分解密点合成消息点，不恢复联合私标量。"""
    result = _points(packet)[1::2]
    if len(shares) < threshold or threshold < 2:
        raise ValueError("未达门限")
    for i, data in shares.items():
        if i <= 0 or len(data) != 32 * len(result):
            raise ValueError("份额编号或长度有误")
        lagrange = math.prod(j * pow(j - i, -1, Q) % Q for j in shares if j != i) % Q
        for k, point in enumerate(result):
            result[k] = _sub(point, _mul(lagrange, data[32 * k : 32 * k + 32]))
    return tuple(result)


class SignedSearch:
    """零附近向正、负两个方向查找；最坏搜索仍覆盖整个 [-B,B]。"""

    def __init__(self, bound: int) -> None:
        if not 0 <= 2 * bound < Q:
            raise ValueError("整数区间有歧义")
        self.bound = bound
        self.width = math.isqrt(2 * bound) + 1
        self.babies: dict[bytes, int] = {}
        point = ZERO
        for i in range(self.width):
            self.babies[point] = i
            point = _add(point, _message_base())
        self.stride = point
        self.steps = 0

    def recover(self, point: bytes) -> int:
        """每一步检查同一小步表中的两侧候选及实际边界。"""
        left = right = _point(point)
        for i in range((self.bound + self.width - 1) // self.width + 1):
            self.steps = i
            if (z := self.babies.get(right)) is not None and (x := i * self.width + z) <= self.bound:
                return x
            if (z := self.babies.get(left)) is not None and abs(x := z - i * self.width) <= self.bound:
                return x
            right = _sub(right, self.stride)
            left = _add(left, self.stride)
        raise ValueError("明文不在公开的整数恢复范围内")
