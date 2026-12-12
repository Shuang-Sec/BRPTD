"""与小整数域的穷举结果对比。"""

from itertools import product

from brptd.privacy.support import guesses, project, reachable, size


def test_integer_projection_matches_exhaustive_search() -> None:
    for lo, hi, known, capacity in product(range(8), range(8), (0, 2), (0, 3)):
        if hi < lo:
            continue
        expected = {
            x for x in range(-3, 6) if any(lo <= 2 * (abs(x - 2) + known + d) <= hi for d in range(capacity + 1))
        }
        result = project((-3, 5), 2, (lo, hi), 2, known, capacity)
        assert {x for left, right in result for x in range(left, right + 1)} == expected
        assert size(result) == len(expected)


def test_dynamic_path_and_tolerance_are_exact() -> None:
    old = ((-7, -3), (1, 4))
    new = ((-9, -4), (0, 8))
    assert reachable(old, new, 0) == ((-7, -4), (1, 4))
    assert reachable(old, new, 2) == ((-9, -4), (0, 6))
    assert reachable((), new, 1000) == ()
    for a, b, c, d in product(range(6), repeat=4):
        if a <= b < c <= d:
            for eps in (0, 1, 2):
                candidates = [*range(a, b + 1), *range(c, d + 1)]
                minimum = min(
                    k
                    for k in range(1, 7)
                    if any(
                        all(min(abs(x - y) for y in centers) <= eps for x in candidates)
                        for centers in product(range(6), repeat=k)
                    )
                )
                assert guesses(((a, b), (c, d)), eps) == minimum
